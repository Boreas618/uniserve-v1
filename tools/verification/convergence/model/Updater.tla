------------------------------- MODULE Updater -------------------------------
(***************************************************************************)
(* The leader daemon's side of convergence as a function of its state and *)
(* one input: the updater's phase machine (core/src/updater/,             *)
(* `Updater::take`) in its four forms (a generation inside the serving    *)
(* engines, a program swapped in place, an epoch started beside the       *)
(* serving one, a recovery of closed replicas), the retention of closed   *)
(* epochs' weights, the retirement of the epochs no update retired, the   *)
(* epoch records it keeps, and the deployment's                           *)
(* revisions in its state directory (backends/daemon/src/package/         *)
(* revision.rs, as backends/daemon/src/node/bridge.rs drives them).         *)
(*                                                                         *)
(* `Act(d, input)` is the daemon state after `input` with what it sent    *)
(* doing so (`out`): commands to engines, which are ordered messages whose *)
(* delivery is not awaited, the routed epoch with the share of new        *)
(* requests it takes, notices, and requests for effects.                  *)
(* Every effect is a request whose end is a separate input: the machine   *)
(* gives it the next ticket (`Ask`, `Phases::issue`) and awaits it        *)
(* (`asked`); the environment carries it out and its end comes back as   *)
(* an input of kind "done" (ticket, effect, outcome). An end of nothing   *)
(* awaited is refused and changes nothing but the count of refusals.      *)
(* A command that did not reach its engine ends as a "done" of effect     *)
(* "command", which carries no ticket and is checked against the update's *)
(* engines instead, and, for a generation command, against the update it  *)
(* names (`n`, 0 for a command of no update's generation).                *)
(* `Allowed(d, input)` is the guard of an input the daemon itself decides *)
(* (a revision that converges, a start of a stored revision); every other *)
(* input is the environment's and always allowed.                         *)
(* `Convergence.tla` composes this function with engines, nodes, the      *)
(* leader, batches and blocks; the implementation's transitions are       *)
(* checked equal to it (scripts/steps.py).                                 *)
(*                                                                         *)
(* An update's state `u` holds the serving engines (`nodes`), and for the  *)
(* epoch form its targets as they were spawned (`targets`), each a record *)
(* [launch, host, head, layout, epoch, scopes, gen, shares]; indices into  *)
(* these sequences name engines in the sets (`acked`, `parked`, ...).      *)
(* Hosts are numbered in their names' order, which is the order the        *)
(* daemon visits them in. A sequence of effects that go out one at a time *)
(* is the update's continuation (`cont`): source copies, target spawns,   *)
(* claims (which first await the stops of the engines whose storage they  *)
(* reclaim), a program swap's effects, a recovery's restarts and its       *)
(* publications.                                                           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANT Hazards

\* The share of new requests an epoch update's targets take while both sides serve, in
\* thousandths (`update_config.share`): `Whole` routes every new request to the target.
Whole == 1000

Ended(phase) == phase \in {"committed", "rolled_back", "abandoned"}

\* Left fold over a sequence `s` and over indices `1..n` (written as recursive functions
\* rather than `RECURSIVE` operators so TLAPS checks the same module TLC searches).
Fold(s, base, Op(_, _)) ==
    LET f[i \in 0..Len(s)] == IF i = 0 THEN base ELSE Op(f[i - 1], s[i])
    IN f[Len(s)]

FoldRange(n, base, Op(_, _)) ==
    LET f[i \in 0..n] == IF i = 0 THEN base ELSE Op(f[i - 1], i)
    IN f[n]

\* The elements of a finite set of numbers in ascending order.
Sorted(S) ==
    FoldRange(Cardinality(S), [seq |-> << >>, rem |-> S],
              LAMBDA st, i :
                LET m == CHOOSE x \in st.rem : \A y \in st.rem : x <= y
                IN [seq |-> Append(st.seq, m), rem |-> st.rem \ {m}]).seq

\* The elements of a sequence as a set (`ToSet` of the community module `SequencesExt`; the
\* standard `Functions` module's `Range`, which the proofs extend, is the same set).
ToSet(s) == {s[i] : i \in DOMAIN s}

\* The first index of `s` whose element satisfies `P`, 0 when none does.
FirstIndex(s, P(_)) == IF \E i \in DOMAIN s : P(s[i])
                       THEN CHOOSE i \in DOMAIN s : P(s[i]) /\ \A j \in 1..(i - 1) : ~P(s[j])
                       ELSE 0

Filter(s, P(_)) == Fold(s, << >>, LAMBDA acc, x : IF P(x) THEN Append(acc, x) ELSE acc)

(***************************************************************************)
(* The continuation, the retention and the program swap, each one record *)
(* shape whatever its kind, and the update record when none is in flight. *)
(*                                                                         *)
(* `cont.k`: "none", "copies" (`hosts`, the copy in flight `ticket`, the   *)
(* next host's index `next`), "spawns" (the spawn in flight `ticket` of    *)
(* launch `next`), "claims" (`steps`, the claim in flight `cursor` with     *)
(* `ticket`, 0 while the sequence awaits the stops `awaiting` of the       *)
(* engines `stopped` whose storage it reclaims; `err` once a claim was     *)
(* refused; `finish` what ends it), "programs", "restarts" and            *)
(* "publications" (the effects in flight `pending`, each [ticket, index,   *)
(* restore, replica]).                                                     *)
(***************************************************************************)
NoFinish == [k |-> "none", retire |-> {}, engines |-> << >>, growHosts |-> {}, epoch |-> 0, claimed |-> FALSE]
NoCont == [k |-> "none", ticket |-> 0, next |-> 0, hosts |-> << >>, steps |-> << >>, cursor |-> 0,
           err |-> FALSE, finish |-> NoFinish, stopped |-> {}, awaiting |-> {}, pending |-> << >>]
\* The retention of the weights of epochs no replica serves (`Input::Retain`): the stops in
\* flight `stopping` ([ticket, launch]), whether one ended without proof (`unproven`), whether
\* the hosts were asked (`began`), the retentions in flight `keeping` and whether one failed.
NoRetention == [on |-> FALSE, epochs |-> << >>, hosts |-> << >>, stopping |-> << >>,
                unproven |-> FALSE, began |-> FALSE, keeping |-> << >>, failed |-> FALSE]
\* The retirement of the epochs awaiting it while no update is in flight (`Input::Retire`): the
\* epochs it retires (`retiring`), its claims `steps`, the one in flight `cursor` with `ticket`,
\* and whether one was refused (`err`).
NoRetirement == [on |-> FALSE, retiring |-> {}, steps |-> << >>, cursor |-> 0, ticket |-> 0, err |-> FALSE]
\* A program update's swap: its replicas ([host, launch] of the engine holding each world's first
\* rank, the first building), the indices of those executing the target's program in the order
\* they took it, whether the serving records state the target's program, and the standbys.
NoProgram == [on |-> FALSE, replicas |-> << >>, swapped |-> << >>, switched |-> FALSE, standbys |-> << >>]

NoUpdate ==
    [n |-> 0, form |-> "generation", digest |-> "", se |-> 0, phase |-> "committed", back |-> FALSE,
     failed |-> FALSE, incorrect |-> FALSE, untrusted |-> FALSE, commitAsked |-> FALSE, trialBegan |-> FALSE,
     switchBegan |-> FALSE, nodes |-> << >>, acked |-> {}, tmods |-> "", source |-> FALSE, te |-> 0,
     launches |-> << >>, targets |-> << >>, build |-> "", parked |-> {}, tserving |-> {},
     draining |-> FALSE, drained |-> {}, tdraining |-> FALSE, tleft |-> {}, texited |-> {},
     prevExited |-> {}, relaunchDue |-> {}, sanHeld |-> {},
     claimed |-> FALSE, recompute |-> FALSE, complete |-> FALSE, tlayouts |-> {},
     share |-> Whole, relaunch |-> FALSE, tlost |-> {}, trelaunchDue |-> {}, tstaying |-> {},
     retire |-> {}, bystanders |-> << >>, program |-> NoProgram, replicas |-> << >>, rhosts |-> << >>,
     started |-> {}, rfailed |-> FALSE]

(***************************************************************************)
(* The world one input acts on: the daemon state `d` and what was sent so *)
(* far `out`.                                                              *)
(***************************************************************************)
Send(w, m) == [w EXCEPT !.out = Append(@, m)]
U(w) == w.d.u
SetU(w, f, v) == [w EXCEPT !.d.u[f] = v]
SetCont(w, c) == [w EXCEPT !.d.cont = c]

\* `issue`: the next ticket, which the updater awaits from now on; `Ask(w, m)` sends the effect
\* `m`, whose `ticket` the caller states as `Ticket(w)`.
Ticket(w) == w.d.ticket
Ask(w, m) == Send([w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}], m)

\* A generation command names the update that sends it, and the engine echoes that number in the
\* reports the command causes.
Cmd(w, node, kind) == Send(w, [k |-> kind, to |-> node.launch, n |-> U(w).n])
RollbackCmd(w, node, untrusted) ==
    Send(w, [k |-> "rollback", to |-> node.launch, n |-> U(w).n, untrusted |-> untrusted])
SwitchCmd(w, node, g) == Send(w, [k |-> "switch", to |-> node.launch, g |-> g, n |-> U(w).n])
PromoteCmd(w, node, recompute, grow) ==
    Send(w, [k |-> "promote", to |-> node.launch, recompute |-> recompute, grow |-> grow])
\* A drain stops the engine at its next step boundary. It gives memory back (`shrink`) when the
\* engines that serve next hold their pages in regions of their own, and it lends the requests it
\* runs (`lend`) for their continuations to import, whichever regions those engines hold, unless
\* the update recomputes their state (`recompute`) or rolls back targets after an untrusted
\* failure (`untrusted`).
DrainCmd(w, node, epoch, shrink, lend) ==
    Send(w, [k |-> "drain", to |-> node.launch, epoch |-> epoch, shrink |-> shrink,
             lend |-> lend, complete |-> U(w).complete])
Stop(w, launch) == Ask(w, [k |-> "stop", ticket |-> Ticket(w), launch |-> launch])
\* `Output::Route`: `share` thousandths of the new requests of the replicas the update moves go to
\* `epoch`, the rest to the epoch each serves.
Route(w, epoch, share) == Send(w, [k |-> "route", epoch |-> epoch, share |-> share])

(***************************************************************************)
(* Epoch records: [status, mods, prev, gen]. `mods` names the modules the *)
(* epoch executes, `prev` the ones a generation's trial keeps ("none"     *)
(* when none), `gen` the generation its engines numbered (0 when none     *)
(* reported it). A record is changed only where one is kept.              *)
(***************************************************************************)
Record(w, e, r) == [w EXCEPT !.d.recs = [x \in DOMAIN @ \cup {e} |-> IF x = e THEN r ELSE @[x]]]
SetRec(w, e, f, v) == IF e \in DOMAIN w.d.recs THEN Record(w, e, [w.d.recs[e] EXCEPT ![f] = v]) ELSE w

Switched(w, e) ==
    IF e \notin DOMAIN w.d.recs THEN w
    ELSE LET r == w.d.recs[e]
         IN Record(w, e, [r EXCEPT !.prev = r.mods, !.mods = U(w).tmods,
                                   !.status = IF r.status = "serving" THEN "trial" ELSE r.status])
CommittedRec(w, e) ==
    IF e \notin DOMAIN w.d.recs THEN w
    ELSE Record(w, e, [w.d.recs[e] EXCEPT !.prev = "none", !.status = "serving"])
RolledBackRec(w, e) ==
    IF e \notin DOMAIN w.d.recs THEN w
    ELSE LET r == w.d.recs[e]
         IN Record(w, e, [r EXCEPT !.mods = IF r.prev # "none" THEN r.prev ELSE r.mods,
                                   !.prev = "none", !.status = "serving"])
ReleasedRec(w, e) == SetRec(w, e, "status", "released")

\* `op` ("switched", "committed", "rolled_back" or "released") applied to the record of each epoch
\* of `es` in turn.
OnRecords(w, es, op) ==
    Fold(es, w, LAMBDA x, e :
           CASE op = "switched" -> Switched(x, e)
             [] op = "committed" -> CommittedRec(x, e)
             [] op = "rolled_back" -> RolledBackRec(x, e)
             [] op = "released" -> ReleasedRec(x, e))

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

\* `emit_grow_on`: `Grow` to the scheduler node of each world of `engines` with an engine on one
\* of `hosts`, once per world, in the order the engines are listed.
Heads(engines, hosts, acc) ==
    Fold(engines, acc, LAMBDA a, e :
           IF e.host \in hosts /\ e.head \notin ToSet(a) THEN Append(a, e.head) ELSE a)

GrowHeads(w, heads, engines) ==
    Fold(heads, w, LAMBDA x, h :
           LET k == FirstIndex(engines, LAMBDA e : e.launch = h)
           IN IF k = 0 THEN x ELSE Cmd(x, engines[k], "grow"))

GrowOn(w, hosts, engines) == GrowHeads(w, Heads(engines, hosts, << >>), engines)

(***************************************************************************)
(* Hosts, scopes and claim steps (`build_claim_steps`): one claim per     *)
(* host, in host order; the steps of one batch end at the first refusal.  *)
(***************************************************************************)
NodeHosts(engines) == {engines[i].host : i \in DOMAIN engines}
Hosts(u) == NodeHosts(u.nodes) \cup NodeHosts(u.targets)
ScopesOn(engines, host) == UNION {engines[i].scopes : i \in {j \in DOMAIN engines : engines[j].host = host}}

BystandersOf(u, e) == Filter(u.bystanders, LAMBDA b : b.epoch = e)
NodesOf(u, e) == Filter(u.nodes, LAMBDA n : n.epoch = e)

ClaimSteps(hosts, epoch, keeping, retire, releasing, batch) ==
    [i \in 1..Len(hosts) |->
        LET scopes == ScopesOn(keeping, hosts[i])
        IN [host |-> hosts[i], epoch |-> epoch, scopes |-> scopes, retire |-> retire,
            release |-> ScopesOn(releasing, hosts[i]) \ scopes, batch |-> batch]]

\* `retire_everywhere_steps`: each previous epoch, ascending, claimed on every host keeping every
\* scope it executes, retiring `retire`; one batch per epoch.
RetireSteps(w, retire) ==
    LET u == U(w)
        hosts == Sorted(Hosts(u))
        previous == Sorted(PreviousEpochs(u))
    IN FoldRange(Len(previous), << >>, LAMBDA acc, i :
         acc \o ClaimSteps(hosts, previous[i], NodesOf(u, previous[i]) \o BystandersOf(u, previous[i]),
                           retire, << >>, i - 1))

\* Whether the engine of launch `l`, a serving engine or a target of the epoch update `u`, was
\* proven ended: its node reaped it (`proven`), or, for a target, its revocation completed
\* (`RevocationDone`): it can serve nothing more.
Proven(u, l) ==
    IF u.form # "epoch" THEN FALSE
    ELSE LET i == FirstIndex(u.nodes, LAMBDA n : n.launch = l)
         IN IF i # 0 THEN i \in u.prevExited
            ELSE (\E j \in DOMAIN u.targets : u.targets[j].launch = l) /\ l \in u.texited
Unproven(u, ls) == {l \in ls : ~Proven(u, l)}
\* The epochs whose storage claims do not reclaim: those of an engine among `ls` not proven ended.
UnprovenEpochs(u, ls) ==
    LET open == Unproven(u, ls)
    IN {u.nodes[i].epoch : i \in {i \in DOMAIN u.nodes : u.nodes[i].launch \in open}}
       \cup (IF u.form = "epoch" /\ \E j \in DOMAIN u.targets : u.targets[j].launch \in open
             THEN {u.te} ELSE {})

\* Each `<<epoch, launch>>` of an engine among `ls` not proven ended, with the epoch it executes
\* (`unproven_pairs`): the storage held for it.
UnprovenPairs(u, ls) ==
    LET open == Unproven(u, ls)
    IN {<<u.nodes[i].epoch, u.nodes[i].launch>> : i \in {i \in DOMAIN u.nodes : u.nodes[i].launch \in open}}
       \cup (IF u.form = "epoch"
             THEN {<<u.te, u.targets[j].launch>> : j \in {j \in DOMAIN u.targets : u.targets[j].launch \in open}}
             ELSE {})

\* `hold_pairs`: the storage of each epoch of `epochs` an engine of `pairs` may still use stays held
\* past the update, one pair for each such engine, until its end is proven (`ProveHeld`).
Hold(w, pairs, epochs) == [w EXCEPT !.d.held = @ \cup {p \in pairs : p[1] \in epochs}]

ClaimAsk(w, s) ==
    Ask(w, [k |-> "claim", ticket |-> Ticket(w), host |-> s.host, epoch |-> s.epoch, scopes |-> s.scopes,
            retire |-> s.retire, release |-> s.release])

ClaimsCont(steps, cursor, err, finish, ticket, stopped, awaiting) ==
    [NoCont EXCEPT !.k = "claims", !.steps = steps, !.cursor = cursor, !.err = err, !.finish = finish,
                   !.ticket = ticket, !.stopped = stopped, !.awaiting = awaiting]

\* `begin_claims`: the first claim of `steps` once nothing of `stopped` is awaited. No claim
\* retires the storage of an epoch whose engines among `stopped` were not proven ended, nor
\* releases its scopes: a claim of such an epoch keeps the scopes it would release with the
\* ones it names, so a host where none of the epoch's other engines runs keeps the storage an
\* unproven engine of it may still use. The storage of an epoch a claim would retire but for such
\* an engine stays held until that engine's end is proven (`Hold`). With no steps the sequence
\* ends at once, as `Fin` states. Hazard `ReclaimUnproven`: the claims reclaim it all the same.
BeginWith(w, steps, finish, stopped, Fin(_, _, _, _, _)) ==
    LET open == IF "ReclaimUnproven" \in Hazards THEN {} ELSE UnprovenEpochs(U(w), stopped)
        withheld == UNION {steps[i].retire \cap open : i \in DOMAIN steps}
        w1 == Hold(w, UnprovenPairs(U(w), stopped), withheld)
        kept == [i \in DOMAIN steps |->
                   [steps[i] EXCEPT !.retire = @ \ open,
                                    !.scopes = IF steps[i].epoch \in open THEN @ \cup steps[i].release ELSE @,
                                    !.release = IF steps[i].epoch \in open THEN {} ELSE @]]
    IN IF kept # << >>
       THEN ClaimAsk(SetCont(w1, ClaimsCont(kept, 1, FALSE, finish, Ticket(w1), stopped, {})), kept[1])
       ELSE Fin(w1, finish, stopped, FALSE, FALSE)

\* `start_claim_seq`: the claims await the stops of the engines whose storage they reclaim that
\* are not proven ended. Hazard `ReclaimUnproven`: they go out at once.
StartWith(w, steps, finish, stopped, Fin(_, _, _, _, _)) ==
    LET awaiting == IF "ReclaimUnproven" \in Hazards THEN {} ELSE Unproven(U(w), stopped)
    IN IF awaiting # {} THEN SetCont(w, ClaimsCont(steps, 1, FALSE, finish, 0, stopped, awaiting))
       ELSE BeginWith(w, steps, finish, stopped, Fin)

(***************************************************************************)
(* `finish_if_ended`: an update that ended and awaits no effect of its    *)
(* continuation leaves; the updater keeps nothing of it but how it ended, *)
(* which it keeps for good: a revision converges only if its update did   *)
(* not fail (`ConvergeAllowed`), whenever that update ended.              *)
(***************************************************************************)
\* Hazard `TrimEnds`: the daemon keeps only its last `EndedKept` ends, so the end of an update
\* that failed is lost once later updates end.
EndedKept == 1
KeepEnds(s) == IF "TrimEnds" \in Hazards /\ Len(s) > EndedKept THEN Tail(s) ELSE s

Settle(w) ==
    IF ~w.d.active \/ ~Ended(U(w).phase) \/ w.d.cont.k # "none" THEN w
    ELSE LET u == U(w)
             marks == IF u.phase = "rolled_back" /\ u.failed THEN w.d.unavailable \cup {u.digest}
                      ELSE w.d.unavailable
         IN [w EXCEPT !.d.active = FALSE, !.d.unavailable = marks, !.d.retire = @ \cup u.retire,
                      !.d.ended = KeepEnds(Append(w.d.ended, <<u.n, u.phase>>)), !.d.trial = FALSE,
                      !.d.u = NoUpdate]

\* `set_stage_and_emit`: the phase the update enters; the acknowledgements it waits for start
\* empty.
Enter(w, phase) == [w EXCEPT !.d.u.phase = phase, !.d.u.acked = {}]

StopAll(w, engines) == Fold(engines, w, LAMBDA x, e : Stop(x, e.launch))

HoldSanitizerAsk(w, launch, held) ==
    Ask(w, [k |-> "hold_sanitizer", ticket |-> Ticket(w), launch |-> launch, held |-> held])

\* `release_held_sanitizers`: releases every surviving serving world's held sanitizer (`held = FALSE`)
\* in ascending `nodes` index order right before an epoch update settles `abandoned` or `rolled_back`.
ReleaseHeldSanitizers(w) ==
    LET u == U(w)
        w0 == SetU(w, "sanHeld", {})
    IN FoldRange(Len(u.nodes), w0, LAMBDA x, i :
                 IF i \in u.sanHeld /\ i \notin u.prevExited
                 THEN HoldSanitizerAsk(x, u.nodes[i].launch, FALSE)
                 ELSE x)

(***************************************************************************)
(* The claims of an abandoned epoch update (`abandon_claims` and the      *)
(* abandon's end of `complete_claim_seq`): its target epoch, once claimed, *)
(* is retired everywhere once its targets are proven ended; an unclaimed  *)
(* one awaits retirement, as long as its targets are proven ended, and    *)
(* its storage stays held until they are otherwise.                       *)
(* `reply` tells the end of the last claim's reply from an end with no    *)
(* claim sent.                                                            *)
(***************************************************************************)
AbandonEnd(w, f, stopped, err, reply) ==
    LET w1 == IF (reply /\ ~err) \/ (~reply /\ f.claimed)
              THEN GrowOn(w, f.growHosts, U(w).nodes)
              ELSE LET proven == Unproven(U(w), stopped) = {}
                   IN IF proven THEN SetU(w, "retire", U(w).retire \cup {f.epoch})
                      ELSE Hold(w, UnprovenPairs(U(w), stopped), {f.epoch})
    IN Settle(ReleaseHeldSanitizers(w1))

AbandonClaims(w) ==
    LET u == U(w)
        steps == IF u.claimed THEN RetireSteps(w, {u.te}) ELSE << >>
        f == [NoFinish EXCEPT !.k = "abandon", !.epoch = u.te, !.growHosts = NodeHosts(u.targets),
                              !.claimed = u.claimed]
    IN IF u.form # "epoch" THEN w
       ELSE StartWith(w, steps, f, {u.targets[j].launch : j \in DOMAIN u.targets}, AbandonEnd)

(***************************************************************************)
(* `abandon`: the new is dropped before anything served it.               *)
(***************************************************************************)
Abandon(w) ==
    LET w0 == SetU(w, "failed", TRUE)
        u == U(w)
    IN IF u.form # "epoch"
       THEN \* A program update sent its engines no command: nothing is discarded on them.
            LET w1 == IF u.program.on THEN w0 ELSE Fold(u.nodes, w0, LAMBDA x, n : RollbackCmd(x, n, FALSE))
            IN Settle(Enter(w1, "abandoned"))
       ELSE LET w1 == StopAll(SetRec(w0, u.te, "status", "released"), u.targets)
                w2 == Enter(w1, "abandoned")
            \* With an effect in flight its end comes first, and the abandon's claims start then.
            IN IF w2.d.cont.k = "none" THEN AbandonClaims(w2) ELSE w2

(***************************************************************************)
(* The end of a claim sequence (`complete_claim_seq`, and with no claim   *)
(* sent `complete_claim_seq_ok`, `reply` FALSE).                          *)
(***************************************************************************)
PrepareClaimed(w, f) ==
    LET w1 == SetU(SetU(w, "claimed", TRUE), "retire", {})
    IN IF f.retire = {} THEN w1 ELSE GrowOn(w1, f.growHosts, f.engines)

ClaimsEnd(w, f, stopped, err, reply) ==
    CASE f.k = "prepare" ->
            IF Ended(U(w).phase) THEN AbandonClaims(w)
            ELSE IF err THEN Abandon(w)
            ELSE PrepareClaimed(w, f)
      [] f.k = "abandon" -> AbandonEnd(w, f, stopped, err, reply)
      [] f.k = "commit" -> Settle(GrowOn(w, f.growHosts, f.engines))
      [] f.k = "rollback" ->
            Settle(Enter(ReleaseHeldSanitizers(GrowOn(w, f.growHosts, U(w).nodes)), "rolled_back"))

BeginClaims(w, steps, finish, stopped) == BeginWith(w, steps, finish, stopped, ClaimsEnd)
StartClaims(w, steps, finish, stopped) == StartWith(w, steps, finish, stopped, ClaimsEnd)

\* `resolve_stops`: the stops the claim sequence awaits that are now resolved, `dropped`'s
\* (a launch whose stop ended without proof, 0 for none) and every engine proven ended; its
\* claims start once it awaits none. A rollback keeps awaiting a target whose stop ended
\* without proof, which may serve on, and asks its revocation: the rollback ends only once
\* every target is proven unable to serve, by its exit observed or its revocation completed.
ResolveStops(w, dropped) ==
    LET c == w.d.cont
        revoke == c.finish.k = "rollback" /\ dropped \in c.awaiting
    IN IF ~w.d.active \/ c.k # "claims" \/ c.ticket # 0 \/ c.awaiting = {} THEN w
       ELSE LET left == Unproven(U(w), c.awaiting) \ (IF revoke THEN {} ELSE {dropped})
                w1 == IF revoke
                      THEN Ask(w, [k |-> "revoke", ticket |-> Ticket(w), launch |-> dropped, epoch |-> U(w).te])
                      ELSE w
            IN IF left # {} THEN [w1 EXCEPT !.d.cont.awaiting = left]
               ELSE BeginClaims(SetCont(w1, NoCont), c.steps, c.finish, c.stopped)

(***************************************************************************)
(* `previous_serves`: a previous-epoch engine serves again on the way      *)
(* back; its epoch is routed to again from its first such engine.          *)
(***************************************************************************)
PreviousServes(w, i) ==
    LET u == U(w)
        e == u.nodes[i].epoch
        first == ~\E j \in u.acked : u.nodes[j].epoch = e
        w1 == IF first /\ u.form = "epoch" THEN Route(w, e, Whole) ELSE w
    IN SetU(w1, "acked", u.acked \cup {i})

PromotePrevious(w, i) ==
    PromoteCmd(w, U(w).nodes[i], U(w).recompute \/ U(w).untrusted, DrainsAcross(U(w), U(w).nodes[i]))

(***************************************************************************)
(* `progress` and what it fires.                                           *)
(***************************************************************************)
Prepared(u) ==
    CASE u.form = "generation" -> u.acked = DOMAIN u.nodes
      [] u.form = "epoch" -> u.targets # << >> /\ u.parked = DOMAIN u.targets
      [] OTHER -> FALSE

SwitchEach(w, ns) == Fold(ns, w, LAMBDA x, n : SwitchCmd(x, n, n.gen))
PromoteTargets(w, ts) ==
    Fold(ts, w, LAMBDA x, t : PromoteCmd(x, t, U(x).recompute, GrowsAcross(U(x), t)))

Switch(w) ==
    LET w1 == SetU(Enter(w, "switching"), "switchBegan", TRUE)
    IN IF U(w).form # "epoch" THEN SwitchEach(w1, U(w).nodes)
       ELSE PromoteTargets(w1, U(w).targets)

PublishHosts(w, hosts, epoch) ==
    Fold(hosts, w, LAMBDA x, h : Ask(x, [k |-> "publish", ticket |-> Ticket(x), host |-> h, epoch |-> epoch]))

CommitEach(w, ns) == Fold(ns, w, LAMBDA x, n : Cmd(x, n, "commit"))

\* `committed`: the decision is recorded, then the kept side released: in the epoch form every
\* host publishes the epoch, the previous engines are stopped and their storage is reclaimed
\* once they are proven ended (retired where no bystander executes the epoch, the moved
\* engines' scopes released where one does).
Committed(w) ==
    LET u == U(w)
    IN IF u.form # "epoch"
       THEN Settle(CommitEach(Enter(OnRecords(w, PreviousRecords(w), "committed"), "committed"), u.nodes))
       ELSE LET hosts == Sorted(Hosts(u))
                retired == {e \in PreviousEpochs(u) : BystandersOf(u, e) = << >>}
                shared == Sorted(PreviousEpochs(u) \ retired)
                w0 == OnRecords(SetRec(w, u.te, "status", "serving"), Sorted(retired \ {u.te}), "released")
                w1 == Enter(w0, "committed")
                w2 == StopAll(PublishHosts(w1, hosts, u.te), u.nodes)
                steps == FoldRange(Len(shared), ClaimSteps(hosts, u.te, u.targets, retired, << >>, 0),
                                   LAMBDA acc, s :
                                     acc \o ClaimSteps(hosts, shared[s], BystandersOf(u, shared[s]), {},
                                                       NodesOf(u, shared[s]), s))
            IN StartClaims(w2, steps,
                           [NoFinish EXCEPT !.k = "commit", !.growHosts = NodeHosts(u.nodes), !.engines = u.targets],
                           {u.nodes[i].launch : i \in DOMAIN u.nodes})

(***************************************************************************)
(* `progress_rollback`, `roll_back`, `progress_switch`, `progress`.        *)
(* `RollBack` enters `switching` with `back = TRUE` and finishes with      *)
(* `ProgressRollback`, so the progression has no mutual recursion.         *)
(***************************************************************************)
DrainNodes(w) ==
    FoldRange(Len(U(w).nodes), w, LAMBDA x, i :
                IF i \in U(x).drained THEN x
                ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch,
                              DrainsAcross(U(x), U(x).nodes[i]), ~U(x).recompute))

\* A target that keeps serving a replica the rollback could not return (`tstaying`) is not
\* drained.
DrainTargets(w) ==
    FoldRange(Len(U(w).targets), w, LAMBDA x, j :
                IF j \in U(x).tleft \/ U(x).targets[j].launch \in U(x).tstaying THEN x
                ELSE DrainCmd(x, U(x).targets[j], U(x).te,
                              GrowsAcross(U(x), U(x).targets[j]), ~U(x).recompute /\ ~U(x).untrusted))

\* The targets of `u` that left or keep serving a replica: those the rollback awaits no more.
TargetsGone(u) == {j \in DOMAIN u.targets : j \in u.tleft \/ u.targets[j].launch \in u.tstaying}

ProgressRollback(w) ==
    LET u == U(w)
        allServe == u.acked = DOMAIN u.nodes
        early == "EarlyRolledBack" \in Hazards
    \* Hazard `EarlyRolledBack`: the rollback ends once it is decided, whatever the engines
    \* acknowledged and whichever targets still run.
    IN IF ~allServe /\ ~early THEN w
       ELSE IF u.form # "epoch"
            THEN Settle(Enter(IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w,
                              "rolled_back"))
            ELSE LET w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
                 \* A target being started again ends first: its engine is stopped with the rest.
                 IN IF TargetsGone(U(w1)) # DOMAIN u.targets \/ U(w1).trelaunchDue # {}
                    THEN (IF early THEN Settle(Enter(w1, "rolled_back")) ELSE w1)
                    \* Every target left or serves on: each that left is stopped, and its storage
                    \* is reclaimed once they are proven ended. The target epoch is retired only
                    \* when no target serves on; else its claims keep the scopes of those that do
                    \* and release those of the ones that left, after the previous epochs'.
                    ELSE LET leaving == Filter(u.targets, LAMBDA t : t.launch \notin u.tstaying)
                             staying == Filter(u.targets, LAMBDA t : t.launch \in u.tstaying)
                             toStop == Filter(leaving, LAMBDA t : t.launch \notin u.texited)
                             retire == IF u.tstaying = {} THEN U(w1).retire \cup {u.te} ELSE U(w1).retire
                             w2 == StopAll(SetU(w1, "retire", {}), toStop)
                             kept == IF u.tstaying = {} THEN << >>
                                     ELSE ClaimSteps(Sorted(Hosts(u)), u.te, staying, {}, leaving,
                                                     Cardinality(PreviousEpochs(u)))
                         IN StartClaims(w2, RetireSteps(w2, retire) \o kept,
                                        [NoFinish EXCEPT !.k = "rollback", !.growHosts = NodeHosts(leaving)],
                                        {u.targets[j].launch : j \in DOMAIN u.targets} \ u.tstaying)

(***************************************************************************)
(* A program update (`UpdateForm::Program`): once every host of its       *)
(* engines holds the deployment package's source (`PrepareGeneration`),   *)
(* the first replica's engine builds the target's modules and takes its   *)
(* program (`Program` effect), every other replica then installs them     *)
(* from its node's copy; the update commits once every                    *)
(* replica took it, and its parked standbys install it then (effects whose *)
(* ends no update awaits). A replica that does not take it takes the      *)
(* update back by restoring every replica that did; a first replica that  *)
(* declines it as a generation's change leaves a generation update.       *)
(***************************************************************************)
ProgramReplicas(nodes) ==
    Fold(nodes, << >>, LAMBDA acc, n :
           IF n.launch = n.head THEN Append(acc, [host |-> n.host, launch |-> n.launch]) ELSE acc)

ProgramAsk(w, launch, build, restore) ==
    Ask(w, [k |-> "program", ticket |-> Ticket(w), launch |-> launch, build |-> build, restore |-> restore])
Pending(ticket, index, restore, replica) ==
    [ticket |-> ticket, index |-> index, restore |-> restore, replica |-> replica]
ProgramsCont(pending) == [NoCont EXCEPT !.k = "programs", !.pending = pending]

MarkSwapped(w, i, add) ==
    SetU(w, "program", [U(w).program EXCEPT !.swapped = Filter(@, LAMBDA x : x # i) \o (IF add THEN <<i>> ELSE << >>)])

StartProgram(w) ==
    LET first == U(w).program.replicas[1]
    IN ProgramAsk(SetCont(w, ProgramsCont(<<Pending(Ticket(w), 1, FALSE, 0)>>)), first.launch, TRUE, FALSE)

\* The serving epochs' records state the target's program, keeping the one they stated before.
SwitchProgramRecords(w) ==
    LET w1 == OnRecords(w, PreviousRecords(w), "switched")
    IN SetU(SetU(w1, "switchBegan", TRUE), "program", [U(w1).program EXCEPT !.switched = TRUE])

CommitProgram(w) ==
    LET w1 == OnRecords(w, PreviousRecords(w), "committed")
        w2 == Fold(U(w1).program.standbys, w1, LAMBDA x, s : ProgramAsk(x, s.launch, FALSE, FALSE))
    IN Settle(Enter(w2, "committed"))

ProgramRolledBack(w) ==
    LET w1 == IF U(w).program.switched THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w
    IN Settle(Enter(w1, "rolled_back"))

\* `program_roll_back`: every replica executing the target's program is restored to the serving
\* one, beside the program effects `rest` still in flight.
ProgramRollBack(w, rest) ==
    LET u == U(w)
        w1 == Enter(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "back", TRUE), "switching")
        st == Fold(u.program.swapped, [w |-> w1, p |-> rest], LAMBDA s, i :
                     [w |-> ProgramAsk(s.w, u.program.replicas[i].launch, FALSE, TRUE),
                      p |-> Append(s.p, Pending(Ticket(s.w), i, TRUE, 0))])
    IN IF st.p = << >> THEN ProgramRolledBack(st.w) ELSE SetCont(st.w, ProgramsCont(st.p))

ProgramBuilt(w, i, rest) ==
    LET w1 == SwitchProgramRecords(MarkSwapped(SetCont(w, NoCont), i, TRUE))
        replicas == U(w1).program.replicas
        others == [j \in 1..(Len(replicas) - 1) |-> IF j < i THEN j ELSE j + 1]
    IN IF others = << >> /\ rest = << >> THEN CommitProgram(w1)
       ELSE LET st == Fold(others, [w |-> Enter(w1, "switching"), p |-> rest], LAMBDA s, j :
                             [w |-> ProgramAsk(s.w, replicas[j].launch, FALSE, FALSE),
                              p |-> Append(s.p, Pending(Ticket(s.w), j, FALSE, 0))])
            IN IF st.p = << >> THEN CommitProgram(st.w) ELSE SetCont(st.w, ProgramsCont(st.p))

\* `send_prepare_commands`: each node is told to prepare the generation one past the update's
\* number, the same for every rank of a world, above every generation an engine prepared for an
\* earlier update (a rolled-back one included) or started at (1), and named by no other update.
PrepareCmd(w, node) == Send(w, [k |-> "prepare", to |-> node.launch, n |-> U(w).n, g |-> U(w).n + 1])
PrepareEach(w, ns) == Fold(ns, w, LAMBDA x, n : PrepareCmd(x, n))

\* `sources_copied`: every host of the update's engines holds the deployment package's source; a
\* program update has its first replica build the target's modules, a generation update has its
\* engines prepare.
SourcesCopied(w) == IF U(w).program.on THEN StartProgram(w) ELSE PrepareEach(w, U(w).nodes)

\* `source_hosts`: the hosts of the update's engines, its nodes' and its parked standbys'.
SourceHosts(u) == NodeHosts(u.nodes) \cup NodeHosts(u.program.standbys)

\* `prepare_generation`: with the deployment package's source a generation or program update
\* copies it to every host of its engines first, one copy at a time, then goes on: an engine
\* builds or installs a module of the source's digest from its own node's copy.
PrepareGeneration(w) ==
    LET u == U(w)
        hosts == IF u.source THEN Sorted(SourceHosts(u)) ELSE << >>
    IN IF hosts # << >>
       THEN Ask(SetCont(w, [NoCont EXCEPT !.k = "copies", !.hosts = hosts, !.next = 2, !.ticket = Ticket(w)]),
                [k |-> "copy", ticket |-> Ticket(w), host |-> hosts[1]])
       ELSE SourcesCopied(w)

\* `program_declined`: the update goes on as a generation's; the source was copied to every host
\* of its engines before the first replica built, so its engines prepare at once.
ProgramDeclined(w) ==
    LET w1 == SetU(SetCont(w, NoCont), "program", NoProgram)
    IN PrepareEach(w1, U(w1).nodes)

ProgramUnbuilt(w, rest) == Abandon(SetCont(w, IF rest # << >> THEN ProgramsCont(rest) ELSE NoCont))

\* A fault an engine reports: `incorrect` when it states a wrong value the engine computed
\* (non-finite logits, a device fault, corrupt weights; `FailureKind::Incorrect`), else `fault`.
IsFailure(r) == r.k \in {"fault", "incorrect"}

\* The update fails on report `r` (`roll_back` keeps the first failure): whether its failure is a
\* wrong value a target computed or an untrusted failure (`FailureKind::is_untrusted`) is that of
\* the first.
FailsOn(w, r) == IF ~U(w).failed THEN SetU(SetU(w, "incorrect", r.k = "incorrect"), "untrusted", TRUE) ELSE w
FailsUntrusted(w) == IF ~U(w).failed THEN SetU(w, "untrusted", TRUE) ELSE w
\* The update is abandoned on report `r` or on an untrusted failure (`abandon` states it).
AbandonsOn(w, r) == SetU(SetU(w, "incorrect", r.k = "incorrect"), "untrusted", IsFailure(r))
AbandonsUntrusted(w) == SetU(w, "untrusted", TRUE)

ProgramInstalled(w, i, rest, ok) ==
    IF ~ok THEN ProgramRollBack(FailsUntrusted(w), rest)
    ELSE LET w1 == MarkSwapped(w, i, TRUE)
         IN IF rest = << >> THEN CommitProgram(SetCont(w1, NoCont))
            ELSE SetCont(w1, ProgramsCont(rest))

\* A program effect of an update going back ended: a replica that took the target's program
\* after the update went back is restored too; once none is in flight the update ends.
ProgramRestoreDone(w, i, restore, rest, ok) ==
    LET u == U(w)
    IN IF ~((u.phase = "switching" /\ u.back) \/ u.phase = "abandoned") THEN w
       ELSE LET st == IF ~restore /\ ok
                      THEN LET w1 == MarkSwapped(w, i, TRUE)
                           IN [w |-> ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE),
                               p |-> Append(rest, Pending(Ticket(w1), i, TRUE, 0))]
                      ELSE IF restore THEN [w |-> MarkSwapped(w, i, FALSE), p |-> rest]
                      ELSE [w |-> w, p |-> rest]
            IN IF st.p # << >> THEN SetCont(st.w, ProgramsCont(st.p))
               ELSE IF u.phase = "abandoned" THEN Settle(SetCont(st.w, NoCont))
               ELSE ProgramRolledBack(SetCont(st.w, NoCont))

\* `program_done`: the end of a program effect of the update's swap.
ProgramDone(w, ticket, outcome) ==
    LET c == w.d.cont
        at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
        u == U(w)
    IN IF c.k # "programs" \/ at = 0 \/ ~w.d.active \/ ~u.program.on THEN w
       ELSE LET entry == c.pending[at]
                rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
                ok == outcome.k = "done"
            IN IF ~entry.restore /\ u.phase = "preparing" /\ ~u.back
               THEN IF ok THEN ProgramBuilt(w, entry.index, rest)
                    ELSE IF outcome.k = "declined" /\ rest = << >> THEN ProgramDeclined(w)
                    ELSE ProgramUnbuilt(w, rest)
               ELSE IF ~entry.restore /\ u.phase = "switching" /\ ~u.back
               THEN ProgramInstalled(w, entry.index, rest, ok)
               ELSE ProgramRestoreDone(w, entry.index, entry.restore, rest, ok)

\* `roll_back`: the switch run back, `failed` the index of the engine that is the failure
\* (0 for none).
RollBack(w, failed) ==
    IF ~w.d.active \/ (U(w).phase = "switching" /\ U(w).back) THEN w
    \* A program update switching its replicas' programs goes back by restoring them.
    ELSE IF U(w).program.on /\ U(w).phase = "switching" /\ U(w).form # "epoch"
    THEN ProgramRollBack(w, IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>)
    ELSE
    LET w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
        u == U(w1)
    IN IF u.form # "epoch"
       THEN LET w2 == FoldRange(Len(u.nodes), w1, LAMBDA x, i :
                                  IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                                  ELSE RollbackCmd(x, u.nodes[i], u.untrusted))
            IN ProgressRollback(w2)
       ELSE LET w2 == SetRec(w1, u.te, "status", "released")
                w3 == IF failed # 0 /\ failed \notin u.tleft
                      THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                      ELSE w2
                \* The previous epoch's engines: one gone is started again by its owner, one
                \* drained (parked) is promoted again, one never drained serves on.
                p == FoldRange(Len(u.nodes), [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>],
                               LAMBDA st, i :
                                 IF i \in u.prevExited
                                 THEN IF i \in U(st.w).relaunchDue THEN st
                                      ELSE [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i}),
                                                      !.relaunch = Append(@, i)]
                                 ELSE IF ~u.draining THEN [st EXCEPT !.still = Append(@, i)]
                                 ELSE [st EXCEPT !.promote = Append(@, i)])
                w4 == Fold(p.relaunch, p.w, LAMBDA x, i :
                             Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch]))
                w5 == Fold(p.promote, w4, LAMBDA x, i : PromotePrevious(x, i))
                w6 == Fold(p.still, w5, LAMBDA x, i : PreviousServes(x, i))
                \* Hazard `RetireEarly`: the target's storage retired as soon as the rollback is
                \* decided.
                w7 == IF "RetireEarly" \in Hazards
                      THEN Fold(RetireSteps(w6, {u.te}), w6, LAMBDA x, s : ClaimAsk(x, s))
                      ELSE w6
            IN ProgressRollback(w7)

\* An epoch update whose targets take part of the new requests (`share` below `Whole`): the
\* previous epoch serves the rest beside them, through the trial, and drains once the share is
\* whole.
Part(u) == u.form = "epoch" /\ u.share # Whole

\* `trial_progress`: on an epoch update's trial, the previous epoch drains once the share is
\* whole and stays parked until the commit stops it, and a commit asked meanwhile is made once it
\* drained and no target is being started again.
ProgressTrial(w) ==
    LET u == U(w)
        w1 == IF ~u.draining /\ ~Part(u) THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
        u1 == U(w1)
        drained == u1.draining /\ u1.drained = DOMAIN u1.nodes
    IN IF drained /\ u1.commitAsked /\ u1.trelaunchDue = {}
       THEN Committed(SetU(w1, "commitAsked", FALSE))
       ELSE w1

\* `commit_trial`: the commit of an update on trial. An epoch update commits with every new
\* request on its targets: a part share becomes whole and the previous epoch drains first, and a
\* target being started again ends first; until then the commit is asked.
\* Hazard `CommitPart`: the commit is made with the previous epoch serving a part of the new
\* requests.
CommitTrial(w) ==
    LET u == U(w)
    IN IF u.form # "epoch" THEN Committed(w)
       ELSE IF Part(u) /\ "CommitPart" \in Hazards THEN Committed(w)
       ELSE IF Part(u) THEN ProgressTrial(SetU(Route(SetU(w, "share", Whole), u.te, Whole), "commitAsked", TRUE))
       ELSE ProgressTrial(SetU(w, "commitAsked", TRUE))

ProgressSwitch(w) ==
    LET u == U(w)
        w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
              THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
        u1 == U(w1)
        \* With a part share the switch ends once every target serves, the previous epoch serving.
        \* An epoch's switch ends once no target lost on the way is being started again.
        done == IF Part(u) THEN u1.tserving = DOMAIN u1.targets /\ u1.trelaunchDue = {}
                ELSE IF u.form = "epoch" THEN u1.draining /\ u1.drained = DOMAIN u1.nodes
                                             /\ u1.trelaunchDue = {}
                ELSE u1.acked = DOMAIN u1.nodes
    IN IF ~done THEN w1
       ELSE LET commit == u1.commitAsked
                \* The previous epoch stays parked (or serving its part) through the trial.
                w2 == IF u.form # "epoch" THEN OnRecords(w1, PreviousRecords(w1), "switched")
                      ELSE SetRec(w1, u.te, "status", "trial")
                w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial")
            IN IF commit THEN CommitTrial(w3) ELSE w3

Progress(w) ==
    LET u == U(w)
    IN IF w.d.cont.k # "none" \/ ~w.d.active \/ u.program.on THEN w
       ELSE IF u.phase = "preparing" /\ Prepared(u) THEN Switch(w)
       ELSE IF u.phase = "switching" /\ ~u.back THEN ProgressSwitch(w)
       ELSE IF u.phase = "switching" /\ u.back THEN ProgressRollback(w)
       ELSE IF u.phase = "trial" /\ u.form = "epoch" THEN ProgressTrial(w)
       ELSE w

(***************************************************************************)
(* Reports, hellos and exits of engines.                                  *)
(***************************************************************************)
\* `node_of`: [i, target] of the engine of `launch` on `host`, i = 0 when none.
NodeOf(u, host, launch) ==
    LET t == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA x : x.host = host /\ x.launch = launch) ELSE 0
        n == FirstIndex(u.nodes, LAMBDA x : x.host = host /\ x.launch = launch)
    IN IF t # 0 THEN [i |-> t, target |-> TRUE] ELSE [i |-> n, target |-> FALSE]

\* The reports of a generation's preparation, switch and rollback, which name the update whose
\* command caused them.
UpdateReports == {"prepared", "prepare_failed", "switched", "rolled_back"}

\* Hazard `UntaggedReports`: a report of another update is taken as this update's.
GenerationReport(w, i, r) ==
    LET u == U(w)
    \* A program update commands its engines nothing: no report answers what it awaits. A report
    \* that another update's command caused answers nothing this update awaits.
    IN IF u.program.on THEN w
       ELSE IF r.k \in UpdateReports /\ r.n # u.n /\ "UntaggedReports" \notin Hazards THEN w
       ELSE IF u.phase = "preparing" THEN
          IF r.k = "prepared"
          THEN SetU(SetU(w, "nodes", [u.nodes EXCEPT ![i].gen = r.g]), "acked", u.acked \cup {i})
          ELSE IF r.k = "prepare_failed" \/ IsFailure(r) THEN Abandon(AbandonsOn(w, r)) ELSE w
       ELSE IF u.phase = "switching" /\ ~u.back /\ r.k = "switched" THEN SetU(w, "acked", u.acked \cup {i})
       ELSE IF (u.phase = "switching" /\ ~u.back /\ r.k = "rolled_back") \/ (u.phase = "trial" /\ r.k = "rolled_back")
            THEN RollBack(FailsUntrusted(w), i)
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "rolled_back" THEN SetU(w, "acked", u.acked \cup {i})
       ELSE IF ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ IsFailure(r)
            THEN RollBack(FailsOn(w, r), 0)
       ELSE w

TargetReport(w, j, r) ==
    LET u == U(w)
        t == u.targets[j]
    IN IF u.phase = "preparing" /\ r.k = "parked"
       THEN LET w1 == SetU(w, "targets", [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares])
                w2 == SetRec(w1, u.te, "gen", r.g)
            IN SetU(w2, "parked", u.parked \cup {j})
       ELSE IF u.phase = "preparing"
            THEN IF r.k = "drain_failed" THEN Abandon(AbandonsUntrusted(w))
                 ELSE IF IsFailure(r) \/ r.k = "prepare_failed" THEN Abandon(w) ELSE w
       ELSE IF u.phase = "switching" /\ ~u.back /\ r.k = "serving"
            THEN IF w.d.recs[u.te].gen # 0 /\ w.d.recs[u.te].gen # r.g THEN RollBack(w, j)
                 ELSE SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j})
       \* A rollback's target leaves once it drained, or once the daemon accounts that it holds no
       \* request any more (`handed_back`): every request it ran ended or generates where it
       \* continues, so nothing waits on the target's own drain, which may wait on what only the
       \* target's end releases. Stopping a target that leaves while sibling targets still serve or
       \* before every previous engine serves again frees its host's memory immediately instead of
       \* waiting on sibling lends that depend on that room; when this leave ends the wait,
       \* `ProgressRollback` stops all unproven leaving targets in the same step.
       ELSE IF u.phase = "switching" /\ u.back /\ r.k \in {"drained", "handed_back"}
            THEN IF t.launch \in u.tstaying THEN w
                 ELSE LET w1 == SetU(w, "tleft", u.tleft \cup {j})
                          u1 == U(w1)
                          endsWait == u1.acked = DOMAIN u1.nodes
                                      /\ TargetsGone(u1) = DOMAIN u1.targets
                                      /\ u1.trelaunchDue = {}
                      IN IF j \notin u.tleft /\ t.launch \notin u.texited /\ ~endsWait
                         THEN Stop(w1, t.launch) ELSE w1
       \* A target that drains for a rollback released memory on a host: the previous engines
       \* there grow into it, their request slots' step pages first (`ReleaseSteps`).
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "shrunk"
            THEN GrowOn(w, {r.host}, u.nodes)
       ELSE IF u.phase = "switching" /\ u.back
            THEN IF (IsFailure(r) \/ (r.k = "drain_failed" /\ (r.epoch = 0 \/ r.epoch = t.epoch)))
                    /\ j \notin u.tleft
                 THEN Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch) ELSE w
       ELSE IF ((u.phase = "switching" /\ ~u.back) \/ u.phase = "trial") /\ (IsFailure(r) \/ r.k = "drain_failed")
            THEN RollBack(FailsOn(w, r), j)
       ELSE w

PreviousReport(w, i, r) ==
    LET u == U(w)
    IN IF (u.phase = "switching" \/ (u.phase = "trial" /\ u.draining)) /\ r.k = "drained"
          /\ r.epoch = u.nodes[i].epoch
       THEN SetU(w, "drained", u.drained \cup {i})
       ELSE IF (u.phase = "switching" \/ u.phase = "trial") /\ ~u.back /\ u.draining
               /\ r.k = "drain_failed" /\ (r.epoch = 0 \/ r.epoch = u.nodes[i].epoch)
            THEN RollBack(FailsUntrusted(w), 0)
       ELSE IF u.phase = "switching" /\ u.back /\ r.k = "serving" THEN PreviousServes(w, i)
       \* A draining previous engine released memory on a host, its request slots' step pages
       \* (`ReleaseSteps`) or pages it gave back across layouts (`GiveBack`): the targets there
       \* grow into it, whether or not they map its regions.
       ELSE IF u.phase \in {"switching", "trial"} /\ ~u.back /\ r.k = "shrunk"
            THEN GrowOn(w, {r.host}, u.targets)
       \* A fault of a serving engine whose regions a target maps ends the update on the state
       \* before it, as a target's fault does: it cannot be told apart from one the target's
       \* writes into the shared regions caused. One of regions no target maps changes nothing.
       ELSE IF IsFailure(r) /\ ~DrainsAcross(u, u.nodes[i])
            THEN IF u.phase = "preparing" THEN Abandon(AbandonsOn(w, r))
                 ELSE IF (u.phase = "switching" /\ ~u.back) \/ u.phase = "trial" THEN RollBack(FailsOn(w, r), 0)
                 ELSE w
       ELSE w

ReportArrived(w, host, launch, r) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
    IN IF at.i = 0 THEN w
       ELSE IF u.form # "epoch" THEN GenerationReport(w, at.i, r)
       ELSE IF at.target THEN TargetReport(w, at.i, r)
       ELSE PreviousReport(w, at.i, r)

Hello(w, host, launch, build) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
    IN IF u.phase # "preparing" \/ at.i = 0 \/ ~at.target \/ u.form # "epoch" THEN w
       ELSE IF u.build = "" THEN SetU(w, "build", build)
       ELSE IF u.build = build THEN w
       ELSE Abandon(w)

\* `relaunch_target`: a target engine lost once the switch began, of an update whose plan relaunches
\* lost targets (`relaunch`), is started again at the target epoch in its place (a relaunch, whose
\* end is an input); the loss is a notice the controllers read (`Output::TargetLost`, which the
\* backend keeps, as every notice).
RelaunchTarget(w, j, launch) ==
    LET u == U(w)
    IN IF j \in u.trelaunchDue THEN w
       ELSE Ask(SetU(SetU(w, "trelaunchDue", u.trelaunchDue \cup {j}), "tlost", u.tlost \cup {j}),
                [k |-> "relaunch", ticket |-> Ticket(w), launch |-> launch])

\* `prove_exit`: the engine of `launch` was proven ended: its node reaped it. During an epoch
\* rollback before claims begin, a target's first proven exit freed its host's memory while sibling
\* targets may still wait on that room: grow the previous engines on its host at once.
ProveExit(w, launch) ==
    LET u == U(w)
        t == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA x : x.launch = launch) ELSE 0
        i == FirstIndex(u.nodes, LAMBDA x : x.launch = launch)
    IN IF t # 0
       THEN LET w1 == SetU(w, "texited", u.texited \cup {launch})
                siblingsRemain == ~(TargetsGone(U(w1)) = DOMAIN u.targets /\ u.trelaunchDue = {})
            IN IF u.phase = "switching" /\ u.back /\ w.d.cont.k = "none"
                  /\ launch \notin u.texited /\ siblingsRemain
               THEN GrowOn(w1, {u.targets[t].host}, u.nodes)
               ELSE w1
       ELSE IF i = 0 \/ u.form # "epoch" THEN w
       ELSE SetU(w, "prevExited", u.prevExited \cup {i})

Exit(w, host, launch) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
        i == at.i
    IN IF i = 0 THEN w
       ELSE IF u.form # "epoch" /\ u.program.on
            \* A program update's replica exited: the update is abandoned while the first
            \* replica builds, and goes back once the replicas switch.
            THEN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w))
                 ELSE IF u.phase = "switching" /\ ~u.back /\ u.switchBegan
                 THEN ProgramRollBack(FailsUntrusted(w), IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>)
                 ELSE w
       ELSE IF u.form # "epoch"
            THEN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w))
                 \* An engine that exits while the rollback runs sends no `RolledBack`.
                 ELSE IF u.phase = "switching" /\ u.back THEN SetU(w, "acked", u.acked \cup {i})
                 ELSE IF u.phase \in {"switching", "trial"} THEN RollBack(FailsUntrusted(w), i) ELSE w
       ELSE IF at.target
            \* Its node reaped it: the target is proven ended. During an epoch rollback before
            \* claims begin, its first proven exit freed its host's memory while sibling targets may
            \* still wait on that room: grow the previous engines on its host at once.
            THEN LET w1 == SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch})
                     siblingsRemain == ~(TargetsGone(U(w1)) = DOMAIN u.targets /\ u.trelaunchDue = {})
                 \* Lost once the switch began, on its way to the trial or on it, a target is started
                 \* again in its place when the plan relaunches lost targets, the controllers reading
                 \* the loss; otherwise the update rolls back at once, waiting for no start.
                 IN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w1))
                    ELSE IF u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back)
                    THEN IF u.relaunch THEN RelaunchTarget(w1, i, launch) ELSE RollBack(FailsUntrusted(w1), i)
                    ELSE IF u.phase = "switching" /\ u.back /\ w.d.cont.k = "none"
                            /\ launch \notin u.texited /\ siblingsRemain
                    THEN GrowOn(w1, {u.targets[i].host}, u.nodes)
                    ELSE w1
       ELSE LET w1 == SetU(w, "prevExited", u.prevExited \cup {i})
                \* A previous engine that exited serves no request: it counts as drained.
                w2 == IF u.phase \in {"switching", "trial"} /\ ~u.back THEN SetU(w1, "drained", u.drained \cup {i})
                      ELSE IF u.phase = "switching" /\ u.back
                      THEN LET w3 == SetU(w1, "drained", u.drained \ {i})
                           \* The previous epoch's engine exited during the rollback: it starts
                           \* again.
                           IN IF i \notin u.acked /\ i \notin u.relaunchDue
                              THEN Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                                       [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch])
                              ELSE w3
                      ELSE w1
            IN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w2)) ELSE w2

(***************************************************************************)
(* The end of a stop, and a command that did not reach its engine.        *)
(***************************************************************************)
\* `stop_ended`: only a proven end lets the storage the engine used be reclaimed; a stop that
\* ended without one leaves that storage held.
StopEnded(w, launch, proven) ==
    IF proven THEN ResolveStops(ProveExit(w, launch), 0) ELSE ResolveStops(w, launch)

\* `undelivered`: an engine the update needs to go forward fails it, as a fault does; one it needs
\* to go back by is stopped instead, and its replica serves nothing. A generation update's engine
\* whose rollback did not reach it runs the generation rolled back until its process ends: the
\* rollback counts it back only once its exit is observed (`Exit`), not when the stop is asked.
\* A generation command of another update (`n`, 0 when the command names none) is an earlier
\* update's, which ended: its loss is nothing to the update in flight.
Undelivered(w, host, launch, n) ==
    LET u == U(w)
        at == NodeOf(u, host, launch)
        i == at.i
    IN IF ~w.d.active \/ i = 0 \/ (n # 0 /\ n # u.n) THEN w
       ELSE IF at.target
            THEN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w))
                 ELSE IF (u.phase = "switching" /\ ~u.back) \/ u.phase = "trial" THEN RollBack(FailsUntrusted(w), i)
                 ELSE IF u.phase = "switching" /\ u.back /\ i \notin u.tleft
                 THEN Stop(SetU(w, "tleft", u.tleft \cup {i}), launch)
                 ELSE w
       ELSE IF u.form # "epoch"
            THEN IF u.phase = "preparing" THEN Abandon(AbandonsUntrusted(w))
                 ELSE IF u.phase = "switching" /\ u.back
                 THEN IF i \notin u.acked THEN Stop(w, launch) ELSE w
                 ELSE IF u.phase \in {"switching", "trial"} THEN RollBack(FailsUntrusted(w), i)
                 ELSE w
       ELSE IF u.phase \in {"switching", "trial"} /\ ~u.back /\ i \notin u.drained
            THEN Stop(SetU(w, "drained", u.drained \cup {i}), launch)
       ELSE IF u.phase = "switching" /\ u.back /\ i \notin u.acked
            THEN Stop(SetU(w, "acked", u.acked \cup {i}), launch)
       ELSE w

(***************************************************************************)
(* The storage held for engines not proven ended (`held`), and the        *)
(* retirement of the epochs awaiting it (`retire`) while no update is in  *)
(* flight.                                                                 *)
(***************************************************************************)
\* `prove_held`: the exit of the engine of launch `l`, which its node reaped, proves it ended: every
\* pair of the storage held for it goes, and an epoch no pair left names awaits retirement.
ProveHeld(w, l) ==
    LET gone == {p \in w.d.held : p[2] = l}
        left == w.d.held \ gone
        freed == {p[1] : p \in gone} \ {p[1] : p \in left}
    IN [w EXCEPT !.d.held = left, !.d.retire = @ \cup freed]

\* Every exit of a wake proves the storage held for its engine, whatever update is in flight or
\* none, before anything else moves. Hazard `DropIdleExits`: an exit taken while no update is in
\* flight is dropped, and the storage held for its engine stays held for good.
ProveHeldAll(w, es) ==
    Fold(es, w, LAMBDA x, e :
           IF e.k = "exit" /\ ~("DropIdleExits" \in Hazards /\ ~x.d.active) THEN ProveHeld(x, e.launch) ELSE x)

\* `layout_steps`: each epoch `nodes` serve, ascending, claimed on every host of `hosts` keeping
\* every scope it executes there, each claim retiring `retire`; one batch per serving epoch.
LayoutSteps(nodes, hosts, retire) ==
    LET hs == Sorted(ToSet(hosts))
        serving == Sorted({nodes[i].epoch : i \in DOMAIN nodes})
    IN FoldRange(Len(serving), << >>, LAMBDA acc, i :
         acc \o ClaimSteps(hs, serving[i], Filter(nodes, LAMBDA n : n.epoch = serving[i]), retire, << >>, i - 1))

\* `retire_queued`: with nothing in flight, the epochs awaiting retirement are retired by claims of
\* the layout that serves now, which the leader states (`nodes`, `hosts`); with no claim to send
\* nothing changes, and so it does while an update, a retention or a retirement is in flight.
RetireQueued(w, input) ==
    IF w.d.active \/ w.d.retention.on \/ w.d.retirement.on \/ w.d.retire = {} THEN w
    ELSE LET steps == LayoutSteps(input.nodes, input.hosts, w.d.retire)
         IN IF steps = << >> THEN w
            ELSE ClaimAsk([w EXCEPT !.d.retirement = [on |-> TRUE, retiring |-> w.d.retire, steps |-> steps,
                                                       cursor |-> 1, ticket |-> Ticket(w), err |-> FALSE]],
                          steps[1])

\* `retirement_claimed`: the next claim of the retirement, past the rest of a refused claim's batch;
\* after the last, the retirement ends, and the epochs it retired no longer await retirement unless
\* a claim was refused.
RetirementClaimed(w, ok) ==
    LET r == w.d.retirement
        batch == r.steps[r.cursor].batch
        after == {j \in (r.cursor + 1)..Len(r.steps) : ok \/ r.steps[j].batch # batch}
        cursor == IF after = {} THEN Len(r.steps) + 1 ELSE CHOOSE j \in after : \A x \in after : j <= x
        err == r.err \/ ~ok
    IN IF cursor <= Len(r.steps)
       THEN ClaimAsk([w EXCEPT !.d.retirement.cursor = cursor, !.d.retirement.err = err,
                               !.d.retirement.ticket = Ticket(w)], r.steps[cursor])
       ELSE [w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF err THEN @ ELSE @ \ r.retiring]

\* Whether `ticket` is the claim in flight of the retirement in flight.
Retires(w, ticket) == w.d.retirement.on /\ w.d.retirement.ticket = ticket

(***************************************************************************)
(* `Update::advance`: each event while the update has not left, an ended  *)
(* update awaiting only the proof that the engines it stopped ended, then *)
(* `progress`. Every exit first proves the storage held for its engine;   *)
(* beyond that, with no update or a recovery in flight, nothing moves.    *)
(***************************************************************************)
Events(w, es) ==
    Fold(es, w, LAMBDA x, e :
           IF ~x.d.active THEN x
           ELSE IF Ended(U(x).phase) THEN (IF e.k = "exit" THEN ProveExit(x, e.launch) ELSE x)
           ELSE CASE e.k = "hello" -> Hello(x, e.host, e.launch, e.build)
                  [] e.k = "report" -> ReportArrived(x, e.host, e.launch, e.r)
                  [] e.k = "exit" -> Exit(x, e.host, e.launch))

AdvanceUpdater(w, es) ==
    LET w0 == ProveHeldAll(w, es)
    IN IF ~w0.d.active \/ U(w0).form = "recovery" THEN w0
       ELSE Settle(Progress(ResolveStops(Events(w0, es), 0)))

(***************************************************************************)
(* Starting an update (`apply_update`).                                   *)
(***************************************************************************)
\* `prepare_epoch`: each target spawned in turn, then the target epoch claimed on every host.
ClaimPrepared(w) ==
    LET u == U(w)
    IN StartClaims(w, ClaimSteps(Sorted(Hosts(u)), u.te, u.targets, u.retire, << >>, 0),
                   [NoFinish EXCEPT !.k = "prepare", !.retire = u.retire, !.engines = u.nodes \o u.bystanders,
                                    !.growHosts = Hosts(u)],
                   {})

SpawnAsk(w, launch) == Ask(w, [k |-> "spawn", ticket |-> Ticket(w), launch |-> launch])

HeadIndices(nodes) ==
    FoldRange(Len(nodes), << >>, LAMBDA acc, i :
        IF nodes[i].launch = nodes[i].head THEN Append(acc, i) ELSE acc)

StartSpawnTargets(w) ==
    LET u == U(w)
    IN IF u.launches # << >>
       THEN SpawnAsk(SetCont(w, [NoCont EXCEPT !.k = "spawns", !.next = 1, !.ticket = Ticket(w)]), u.launches[1].launch)
       ELSE Abandon(w)

\* An epoch update with no target launches has no engine to serve its epoch: it is refused at
\* preparation (abandoned at once), so no route ever names an epoch nothing started. Otherwise it
\* holds every moved serving world's sanitizer (`hold_sanitizer`, `held = TRUE`) before spawning
\* any target engine.
PrepareEpoch(w) ==
    LET u == U(w)
        heads == HeadIndices(u.nodes)
    IN IF u.launches = << >> THEN Abandon(w)
       ELSE IF heads = << >> THEN StartSpawnTargets(w)
       ELSE LET st == Fold(heads, [w |-> w, p |-> << >>], LAMBDA s, idx :
                        [w |-> HoldSanitizerAsk(s.w, u.nodes[idx].launch, TRUE),
                         p |-> Append(s.p, Pending(Ticket(s.w), idx, FALSE, 0))])
            IN SetCont(st.w, [NoCont EXCEPT !.k = "sanitizers", !.pending = st.p])

\* `sanitizer_held_done`: the end of a `hold_sanitizer` (`held = TRUE`) effect in flight before an
\* epoch update spawns its targets.
SanitizerHeldDone(w, ticket, outcome) ==
    LET c == w.d.cont
        at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
        u == U(w)
    IN IF c.k # "sanitizers" \/ at = 0 \/ ~w.d.active THEN w
       ELSE LET entry == c.pending[at]
                rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
                ok == outcome.k = "done"
                w1 == IF ok THEN SetU(w, "sanHeld", u.sanHeld \cup {entry.index}) ELSE w
            IN IF rest # << >>
               THEN LET w2 == SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest])
                    IN IF ~ok /\ ~Ended(U(w2).phase) THEN Abandon(w2) ELSE w2
               ELSE LET w2 == SetCont(w1, NoCont)
                    IN IF Ended(U(w2).phase) THEN AbandonClaims(w2)
                       ELSE IF ~ok THEN Abandon(w2)
                       ELSE StartSpawnTargets(w2)

\* The update `input` describes, as the apply constructed it, at its first phase.
NewUpdate(input, d) ==
    LET replicas == ProgramReplicas(input.nodes)
    IN [NoUpdate EXCEPT
          !.n = input.n,
          !.form = IF input.form \in {"generation", "program"} THEN "generation" ELSE input.form,
          !.digest = input.digest, !.se = input.se, !.phase = "preparing", !.nodes = input.nodes,
          !.tmods = input.tmods, !.source = input.source, !.te = input.te, !.launches = input.launches,
          !.recompute = input.recompute, !.complete = input.complete,
          !.share = IF "share" \in DOMAIN input THEN input.share ELSE Whole,
          \* Whether a target lost once the switch began is started again (`EpochPlan::relaunch`).
          !.relaunch = IF "relaunch" \in DOMAIN input THEN input.relaunch ELSE FALSE,
          !.tlayouts = input.tlayouts,
          \* An epoch update retires with its first claim the epochs earlier updates dropped.
          !.retire = IF input.form = "epoch" THEN d.retire ELSE {},
          !.bystanders = input.bystanders,
          \* A program update swaps the programs of the replicas holding a world's first rank.
          !.program = IF input.form = "program" /\ replicas # << >>
                      THEN [NoProgram EXCEPT !.on = TRUE, !.replicas = replicas, !.standbys = input.standbys]
                      ELSE NoProgram,
          !.replicas = input.replicas, !.rhosts = input.rhosts]

(***************************************************************************)
(* A recovery (`UpdateForm::Recovery`): its epoch is recorded preparing,  *)
(* every closed replica's engine is started at it at once (`Restart`).    *)
(* Once every start ended, an epoch some replica started serves: it is    *)
(* recorded serving, routed to, published by every host, and the recovery *)
(* commits, ending once every publication ended; with none started it is *)
(* released and the recovery abandoned. A start that failed leaves its    *)
(* replica serving nothing and is the recovery's failure. An engine that  *)
(* started is adopted into supervision as serving the epoch.              *)
(***************************************************************************)
\* Hazard `ServeUnstarted`: the epoch is recorded serving and routed to with no replica started.
RecoverySettle(w) ==
    LET u == U(w)
        started == u.started # {} \/ "ServeUnstarted" \in Hazards
        w1 == IF u.rfailed \/ u.started = {} THEN SetU(w, "failed", TRUE) ELSE w
        w2 == Record(w1, u.te, [status |-> IF started THEN "serving" ELSE "released", mods |-> u.tmods,
                                prev |-> "none", gen |-> 0])
    IN IF ~started THEN Settle(Enter(w2, "abandoned"))
       ELSE LET st == Fold(u.rhosts, [w |-> Route(w2, u.te, Whole), p |-> << >>], LAMBDA s, h :
                             [w |-> Ask(s.w, [k |-> "publish", ticket |-> Ticket(s.w), host |-> h, epoch |-> u.te]),
                              p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, 0))])
            IN IF st.p # << >>
               THEN Enter(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), "committed")
               ELSE Settle(Enter(st.w, "committed"))

StartRecovery(w, input) ==
    LET w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE]
        w2 == Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
        \* Every replica starts at once: the starts are independent of one another.
        st == Fold(input.replicas, [w |-> w2, p |-> << >>], LAMBDA s, r :
                     [w |-> Ask(s.w, [k |-> "restart", ticket |-> Ticket(s.w), replica |-> r.replica, epoch |-> input.te]),
                      p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, r.replica))])
    IN IF st.p # << >> THEN SetCont(st.w, [NoCont EXCEPT !.k = "restarts", !.pending = st.p])
       ELSE RecoverySettle(st.w)

RecoveryRestartDone(w, ticket, replica, outcome) ==
    LET c == w.d.cont
        u == U(w)
        rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
        started == outcome.k = "started"
    IN IF c.k # "restarts" \/ rest = c.pending \/ u.form # "recovery" THEN w
       ELSE LET w1 == IF started
                      THEN Send(SetU(w, "started", u.started \cup {[replica |-> replica, launch |-> outcome.launch]}),
                                [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te])
                      ELSE SetU(w, "rfailed", TRUE)
            IN IF rest # << >> THEN [w1 EXCEPT !.d.cont.pending = rest]
               ELSE RecoverySettle(SetCont(w1, NoCont))

RecoveryPublished(w, ticket) ==
    LET c == w.d.cont
        rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
    IN IF c.k # "publications" \/ rest = c.pending THEN w
       ELSE IF rest # << >> THEN [w EXCEPT !.d.cont.pending = rest]
       ELSE Settle(SetCont(w, NoCont))

\* One update at a time, and none while a retirement's claims are in flight.
ApplyUpdate(w, input) ==
    IF w.d.active \/ w.d.retirement.on THEN w
    ELSE IF input.form = "recovery" THEN StartRecovery(w, input)
    ELSE LET w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE,
                             !.d.retire = IF input.form = "epoch" THEN {} ELSE @]
             w2 == IF input.form = "epoch"
                   THEN Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
                   ELSE w1
         \* A program update, as a generation update, copies the source first (`PrepareGeneration`).
         \* Hazard `ProgramUncopied`: a program update's first replica builds at once, before any
         \* node was given the source.
         IN IF U(w2).program.on /\ "ProgramUncopied" \in Hazards THEN StartProgram(w2)
            ELSE IF input.form = "epoch" THEN PrepareEpoch(w2)
            ELSE PrepareGeneration(w2)

(***************************************************************************)
(* The retention of the weights of epochs no replica serves               *)
(* (`Input::Retain`): every engine of theirs not reaped already is        *)
(* stopped, and once every stop proved its end each host keeps the        *)
(* weights of each epoch (`KeepWeights`); a stop that ended without proof *)
(* keeps them from being kept. Its end is `retained`. A retention while   *)
(* another, or a retirement, is in flight is refused.                     *)
(***************************************************************************)
Retains(w, ticket) ==
    w.d.retention.on /\ (\/ \E i \in DOMAIN w.d.retention.stopping : w.d.retention.stopping[i].ticket = ticket
                         \/ ticket \in ToSet(w.d.retention.keeping))

Retained(w, kept) == Send([w EXCEPT !.d.retention = NoRetention], [k |-> "retained", kept |-> kept])

\* Hazard `RetainUnproven`: the hosts keep the weights though a stop ended without proof.
RetentionProgress(w) ==
    LET r == w.d.retention
    IN IF ~r.on \/ r.stopping # << >> \/ r.keeping # << >> THEN w
       ELSE IF r.began THEN Retained(w, ~r.failed)
       ELSE IF r.unproven /\ "RetainUnproven" \notin Hazards THEN Retained(w, FALSE)
       ELSE LET pairs == FoldRange(Len(r.hosts), << >>, LAMBDA acc, h :
                           acc \o [e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]])
                st == Fold(pairs, [w |-> w, p |-> << >>], LAMBDA s, x :
                             [w |-> Ask(s.w, [k |-> "keep", ticket |-> Ticket(s.w), host |-> x.host, epoch |-> x.epoch,
                                              toHost |-> FALSE]),
                              p |-> Append(s.p, Ticket(s.w))])
            IN IF st.p # << >> THEN [st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p]
               ELSE Retained(st.w, ~r.failed)

Retain(w, input) ==
    IF w.d.retention.on \/ w.d.retirement.on THEN Send(w, [k |-> "retained", kept |-> FALSE])
    ELSE LET st == Fold(input.engines, [w |-> w, s |-> << >>], LAMBDA x, l :
                          IF l \in input.reaped THEN x
                          ELSE [w |-> Stop(x.w, l), s |-> Append(x.s, [ticket |-> Ticket(x.w), launch |-> l])])
         IN RetentionProgress([st.w EXCEPT !.d.retention = [NoRetention EXCEPT !.on = TRUE, !.epochs = input.epochs,
                                                                 !.hosts = input.hosts, !.stopping = st.s]])

RetentionStopped(w, ticket, outcome) ==
    RetentionProgress([w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                                !.d.retention.unproven = @ \/ outcome.k # "done"])

RetentionKept(w, ticket, outcome) ==
    RetentionProgress([w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                                !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}])

(***************************************************************************)
(* The ends of the effects (`handle_done`).                               *)
(***************************************************************************)
\* `reply_source_copied`: the next host's copy, then the preparation or the program update's first
\* program; a copy that failed abandons the update before any engine was asked anything.
SourceCopied(w, c, ok) ==
    IF Ended(U(w).phase) THEN Settle(w)
    ELSE IF ~ok THEN Settle(Enter(SetU(w, "failed", TRUE), "abandoned"))
    ELSE IF c.next <= Len(c.hosts)
    THEN Ask(SetCont(w, [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)]),
             [k |-> "copy", ticket |-> Ticket(w), host |-> c.hosts[c.next]])
    ELSE SourcesCopied(w)

\* `reply_spawned`: a spawn that started an engine, or may have, makes it a target; one the
\* node refused abandons the update. An update abandoned meanwhile stops what the spawn started.
Spawned(w, c, ok, lost) ==
    LET u == U(w)
        l == u.launches[c.next]
        w1 == IF ok \/ lost
              THEN SetU(w, "targets", Append(u.targets, [launch |-> l.launch, host |-> l.host, head |-> l.head,
                                                         layout |-> l.layout, epoch |-> l.epoch, scopes |-> l.scopes,
                                                         gen |-> 0, shares |-> "none"]))
              ELSE w
    IN IF Ended(u.phase) THEN AbandonClaims(IF ok \/ lost THEN Stop(w1, l.launch) ELSE w1)
       ELSE IF ~ok THEN Abandon(w1)
       ELSE IF c.next < Len(u.launches)
       THEN SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)]),
                     u.launches[c.next + 1].launch)
       ELSE ClaimPrepared(w1)

\* `reply_claimed`: the next claim; one refused ends the claims of its batch.
Claimed(w, c, ok) ==
    LET batch == c.steps[c.cursor].batch
        after == {j \in (c.cursor + 1)..Len(c.steps) : ok \/ c.steps[j].batch # batch}
        cursor == IF after = {} THEN Len(c.steps) + 1 ELSE CHOOSE j \in after : \A x \in after : j <= x
        err == c.err \/ ~ok
    IN IF cursor <= Len(c.steps)
       THEN ClaimAsk(SetCont(w, ClaimsCont(c.steps, cursor, err, c.finish, Ticket(w), c.stopped, {})), c.steps[cursor])
       ELSE ClaimsEnd(w, c.finish, c.stopped, err, TRUE)

\* `reply`: the end of the effect in flight of the update's continuation goes on with it; the end
\* of any other changes nothing.
Reply(w, ticket, effect, outcome) ==
    LET c == w.d.cont
        w0 == SetCont(w, NoCont)
        ok == outcome.k = "done"
    IN IF c.k = "copies" /\ effect.k = "copy" /\ c.ticket = ticket THEN SourceCopied(w0, c, ok)
       ELSE IF c.k = "spawns" /\ effect.k = "spawn" /\ c.ticket = ticket THEN Spawned(w0, c, ok, outcome.k = "unknown")
       ELSE IF c.k = "claims" /\ c.ticket # 0 /\ effect.k = "claim" /\ c.ticket = ticket THEN Claimed(w0, c, ok)
       ELSE w

\* `handle_relaunched`: the previous epoch's engine a rollback asked to start again serves at the
\* launch it started at, or did not start. One that did not start leaves its replica to the
\* targets the outcome names still serving it (`beside`), when the update did not fail on a wrong
\* value a target computed and each is a live target that is not draining yet (`ServeOn`): they
\* keep serving it (`tstaying`) and the target epoch's record serves again. Otherwise the replica
\* serves nothing, and the rollback goes on without it.
\* `target_relaunched`: the target `j` lost on trial serves again at the launch it started at, in
\* its place; on the way back it is stopped with the other targets. One that did not start rolls
\* the trial back.
\* Hazard `RelaunchStale`: the target keeps the launch it was lost at.
\* Hazard `RelaunchFailedServes`: a target that did not start leaves the trial going on.
TargetRelaunched(w, j, previous, outcome) ==
    LET u == U(w)
        w1 == SetU(w, "trelaunchDue", u.trelaunchDue \ {j})
    IN IF outcome.k = "started"
       THEN LET launch == outcome.launch
                targets == IF "RelaunchStale" \in Hazards THEN u.targets
                           ELSE [k \in DOMAIN u.targets |->
                                   [u.targets[k] EXCEPT !.launch = IF k = j THEN launch ELSE @,
                                                        !.head = IF @ = previous THEN launch ELSE @]]
                w2 == SetU(SetU(w1, "targets", targets), "tlost", u.tlost \ {j})
                u2 == U(w2)
                endsWait == u2.acked = DOMAIN u2.nodes
                            /\ TargetsGone(u2) = DOMAIN u2.targets
                            /\ u2.trelaunchDue = {}
                w3 == IF u.back
                      THEN IF launch \notin u2.tstaying /\ launch \notin u2.texited /\ ~endsWait
                           THEN Stop(w2, launch) ELSE w2
                      ELSE SetU(w2, "tleft", u.tleft \ {j})
            IN Settle(Progress(w3))
       ELSE IF u.back \/ "RelaunchFailedServes" \in Hazards THEN Settle(Progress(w1))
       ELSE Settle(RollBack(FailsUntrusted(w1), 0))

\* `serve_on`: the targets of launches `ls` may keep serving a replica: there is one at least,
\* the targets are not draining yet, and each is a target that has not left, ended or been lost.
ServeOn(u, ls) ==
    /\ u.form = "epoch" /\ ls # {} /\ ~u.tdraining
    /\ \A l \in ls : /\ \E j \in DOMAIN u.targets : u.targets[j].launch = l /\ j \notin u.tleft
                     /\ l \notin u.texited
                     /\ ~\E j \in u.trelaunchDue \cup u.tlost : u.targets[j].launch = l

Relaunched(w, previous, outcome) ==
    LET u == U(w)
        i == FirstIndex(u.nodes, LAMBDA n : n.launch = previous)
        j == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA t : t.launch = previous) ELSE 0
    IN IF w.d.active /\ j # 0 /\ j \in u.trelaunchDue THEN TargetRelaunched(w, j, previous, outcome)
       ELSE IF ~w.d.active \/ ~(u.phase = "switching" /\ u.back) \/ i = 0 THEN w
       ELSE IF outcome.k = "started"
       THEN LET launch == outcome.launch
                nodes == [k \in DOMAIN u.nodes |->
                            [u.nodes[k] EXCEPT !.launch = IF k = i THEN launch ELSE @,
                                               !.head = IF @ = previous THEN launch ELSE @]]
                w1 == SetU(SetU(w, "nodes", nodes), "relaunchDue", u.relaunchDue \ {i})
            IN Settle(Progress(PreviousServes(w1, i)))
       ELSE LET w1 == SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i})
                w2 == IF ~u.incorrect /\ ServeOn(u, outcome.beside)
                      THEN SetRec(SetU(w1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving")
                      ELSE w1
            IN Settle(Progress(w2))

\* `handle_revoked`: a target whose stop ended without proof was revoked: no replica routes to its
\* epoch and its storage's leases are revoked, so nothing it computes reaches a client or the
\* storage. It counts as proven unable to serve, and the claims the rollback awaits go on.
RevocationDone(w, launch, outcome) ==
    LET u == U(w)
    IN IF ~w.d.active \/ u.form # "epoch" \/ outcome.k # "done"
          \/ ~\E j \in DOMAIN u.targets : u.targets[j].launch = launch
       THEN w
       ELSE ResolveStops(SetU(w, "texited", u.texited \cup {launch}), 0)

HandleDone(w, input) ==
    LET t == input.ticket
        e == input.effect
        o == input.outcome
        w0 == IF e.k # "command" THEN [w EXCEPT !.d.asked = @ \ {t}] ELSE w
    \* A recovery takes the ends of its own restarts and publications, the retention in
    \* flight its own; any other end is of an effect nothing of the recovery depends on.
    IN IF w0.d.active /\ U(w0).form = "recovery"
       THEN CASE e.k = "restart" -> RecoveryRestartDone(w0, t, e.replica, o)
              [] e.k = "publish" -> RecoveryPublished(w0, t)
              [] e.k = "keep" /\ Retains(w0, t) -> RetentionKept(w0, t, o)
              [] e.k = "stop" /\ Retains(w0, t) -> RetentionStopped(w0, t, o)
              [] OTHER -> w0
       ELSE CASE e.k \in {"copy", "spawn"} -> Reply(w0, t, e, o)
              \* A claim is the retirement's, which runs only while no update is in flight, or the
              \* update's continuation's.
              [] e.k = "claim" -> IF Retires(w0, t) THEN RetirementClaimed(w0, o.k = "done") ELSE Reply(w0, t, e, o)
              [] e.k = "keep" -> IF Retains(w0, t) THEN RetentionKept(w0, t, o) ELSE w0
              [] e.k = "command" -> Settle(Progress(Undelivered(w0, e.host, e.launch, e.n)))
              [] e.k = "stop" -> IF Retains(w0, t) THEN RetentionStopped(w0, t, o)
                                 ELSE Settle(Progress(StopEnded(w0, e.launch, o.k = "done")))
              [] e.k = "relaunch" -> Relaunched(w0, e.launch, o)
              [] e.k = "revoke" -> Settle(Progress(RevocationDone(w0, e.launch, o)))
              [] e.k = "program" -> ProgramDone(w0, t, o)
              [] e.k = "hold_sanitizer" -> IF e.held THEN SanitizerHeldDone(w0, t, o) ELSE w0
              [] e.k \in {"publish", "restart"} -> w0

\* An end of nothing awaited: counted, and nothing else changes.
Awaited(d, input) == input.effect.k = "command" \/ input.ticket \in d.asked

(***************************************************************************)
(* The operator's and the trial's decisions. A recovery commits once its  *)
(* replicas started, which no decision changes.                           *)
(***************************************************************************)
CommitUpdate(w) ==
    LET u == U(w)
    IN IF ~w.d.active \/ u.form = "recovery" THEN w
       ELSE IF u.phase = "preparing" \/ (u.phase = "switching" /\ ~u.back) THEN SetU(w, "commitAsked", TRUE)
       ELSE IF u.phase = "trial" THEN Settle(CommitTrial(w))
       ELSE w

RollbackUpdate(w) ==
    LET u == U(w)
    IN IF ~w.d.active \/ u.form = "recovery" THEN w
       ELSE IF u.phase = "preparing" THEN Settle(Abandon(w))
       ELSE IF (u.phase = "switching" /\ ~u.back) \/ u.phase = "trial" THEN Settle(RollBack(w, 0))
       ELSE w

(***************************************************************************)
(* `steer`: the step options of an epoch update in flight change while it *)
(* has not ended or turned back (`Input::Steer`): how migrated requests   *)
(* continue (`recompute`), and the share of new requests its targets      *)
(* take, which changes until the previous epoch drains. A whole share     *)
(* drains it; any other update, and a share once the drain began, are     *)
(* left as they are.                                                      *)
(***************************************************************************)
SteerUpdate(w, input) ==
    LET u == U(w)
    IN IF ~w.d.active \/ u.form # "epoch" \/ u.back \/ Ended(u.phase) THEN w
       ELSE LET share == IF u.draining THEN u.share ELSE input.share
                w1 == SetU(SetU(w, "recompute", input.recompute), "share", share)
                w2 == IF share # u.share /\ u.tserving # {} THEN Route(w1, u.te, share) ELSE w1
            IN Settle(Progress(w2))

(***************************************************************************)
(* Revisions: `revs[n]` = [result], `cur` the revision `current` names (0  *)
(* for none). A revision converges once its update committed, or with no   *)
(* update when its change took effect in place; a committed update may     *)
(* still be in flight, awaiting the ends of the effects that release what  *)
(* it kept, and cannot roll back. A start brings up the stored package of  *)
(* `current`.                                                              *)
(***************************************************************************)
UpdateEnded(d, n, phase) == \E k \in DOMAIN d.ended : d.ended[k] = <<n, phase>>
UpdateFailed(d, n) == UpdateEnded(d, n, "rolled_back") \/ UpdateEnded(d, n, "abandoned")
InFlight(d, n) == d.active /\ d.u.n = n

\* Hazard `ConvergeInFlight`: a revision converges while its update is in flight in any phase.
ConvergeAllowed(d, n) ==
    /\ n \in DOMAIN d.revs
    /\ d.revs[n].result = "converging"
    /\ ~InFlight(d, n) \/ d.u.phase = "committed" \/ "ConvergeInFlight" \in Hazards
    /\ ~UpdateFailed(d, n) \/ "UncheckedConverge" \in Hazards

\* A change ends without converging when its update did not commit, or when the leader refuses
\* it: only while another update that has not committed is in flight. While another update that
\* committed is in flight, awaiting the ends of the effects that release what it kept, the change
\* waits for it to end and then begins.
\* Hazard `RefuseCommitted`: a change is refused while a committed update is in flight.
EndAllowed(d, n) ==
    /\ n \in DOMAIN d.revs
    /\ d.revs[n].result = "converging"
    /\ ~(d.active /\ d.u.n # n /\ d.u.phase = "committed") \/ "RefuseCommitted" \in Hazards

Allowed(d, input) ==
    CASE input.k = "begin" -> /\ input.rev \notin DOMAIN d.revs
                              /\ \A m \in DOMAIN d.revs : m < input.rev
      [] input.k = "converged" -> ConvergeAllowed(d, input.rev)
      [] input.k = "ended" -> EndAllowed(d, input.rev)
      [] input.k = "start" -> /\ input.rev = d.cur \/ "StartNewest" \in Hazards
                              /\ input.rev \in DOMAIN d.revs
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
            LET d1 == SetRev(d, input.rev, [result |-> "converging"])
            IN IF "EarlyCurrent" \in Hazards THEN [d1 EXCEPT !.cur = input.rev] ELSE d1
      [] input.k = "converged" ->
            Prune([SetRev(d, input.rev, [d.revs[input.rev] EXCEPT !.result = "converged"]) EXCEPT !.cur = input.rev])
      [] input.k = "ended" -> SetRev(d, input.rev, [d.revs[input.rev] EXCEPT !.result = input.outcome])
      [] input.k = "abandon" ->
            LET old == d.revs
            IN [d EXCEPT !.revs = [n \in DOMAIN old |->
                                     IF old[n].result = "converging" THEN [old[n] EXCEPT !.result = "abandoned"]
                                     ELSE old[n]]]
      [] input.k = "start" -> d

RevisionInputs == {"begin", "converged", "ended", "abandon", "start"}

(***************************************************************************)
(* One input.                                                             *)
(***************************************************************************)
Act(d, input) ==
    LET w == [d |-> d, out |-> << >>]
    \* An adoption takes the records, the unavailable marks and the storage awaiting retirement a
    \* deployment carries over.
    IN CASE input.k = "adopt" ->
               [w EXCEPT !.d.recs = [x \in DOMAIN @ \cup DOMAIN input.recs |->
                                       IF x \in DOMAIN input.recs THEN input.recs[x] ELSE @[x]],
                         !.d.unavailable = @ \cup input.unavailable,
                         !.d.retire = @ \cup input.retire, !.d.held = @ \cup input.held]
         [] input.k = "apply" -> ApplyUpdate(w, input)
         [] input.k = "advance" -> AdvanceUpdater(w, input.events)
         [] input.k = "commit" -> CommitUpdate(w)
         [] input.k = "steer" -> SteerUpdate(w, input)
         [] input.k = "rollback" -> RollbackUpdate(w)
         [] input.k = "threshold" ->
               IF w.d.active /\ U(w).phase = "trial" /\ w.d.trial THEN Settle(RollBack(w, 0)) ELSE w
         [] input.k = "begin_trial" ->
               IF w.d.active /\ U(w).phase = "trial" THEN [w EXCEPT !.d.trial = TRUE] ELSE w
         [] input.k = "done" ->
               IF Awaited(d, input) THEN HandleDone(w, input) ELSE [w EXCEPT !.d.refusals = @ + 1]
         \* A parked standby promoted outside an update; with `program` it then executes the
         \* replica's serving program, an effect whose end no update awaits.
         [] input.k = "promote" ->
               LET w1 == PromoteCmd(w, [launch |-> input.launch], FALSE, FALSE)
               IN IF input.program THEN ProgramAsk(w1, input.launch, FALSE, TRUE) ELSE w1
         [] input.k = "retain" -> Retain(w, input)
         [] input.k = "retire" -> RetireQueued(w, input)
         [] input.k \in RevisionInputs -> [w EXCEPT !.d = RevisionStep(d, input)]

Step(d, input) == Act(d, input).d
Sent(d, input) == Act(d, input).out

(***************************************************************************)
(* The state before any input: no update, no record but the serving       *)
(* epoch's, no revision, nothing asked.                                    *)
(***************************************************************************)
InitDaemon(recs) ==
    [active |-> FALSE, u |-> NoUpdate, ended |-> << >>, unavailable |-> {}, retire |-> {}, held |-> {},
     recs |-> recs, trial |-> FALSE, cur |-> 0, revs |-> [n \in {} |-> 0],
     asked |-> {}, ticket |-> 1, cont |-> NoCont, retention |-> NoRetention, retirement |-> NoRetirement,
     refusals |-> 0]
=============================================================================
