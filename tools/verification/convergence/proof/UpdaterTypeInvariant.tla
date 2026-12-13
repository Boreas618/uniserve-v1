------------------------- MODULE UpdaterTypeInvariant -------------------------
(***************************************************************************)
(* The type invariant of `Updater.tla`'s daemon state (`DaemonOK`): its    *)
(* records keep their fields, and every value a fold of the machine runs   *)
(* over is a sequence (the update's engines, targets, bystanders, hosts of *)
(* a recovery and program replicas; the continuation's pending effects and *)
(* the engines its claims end with; the retention's epochs, hosts and     *)
(* effects in flight); a claim sequence ends in one of its four ways.      *)
(*                                                                         *)
(* Every operator of the machine keeps it, and keeps what was sent a       *)
(* sequence (`WorldOK` of the world `[d, out]` one input acts on). So for  *)
(* every input of the kinds the environment gives (`InputOK`), `Act(d,     *)
(* input).out` is a sequence and `Act(d, input).d` is typed again         *)
(* (`ActOK`): what `Convergence.tla` delivers of an input is determined.   *)
(***************************************************************************)
EXTENDS FoldLemmas

UFields == {"n", "form", "digest", "se", "phase", "back", "failed", "incorrect", "untrusted", "commitAsked",
            "trialBegan", "switchBegan", "nodes", "acked", "tmods", "source", "te", "launches",
            "targets", "build", "parked", "tserving", "draining", "drained", "tdraining", "tleft",
            "texited", "prevExited", "relaunchDue", "sanHeld", "claimed", "recompute", "complete",
            "tlayouts", "retire", "bystanders", "program", "replicas", "rhosts", "started", "rfailed",
            "share", "relaunch", "tlost", "trelaunchDue", "tstaying"}
SeqUFields == {"nodes", "targets", "bystanders", "rhosts", "program"}
PFields == {"on", "replicas", "swapped", "switched", "standbys"}
CFields == {"k", "ticket", "next", "hosts", "steps", "cursor", "err", "finish", "stopped", "awaiting",
            "pending"}
FFields == {"k", "retire", "engines", "growHosts", "epoch", "claimed"}
RFields == {"on", "epochs", "hosts", "stopping", "unproven", "began", "keeping", "failed"}
DFields == {"active", "u", "ended", "unavailable", "retire", "held", "recs", "trial", "cur", "revs", "asked",
            "ticket", "cont", "retention", "retirement", "refusals"}
FinishKinds == {"prepare", "abandon", "commit", "rollback"}

ProgramOK(p) == DOMAIN p = PFields /\ IsSeq(p.replicas) /\ IsSeq(p.swapped) /\ IsSeq(p.standbys)
UpdateOK(u) == /\ DOMAIN u = UFields
               /\ IsSeq(u.nodes) /\ IsSeq(u.targets) /\ IsSeq(u.bystanders) /\ IsSeq(u.rhosts)
               /\ ProgramOK(u.program)
FinishOK(f) == DOMAIN f = FFields /\ IsSeq(f.engines)
ContOK(c) == /\ DOMAIN c = CFields /\ IsSeq(c.pending) /\ FinishOK(c.finish)
             /\ c.k = "claims" => c.finish.k \in FinishKinds
RetentionOK(r) == /\ DOMAIN r = RFields
                  /\ IsSeq(r.epochs) /\ IsSeq(r.hosts) /\ IsSeq(r.stopping) /\ IsSeq(r.keeping)
\* The storage held for engines not proven ended (`held`) and the retirement in flight
\* (`retirement`) are read by no fold, so only their presence among the fields is stated.
DaemonOK(x) == DOMAIN x = DFields /\ UpdateOK(x.u) /\ ContOK(x.cont) /\ RetentionOK(x.retention)
WorldOK(w) == DOMAIN w = {"d", "out"} /\ IsSeq(w.out) /\ DaemonOK(w.d)

(* The inputs the environment gives.                                        *)
EventKinds == {"hello", "report", "exit"}
DoneKinds == {"copy", "spawn", "claim", "keep", "command", "stop", "relaunch", "program",
              "publish", "restart", "revoke", "hold_sanitizer"}
InputKinds == {"adopt", "apply", "advance", "commit", "rollback", "threshold", "begin_trial", "done",
               "promote", "retain", "steer", "retire"} \cup RevisionInputs
ApplyOK(i) == IsSeq(i.nodes) /\ IsSeq(i.bystanders) /\ IsSeq(i.rhosts) /\ IsSeq(i.standbys) /\ IsSeq(i.replicas)
EventsOK(es) == IsSeq(es) /\ \A j \in 1..Len(es) : es[j].k \in EventKinds
InputOK(i) ==
    /\ i.k \in InputKinds
    /\ i.k = "apply" => ApplyOK(i)
    /\ i.k = "advance" => EventsOK(i.events)
    /\ i.k = "done" => i.effect.k \in DoneKinds
    /\ i.k = "retain" => IsSeq(i.engines) /\ IsSeq(i.epochs) /\ IsSeq(i.hosts)

-----------------------------------------------------------------------------
(* The records the machine starts from.                                     *)

LEMMA NoProgramOK == ProgramOK(NoProgram)
  BY IsSeqEmpty DEF ProgramOK, NoProgram, PFields

LEMMA NoUpdateOK == UpdateOK(NoUpdate)
  <1>1. DOMAIN NoUpdate = UFields
    BY DEF NoUpdate, UFields
  <1>2. /\ NoUpdate.nodes = << >> /\ NoUpdate.targets = << >> /\ NoUpdate.bystanders = << >>
        /\ NoUpdate.rhosts = << >> /\ NoUpdate.program = NoProgram
    BY DEF NoUpdate
  <1> QED
    BY <1>1, <1>2, IsSeqEmpty, NoProgramOK DEF UpdateOK

LEMMA NoFinishOK == FinishOK(NoFinish) /\ NoFinish.k = "none"
  BY IsSeqEmpty DEF FinishOK, NoFinish, FFields

LEMMA NoContOK == ContOK(NoCont) /\ NoCont.k = "none"
  BY IsSeqEmpty, NoFinishOK DEF ContOK, NoCont, CFields

LEMMA NoRetentionOK == RetentionOK(NoRetention)
  BY IsSeqEmpty DEF RetentionOK, NoRetention, RFields

LEMMA InitDaemonOK ==
  ASSUME NEW recs
  PROVE  DaemonOK(InitDaemon(recs))
  BY NoUpdateOK, NoContOK, NoRetentionOK DEF DaemonOK, InitDaemon, DFields

LEMMA ClaimsContOK ==
  ASSUME NEW steps, NEW cursor, NEW err, NEW f, FinishOK(f), f.k \in FinishKinds, NEW ticket,
         NEW stopped, NEW awaiting
  PROVE  ContOK(ClaimsCont(steps, cursor, err, f, ticket, stopped, awaiting))
  BY NoContOK DEF ContOK, ClaimsCont, CFields

LEMMA ProgramsContOK ==
  ASSUME NEW p, IsSeq(p)
  PROVE  ContOK(ProgramsCont(p))
  BY NoContOK DEF ContOK, ProgramsCont, CFields

LEMMA PendingContOK ==
  ASSUME NEW kk, kk # "claims", NEW p, IsSeq(p)
  PROVE  ContOK([NoCont EXCEPT !.k = kk, !.pending = p])
  BY NoContOK DEF ContOK, CFields

LEMMA StepContOK ==
  ASSUME NEW kk, kk # "claims", NEW nx, NEW t
  PROVE  /\ ContOK([NoCont EXCEPT !.k = kk, !.next = nx, !.ticket = t])
         /\ \A hs : ContOK([NoCont EXCEPT !.k = kk, !.hosts = hs, !.next = nx, !.ticket = t])
  BY NoContOK DEF ContOK, CFields

-----------------------------------------------------------------------------
(* A world's fields, and the changes that keep it typed.                    *)

LEMMA WorldFacts ==
  ASSUME NEW w, WorldOK(w)
  PROVE  /\ DOMAIN w = {"d", "out"} /\ IsSeq(w.out) /\ DaemonOK(w.d) /\ DOMAIN w.d = DFields
         /\ UpdateOK(U(w)) /\ DOMAIN U(w) = UFields
         /\ IsSeq(U(w).nodes) /\ IsSeq(U(w).targets) /\ IsSeq(U(w).bystanders) /\ IsSeq(U(w).rhosts)
         /\ ProgramOK(U(w).program) /\ DOMAIN U(w).program = PFields
         /\ IsSeq(U(w).program.replicas) /\ IsSeq(U(w).program.swapped)
         /\ IsSeq(U(w).program.standbys)
         /\ ContOK(w.d.cont) /\ DOMAIN w.d.cont = CFields /\ IsSeq(w.d.cont.pending)
         /\ FinishOK(w.d.cont.finish) /\ IsSeq(w.d.cont.finish.engines)
         /\ (w.d.cont.k = "claims" => w.d.cont.finish.k \in FinishKinds)
         /\ RetentionOK(w.d.retention) /\ DOMAIN w.d.retention = RFields
         /\ IsSeq(w.d.retention.epochs) /\ IsSeq(w.d.retention.hosts)
         /\ IsSeq(w.d.retention.stopping) /\ IsSeq(w.d.retention.keeping)
  BY DEF WorldOK, DaemonOK, UpdateOK, ProgramOK, ContOK, FinishOK, RetentionOK, U

LEMMA DFieldW ==
  ASSUME NEW w, WorldOK(w), NEW f \in DFields \ {"u", "cont", "retention"}, NEW v
  PROVE  WorldOK([w EXCEPT !.d[f] = v])
  <1> DEFINE x == [w.d EXCEPT ![f] = v]
  <1>1. [w EXCEPT !.d[f] = v] = [w EXCEPT !.d = x] /\ DOMAIN w = {"d", "out"}
    BY DEF WorldOK
  <1>2. DOMAIN x = DFields /\ x.u = w.d.u /\ x.cont = w.d.cont /\ x.retention = w.d.retention
    BY DEF WorldOK, DaemonOK, DFields
  <1>3. DaemonOK(x)
    BY <1>2 DEF WorldOK, DaemonOK
  <1> QED
    BY <1>1, <1>3 DEF WorldOK

LEMMA SetUW ==
  ASSUME NEW w, WorldOK(w), NEW f \in UFields \ SeqUFields, NEW v
  PROVE  WorldOK(SetU(w, f, v))
  <1> DEFINE y == [w.d.u EXCEPT ![f] = v]
             x == [w.d EXCEPT !.u = y]
  <1>1. SetU(w, f, v) = [w EXCEPT !.d = x] /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY DEF WorldOK, DaemonOK, SetU
  <1>2. DOMAIN y = UFields /\ y.nodes = w.d.u.nodes /\ y.targets = w.d.u.targets
        /\ y.bystanders = w.d.u.bystanders /\ y.rhosts = w.d.u.rhosts /\ y.program = w.d.u.program
    BY DEF WorldOK, DaemonOK, UpdateOK, SeqUFields, UFields
  <1>3. UpdateOK(y)
    BY <1>2 DEF WorldOK, DaemonOK, UpdateOK
  <1>4. DOMAIN x = DFields /\ x.u = y /\ x.cont = w.d.cont /\ x.retention = w.d.retention
    BY <1>1 DEF DFields
  <1> QED
    BY <1>1, <1>3, <1>4 DEF WorldOK, DaemonOK

LEMMA SetUSeqW ==
  ASSUME NEW w, WorldOK(w), NEW f \in {"nodes", "targets", "bystanders", "rhosts"}, NEW v, IsSeq(v)
  PROVE  WorldOK(SetU(w, f, v))
  BY DEF WorldOK, DaemonOK, UpdateOK, SetU, DFields, UFields

LEMMA SetUProgramW ==
  ASSUME NEW w, WorldOK(w), NEW v, ProgramOK(v)
  PROVE  WorldOK(SetU(w, "program", v))
  BY DEF WorldOK, DaemonOK, UpdateOK, SetU, DFields, UFields

LEMMA SetUWholeW ==
  ASSUME NEW w, WorldOK(w), NEW x, UpdateOK(x)
  PROVE  WorldOK([w EXCEPT !.d.u = x])
  BY DEF WorldOK, DaemonOK, DFields

LEMMA SetContW ==
  ASSUME NEW w, WorldOK(w), NEW c, ContOK(c)
  PROVE  WorldOK(SetCont(w, c))
  BY DEF WorldOK, DaemonOK, SetCont, DFields

LEMMA ContFieldW ==
  ASSUME NEW w, WorldOK(w), NEW f \in CFields \ {"k", "pending", "finish"}, NEW v
  PROVE  WorldOK([w EXCEPT !.d.cont[f] = v])
  <1> DEFINE c == [w.d.cont EXCEPT ![f] = v]
             x == [w.d EXCEPT !.cont = c]
  <1>1. [w EXCEPT !.d.cont[f] = v] = [w EXCEPT !.d = x] /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY DEF WorldOK, DaemonOK
  <1>2. DOMAIN c = CFields /\ c.k = w.d.cont.k /\ c.pending = w.d.cont.pending /\ c.finish = w.d.cont.finish
    BY DEF WorldOK, DaemonOK, ContOK, CFields
  <1>3. ContOK(c)
    BY <1>2 DEF WorldOK, DaemonOK, ContOK
  <1>4. DOMAIN x = DFields /\ x.u = w.d.u /\ x.cont = c /\ x.retention = w.d.retention
    BY <1>1 DEF DFields
  <1> QED
    BY <1>1, <1>3, <1>4 DEF WorldOK, DaemonOK

LEMMA ContPendingW ==
  ASSUME NEW w, WorldOK(w), NEW v, IsSeq(v)
  PROVE  WorldOK([w EXCEPT !.d.cont.pending = v])
  BY DEF WorldOK, DaemonOK, ContOK, DFields, CFields

LEMMA SetRetentionW ==
  ASSUME NEW w, WorldOK(w), NEW r, RetentionOK(r)
  PROVE  WorldOK([w EXCEPT !.d.retention = r])
  BY DEF WorldOK, DaemonOK, DFields

-----------------------------------------------------------------------------
(* What the machine sends.                                                  *)

LEMMA SendW ==
  ASSUME NEW w, WorldOK(w), NEW m
  PROVE  WorldOK(Send(w, m))
  BY IsSeqAppend DEF WorldOK, Send

LEMMA AskW ==
  ASSUME NEW w, WorldOK(w), NEW m
  PROVE  WorldOK(Ask(w, m))
  <1>1. WorldOK([w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}])
    BY DEF WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>1, SendW DEF Ask

LEMMA CmdW ==
  ASSUME NEW w, WorldOK(w), NEW node, NEW kind
  PROVE  WorldOK(Cmd(w, node, kind))
  BY SendW DEF Cmd

LEMMA RollbackCmdW ==
  ASSUME NEW w, WorldOK(w), NEW node, NEW untrusted
  PROVE  WorldOK(RollbackCmd(w, node, untrusted))
  BY SendW DEF RollbackCmd

LEMMA PrepareCmdW ==
  ASSUME NEW w, WorldOK(w), NEW node
  PROVE  WorldOK(PrepareCmd(w, node))
  BY SendW DEF PrepareCmd

LEMMA SwitchCmdW ==
  ASSUME NEW w, WorldOK(w), NEW node, NEW g
  PROVE  WorldOK(SwitchCmd(w, node, g))
  BY SendW DEF SwitchCmd

LEMMA PromoteCmdW ==
  ASSUME NEW w, WorldOK(w), NEW node, NEW recompute, NEW grow
  PROVE  WorldOK(PromoteCmd(w, node, recompute, grow))
  BY SendW DEF PromoteCmd

LEMMA DrainCmdW ==
  ASSUME NEW w, WorldOK(w), NEW node, NEW epoch, NEW shrink, NEW lend
  PROVE  WorldOK(DrainCmd(w, node, epoch, shrink, lend))
  BY SendW DEF DrainCmd

LEMMA StopW ==
  ASSUME NEW w, WorldOK(w), NEW l
  PROVE  WorldOK(Stop(w, l))
  BY AskW DEF Stop

LEMMA RouteW ==
  ASSUME NEW w, WorldOK(w), NEW e, NEW share
  PROVE  WorldOK(Route(w, e, share))
  BY SendW DEF Route

LEMMA ClaimAskW ==
  ASSUME NEW w, WorldOK(w), NEW s
  PROVE  WorldOK(ClaimAsk(w, s))
  BY AskW DEF ClaimAsk

LEMMA ProgramAskW ==
  ASSUME NEW w, WorldOK(w), NEW launch, NEW build, NEW restore
  PROVE  WorldOK(ProgramAsk(w, launch, build, restore))
  BY AskW DEF ProgramAsk

LEMMA SpawnAskW ==
  ASSUME NEW w, WorldOK(w), NEW launch
  PROVE  WorldOK(SpawnAsk(w, launch))
  BY AskW DEF SpawnAsk

LEMMA HoldSanitizerAskW ==
  ASSUME NEW w, WorldOK(w), NEW launch, NEW held
  PROVE  WorldOK(HoldSanitizerAsk(w, launch, held))
  BY AskW DEF HoldSanitizerAsk
-----------------------------------------------------------------------------
(* Epoch records, phases, the end of an update.                             *)

LEMMA RecordW ==
  ASSUME NEW w, WorldOK(w), NEW e, NEW r
  PROVE  WorldOK(Record(w, e, r))
  BY DEF WorldOK, DaemonOK, Record, DFields

LEMMA SetRecW ==
  ASSUME NEW w, WorldOK(w), NEW e, NEW f, NEW v
  PROVE  WorldOK(SetRec(w, e, f, v))
  BY RecordW DEF SetRec

LEMMA RecordOpsW ==
  ASSUME NEW w, WorldOK(w), NEW e
  PROVE  WorldOK(Switched(w, e)) /\ WorldOK(CommittedRec(w, e)) /\ WorldOK(RolledBackRec(w, e))
         /\ WorldOK(ReleasedRec(w, e))
  BY RecordW, SetRecW DEF Switched, CommittedRec, RolledBackRec, ReleasedRec

LEMMA OnRecordsW ==
  ASSUME NEW w, WorldOK(w), NEW es, IsSeq(es), NEW op \in {"switched", "committed", "rolled_back", "released"}
  PROVE  WorldOK(OnRecords(w, es, op))
  <1> DEFINE Op(x, e) == CASE op = "switched" -> Switched(x, e)
                           [] op = "committed" -> CommittedRec(x, e)
                           [] op = "rolled_back" -> RolledBackRec(x, e)
                           [] op = "released" -> ReleasedRec(x, e)
  <1>1. \A acc : \A i \in 1..Len(es) : WorldOK(acc) => WorldOK(Op(acc, es[i]))
    BY RecordOpsW
  <1>2. WorldOK(Fold(es, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF OnRecords

LEMMA SettleW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(Settle(w))
  BY NoUpdateOK DEF Settle, WorldOK, DaemonOK, DFields

LEMMA EnterW ==
  ASSUME NEW w, WorldOK(w), NEW phase
  PROVE  WorldOK(Enter(w, phase))
  BY DEF Enter, WorldOK, DaemonOK, UpdateOK, DFields, UFields

-----------------------------------------------------------------------------
(* Hosts, epochs and claim steps.                                           *)

LEMMA NodeHostsFinite ==
  ASSUME NEW es, IsSeq(es)
  PROVE  IsFiniteSet(NodeHosts(es))
  <1>1. IsFiniteSet({es[i]["host"] : i \in DOMAIN es})
    BY SeqFieldFinite
  <1> QED
    BY <1>1 DEF NodeHosts

LEMMA HostsFinite ==
  ASSUME NEW u, IsSeq(u.nodes), IsSeq(u.targets)
  PROVE  IsFiniteSet(Hosts(u))
  BY NodeHostsFinite, FS_Union DEF Hosts

LEMMA PreviousEpochsFinite ==
  ASSUME NEW u, IsSeq(u.nodes)
  PROVE  IsFiniteSet(PreviousEpochs(u))
  <1>1. IsFiniteSet({u.nodes[i]["epoch"] : i \in DOMAIN u.nodes})
    BY SeqFieldFinite
  <1> QED
    BY <1>1 DEF PreviousEpochs

LEMMA PreviousRecordsSeq ==
  ASSUME NEW w, WorldOK(w)
  PROVE  IsSeq(PreviousRecords(w))
  <1>1. IsFiniteSet(PreviousEpochs(U(w)))
    BY WorldFacts, PreviousEpochsFinite
  <1>2. IsFiniteSet(PreviousEpochs(U(w)) \cap DOMAIN w.d.recs)
    BY <1>1, FS_Intersection
  <1> QED
    BY <1>2, SortedSeq, IsSeqOne DEF PreviousRecords

LEMMA HeadsSeq ==
  ASSUME NEW engines, IsSeq(engines), NEW hosts, NEW acc, IsSeq(acc)
  PROVE  IsSeq(Heads(engines, hosts, acc))
  <1> DEFINE Op(a, e) == IF e.host \in hosts /\ e.head \notin ToSet(a) THEN Append(a, e.head) ELSE a
  <1>1. \A a : \A i \in 1..Len(engines) : IsSeq(a) => IsSeq(Op(a, engines[i]))
    BY IsSeqAppend
  <1>2. IsSeq(Fold(engines, acc, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, IsSeq(acc), IsSeq(engines), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF Heads

LEMMA GrowHeadsW ==
  ASSUME NEW w, WorldOK(w), NEW heads, IsSeq(heads), NEW engines
  PROVE  WorldOK(GrowHeads(w, heads, engines))
  <1> DEFINE Op(x, h) == LET k == FirstIndex(engines, LAMBDA e : e.launch = h)
                         IN IF k = 0 THEN x ELSE Cmd(x, engines[k], "grow")
  <1>1. \A acc : \A i \in 1..Len(heads) : WorldOK(acc) => WorldOK(Op(acc, heads[i]))
    BY CmdW
  <1>2. WorldOK(Fold(heads, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(heads), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF GrowHeads

LEMMA GrowOnW ==
  ASSUME NEW w, WorldOK(w), NEW hosts, NEW engines, IsSeq(engines)
  PROVE  WorldOK(GrowOn(w, hosts, engines))
  <1>1. IsSeq(Heads(engines, hosts, << >>))
    BY HeadsSeq, IsSeqEmpty
  <1> QED
    BY <1>1, GrowHeadsW DEF GrowOn

LEMMA ClaimStepsSeq ==
  ASSUME NEW hosts, IsSeq(hosts), NEW epoch, NEW keeping, NEW retire, NEW releasing, NEW batch
  PROVE  IsSeq(ClaimSteps(hosts, epoch, keeping, retire, releasing, batch))
  <1>1. Len(hosts) \in Nat
    BY IsSeqLen
  <1> QED
    BY <1>1, IsSeqFn DEF ClaimSteps

LEMMA RetireStepsSeq ==
  ASSUME NEW w, WorldOK(w), NEW retire
  PROVE  IsSeq(RetireSteps(w, retire))
  <1> DEFINE u == U(w)
             hosts == Sorted(Hosts(u))
             previous == Sorted(PreviousEpochs(u))
             Op(acc, i) == acc \o ClaimSteps(hosts, previous[i], NodesOf(u, previous[i]) \o BystandersOf(u, previous[i]),
                                             retire, << >>, i - 1)
  <1>1. IsSeq(hosts) /\ IsSeq(previous)
    BY WorldFacts, HostsFinite, PreviousEpochsFinite, SortedSeq
  <1>2. Len(previous) \in Nat
    BY <1>1, IsSeqLen
  <1>3. \A acc : \A i \in 1..Len(previous) : IsSeq(acc) => IsSeq(Op(acc, i))
    BY <1>1, ClaimStepsSeq, IsSeqConcat
  <1>4. IsSeq(FoldRange(Len(previous), << >>, Op))
    <2>1. IsSeq(<< >>)
      BY IsSeqEmpty
    <2> HIDE DEF Op, hosts, previous, u
    <2> QED
      BY ONLY <1>2, <1>3, <2>1, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>4 DEF RetireSteps

-----------------------------------------------------------------------------
(* Stops and claims, and the ways an update is abandoned.                   *)

LEMMA StopAllW ==
  ASSUME NEW w, WorldOK(w), NEW es, IsSeq(es)
  PROVE  WorldOK(StopAll(w, es))
  <1> DEFINE Op(x, e) == Stop(x, e.launch)
  <1>1. \A acc : \A i \in 1..Len(es) : WorldOK(acc) => WorldOK(Op(acc, es[i]))
    BY StopW
  <1>2. WorldOK(Fold(es, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF StopAll

LEMMA ReleaseHeldSanitizersW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ReleaseHeldSanitizers(w))
  <1> DEFINE u == U(w)
             w0 == SetU(w, "sanHeld", {})
             Op(x, i) == IF i \in u.sanHeld /\ i \notin u.prevExited
                         THEN HoldSanitizerAsk(x, u.nodes[i].launch, FALSE)
                         ELSE x
  <1>1. WorldOK(w0)
    BY SetUW DEF UFields, SeqUFields
  <1>2. Len(u.nodes) \in Nat
    BY WorldFacts, IsSeqLen
  <1>3. \A acc : \A i \in 1..Len(u.nodes) : WorldOK(acc) => WorldOK(Op(acc, i))
    BY HoldSanitizerAskW
  <1>4. WorldOK(FoldRange(Len(u.nodes), w0, Op))
    <2> HIDE DEF Op, w0, u
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>4 DEF ReleaseHeldSanitizers

(* The storage of an engine not proven ended stays held: a field no fold  *)
(* reads.                                                                   *)
LEMMA HoldW ==
  ASSUME NEW w, WorldOK(w), NEW pairs, NEW epochs
  PROVE  WorldOK(Hold(w, pairs, epochs))
  <1>1. "held" \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
    BY DEF DFields
  <1>2. WorldOK([w EXCEPT !.d["held"] = w.d.held \cup {p \in pairs : p[1] \in epochs}])
    BY <1>1, DFieldW
  <1> QED
    BY <1>2 DEF Hold

LEMMA AbandonEndW ==
  ASSUME NEW w, WorldOK(w), NEW f, NEW stopped, NEW err, NEW reply
  PROVE  WorldOK(AbandonEnd(w, f, stopped, err, reply))
  <1>1. IsSeq(U(w).nodes)
    BY WorldFacts
  <1>2. WorldOK(SetU(w, "retire", U(w).retire \cup {f.epoch}))
    BY SetUW DEF UFields, SeqUFields
  <1>3. WorldOK(Hold(w, UnprovenPairs(U(w), stopped), {f.epoch}))
    BY HoldW
  <1> QED
    BY <1>1, <1>2, <1>3, GrowOnW, ReleaseHeldSanitizersW, SettleW DEF AbandonEnd

\* The claims begin from the world that holds the storage of the engines not proven ended
\* (`Hold`), whatever it holds.
LEMMA BeginAbandonW ==
  ASSUME NEW w, WorldOK(w), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped
  PROVE  WorldOK(BeginWith(w, steps, f, stopped, AbandonEnd))
  <1>1. \A pairs, epochs : WorldOK(Hold(w, pairs, epochs))
    BY HoldW
  <1>2. \A x : WorldOK(x) => \A k, s : WorldOK(ClaimAsk(SetCont(x, ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})), s))
    BY ClaimAskW, SetContW, ClaimsContOK
  <1>3. \A x : WorldOK(x) => WorldOK(AbandonEnd(x, f, stopped, FALSE, FALSE))
    BY AbandonEndW
  <1> QED
    BY <1>1, <1>2, <1>3 DEF BeginWith

LEMMA StartAbandonW ==
  ASSUME NEW w, WorldOK(w), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped
  PROVE  WorldOK(StartWith(w, steps, f, stopped, AbandonEnd))
  BY SetContW, ClaimsContOK, BeginAbandonW DEF StartWith

LEMMA AbandonClaimsW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(AbandonClaims(w))
  <1> DEFINE u == U(w)
             f == [NoFinish EXCEPT !.k = "abandon", !.epoch = u.te, !.growHosts = NodeHosts(u.targets),
                                   !.claimed = u.claimed]
  <1>1. FinishOK(f) /\ f.k \in FinishKinds
    BY NoFinishOK DEF FinishOK, FFields, FinishKinds
  <1> QED
    BY <1>1, StartAbandonW DEF AbandonClaims

LEMMA AbandonW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(Abandon(w))
  <1> DEFINE u == U(w)
             w0 == SetU(w, "failed", TRUE)
             Op(x, n) == RollbackCmd(x, n, FALSE)
  <1>1. WorldOK(w0)
    BY SetUW DEF UFields, SeqUFields
  <1>2. IsSeq(u.nodes) /\ IsSeq(u.targets)
    BY WorldFacts
  <1>3. WorldOK(Fold(u.nodes, w0, Op))
    <2>1. \A acc : \A i \in 1..Len(u.nodes) : WorldOK(acc) => WorldOK(Op(acc, u.nodes[i]))
      BY RollbackCmdW
    <2> HIDE DEF Op, w0, u
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldInv, IsaM("blast")
  <1>4. WorldOK(StopAll(SetRec(w0, u.te, "status", "released"), u.targets))
    BY <1>1, <1>2, SetRecW, StopAllW
  <1> QED
    BY <1>1, <1>3, <1>4, EnterW, SettleW, AbandonClaimsW DEF Abandon

LEMMA PrepareClaimedW ==
  ASSUME NEW w, WorldOK(w), NEW f, FinishOK(f)
  PROVE  WorldOK(PrepareClaimed(w, f))
  <1>1. WorldOK(SetU(SetU(w, "claimed", TRUE), "retire", {}))
    BY SetUW DEF UFields, SeqUFields
  <1>2. IsSeq(f.engines)
    BY DEF FinishOK
  <1> QED
    BY <1>1, <1>2, GrowOnW DEF PrepareClaimed

LEMMA ClaimsEndW ==
  ASSUME NEW w, WorldOK(w), NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped, NEW err, NEW reply
  PROVE  WorldOK(ClaimsEnd(w, f, stopped, err, reply))
  <1>1. IsSeq(f.engines) /\ IsSeq(U(w).nodes)
    BY WorldFacts DEF FinishOK
  <1>2. CASE f.k = "prepare"
    BY <1>2, AbandonClaimsW, AbandonW, PrepareClaimedW DEF ClaimsEnd
  <1>3. CASE f.k = "abandon"
    BY <1>3, AbandonEndW DEF ClaimsEnd
  <1>4. CASE f.k = "commit"
    BY <1>1, <1>4, GrowOnW, SettleW DEF ClaimsEnd
  <1>5. CASE f.k = "rollback"
    BY <1>1, <1>5, GrowOnW, ReleaseHeldSanitizersW, EnterW, SettleW DEF ClaimsEnd
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF FinishKinds

LEMMA BeginClaimsW ==
  ASSUME NEW w, WorldOK(w), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped
  PROVE  WorldOK(BeginClaims(w, steps, f, stopped))
  <1>1. \A pairs, epochs : WorldOK(Hold(w, pairs, epochs))
    BY HoldW
  <1>2. \A x : WorldOK(x) => \A k, s : WorldOK(ClaimAsk(SetCont(x, ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})), s))
    BY ClaimAskW, SetContW, ClaimsContOK
  <1>3. \A x : WorldOK(x) => WorldOK(ClaimsEnd(x, f, stopped, FALSE, FALSE))
    BY ClaimsEndW
  <1> QED
    BY <1>1, <1>2, <1>3 DEF BeginClaims, BeginWith

LEMMA StartClaimsW ==
  ASSUME NEW w, WorldOK(w), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped
  PROVE  WorldOK(StartClaims(w, steps, f, stopped))
  <1>1. WorldOK(BeginWith(w, steps, f, stopped, ClaimsEnd))
    BY BeginClaimsW DEF BeginClaims
  <1> QED
    BY <1>1, SetContW, ClaimsContOK DEF StartClaims, StartWith

LEMMA ResolveStopsW ==
  ASSUME NEW w, WorldOK(w), NEW dropped
  PROVE  WorldOK(ResolveStops(w, dropped))
  <1> DEFINE c == w.d.cont
             w1 == IF c.finish.k = "rollback" /\ dropped \in c.awaiting
                   THEN Ask(w, [k |-> "revoke", ticket |-> Ticket(w), launch |-> dropped, epoch |-> U(w).te])
                   ELSE w
  <1>0. WorldOK(w1) /\ w1.d.cont = c
    <2>1. \A m : Ask(w, m).d.cont = c
      BY DEF Ask, Send, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>1, AskW
  <1>1. WorldOK(SetCont(w1, NoCont))
    BY <1>0, SetContW, NoContOK
  <1>2. c.k = "claims" => FinishOK(c.finish) /\ c.finish.k \in FinishKinds
    BY WorldFacts
  <1>3. \A v : WorldOK([w1 EXCEPT !.d.cont.awaiting = v])
    BY <1>0, ContFieldW DEF CFields
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>2, <1>3, BeginClaimsW DEF ResolveStops, w1, c

-----------------------------------------------------------------------------
(* The switch, the commit and the rollback's progression.                   *)

LEMMA PreviousServesW ==
  ASSUME NEW w, WorldOK(w), NEW i
  PROVE  WorldOK(PreviousServes(w, i))
  BY RouteW, SetUW DEF PreviousServes, UFields, SeqUFields

LEMMA PromotePreviousW ==
  ASSUME NEW w, WorldOK(w), NEW i
  PROVE  WorldOK(PromotePrevious(w, i))
  BY PromoteCmdW DEF PromotePrevious

LEMMA SwitchEachW ==
  ASSUME NEW w, WorldOK(w), NEW ns, IsSeq(ns)
  PROVE  WorldOK(SwitchEach(w, ns))
  <1> DEFINE Op(x, n) == SwitchCmd(x, n, n.gen)
  <1>1. \A acc : \A i \in 1..Len(ns) : WorldOK(acc) => WorldOK(Op(acc, ns[i]))
    BY SwitchCmdW
  <1>2. WorldOK(Fold(ns, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF SwitchEach

LEMMA PromoteTargetsW ==
  ASSUME NEW w, WorldOK(w), NEW ts, IsSeq(ts)
  PROVE  WorldOK(PromoteTargets(w, ts))
  <1> DEFINE Op(x, t) == PromoteCmd(x, t, U(x).recompute, GrowsAcross(U(x), t))
  <1>1. \A acc : \A i \in 1..Len(ts) : WorldOK(acc) => WorldOK(Op(acc, ts[i]))
    BY PromoteCmdW
  <1>2. WorldOK(Fold(ts, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(ts), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PromoteTargets

LEMMA CommitEachW ==
  ASSUME NEW w, WorldOK(w), NEW ns, IsSeq(ns)
  PROVE  WorldOK(CommitEach(w, ns))
  <1> DEFINE Op(x, n) == Cmd(x, n, "commit")
  <1>1. \A acc : \A i \in 1..Len(ns) : WorldOK(acc) => WorldOK(Op(acc, ns[i]))
    BY CmdW
  <1>2. WorldOK(Fold(ns, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF CommitEach

LEMMA PrepareEachW ==
  ASSUME NEW w, WorldOK(w), NEW ns, IsSeq(ns)
  PROVE  WorldOK(PrepareEach(w, ns))
  <1> DEFINE Op(x, n) == PrepareCmd(x, n)
  <1>1. \A acc : \A i \in 1..Len(ns) : WorldOK(acc) => WorldOK(Op(acc, ns[i]))
    BY PrepareCmdW
  <1>2. WorldOK(Fold(ns, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PrepareEach

LEMMA PublishHostsW ==
  ASSUME NEW w, WorldOK(w), NEW hosts, IsSeq(hosts), NEW epoch
  PROVE  WorldOK(PublishHosts(w, hosts, epoch))
  <1> DEFINE Op(x, h) == Ask(x, [k |-> "publish", ticket |-> Ticket(x), host |-> h, epoch |-> epoch])
  <1>1. \A acc : \A i \in 1..Len(hosts) : WorldOK(acc) => WorldOK(Op(acc, hosts[i]))
    BY AskW
  <1>2. WorldOK(Fold(hosts, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, WorldOK(w), IsSeq(hosts), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PublishHosts

LEMMA SwitchW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(Switch(w))
  <1>1. WorldOK(SetU(Enter(w, "switching"), "switchBegan", TRUE))
    BY EnterW, SetUW DEF UFields, SeqUFields
  <1>2. IsSeq(U(w).nodes) /\ IsSeq(U(w).targets)
    BY WorldFacts
  <1> QED
    BY <1>1, <1>2, SwitchEachW, PromoteTargetsW DEF Switch

LEMMA CommittedW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(Committed(w))
  <1> DEFINE u == U(w)
             hosts == Sorted(Hosts(u))
  <1>1. IsSeq(u.nodes) /\ IsSeq(u.targets)
    BY WorldFacts
  <1>2. IsSeq(hosts)
    BY <1>1, HostsFinite, SortedSeq
  <1>3. IsSeq(PreviousRecords(w))
    BY PreviousRecordsSeq
  <1>4. WorldOK(Settle(CommitEach(Enter(OnRecords(w, PreviousRecords(w), "committed"), "committed"), u.nodes)))
    BY <1>1, <1>3, OnRecordsW, EnterW, CommitEachW, SettleW
  <1> DEFINE retired == {e \in PreviousEpochs(u) : BystandersOf(u, e) = << >>}
             w0 == OnRecords(SetRec(w, u.te, "status", "serving"), Sorted(retired \ {u.te}), "released")
             w1 == Enter(w0, "committed")
             w2 == StopAll(PublishHosts(w1, hosts, u.te), u.nodes)
             f == [NoFinish EXCEPT !.k = "commit", !.growHosts = NodeHosts(u.nodes), !.engines = u.targets]
  <1>5. WorldOK(w2)
    <2>1. IsFiniteSet(retired \ {u.te})
      BY <1>1, PreviousEpochsFinite, FS_Subset
    <2>2. IsSeq(Sorted(retired \ {u.te}))
      BY <2>1, SortedSeq
    <2>3. WorldOK(w0)
      BY <2>2, SetRecW, OnRecordsW
    <2> QED
      BY <1>1, <1>2, <2>3, EnterW, PublishHostsW, StopAllW
  <1>6. FinishOK(f) /\ f.k \in FinishKinds
    BY <1>1, NoFinishOK DEF FinishOK, FFields, FinishKinds
  <1>7. \A steps, stopped : WorldOK(StartClaims(w2, steps, f, stopped))
    BY <1>5, <1>6, StartClaimsW
  <1> HIDE DEF w2, f
  <1> QED
    BY <1>4, <1>7 DEF Committed, w2, f, w1, w0, retired, hosts, u

LEMMA DrainNodesW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(DrainNodes(w))
  <1> DEFINE Op(x, i) == IF i \in U(x).drained THEN x
                         ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch,
                                       DrainsAcross(U(x), U(x).nodes[i]), ~U(x).recompute)
  <1>1. Len(U(w).nodes) \in Nat
    BY WorldFacts, IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(U(w).nodes) : WorldOK(acc) => WorldOK(Op(acc, i))
    BY DrainCmdW
  <1>3. WorldOK(FoldRange(Len(U(w).nodes), w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldOK(w), FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF DrainNodes

LEMMA DrainTargetsW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(DrainTargets(w))
  <1> DEFINE Op(x, j) == IF j \in U(x).tleft \/ U(x).targets[j].launch \in U(x).tstaying THEN x
                         ELSE DrainCmd(x, U(x).targets[j], U(x).te,
                                       GrowsAcross(U(x), U(x).targets[j]), ~U(x).recompute /\ ~U(x).untrusted)
  <1>1. Len(U(w).targets) \in Nat
    BY WorldFacts, IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(U(w).targets) : WorldOK(acc) => WorldOK(Op(acc, i))
    BY DrainCmdW
  <1>3. WorldOK(FoldRange(Len(U(w).targets), w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldOK(w), FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF DrainTargets

LEMMA ProgressTrialW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ProgressTrial(w))
  <1> DEFINE u == U(w)
             w1 == IF ~u.draining /\ ~Part(u) THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             u1 == U(w1)
             drained == u1.draining /\ u1.drained = DOMAIN u1.nodes
  <1>1. WorldOK(w1)
    BY SetUW, DrainNodesW DEF UFields, SeqUFields
  <1>2. WorldOK(Committed(SetU(w1, "commitAsked", FALSE)))
    BY <1>1, SetUW, CommittedW DEF UFields, SeqUFields
  <1> HIDE DEF w1, u1, drained
  <1> QED
    BY <1>1, <1>2 DEF ProgressTrial, w1, u1, drained

LEMMA CommitTrialW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(CommitTrial(w))
  <1> DEFINE u == U(w)
  <1>1. WorldOK(SetU(w, "commitAsked", TRUE)) /\ WorldOK(SetU(w, "share", Whole))
    BY SetUW DEF UFields, SeqUFields
  <1>2. WorldOK(Route(SetU(w, "share", Whole), u.te, Whole))
    BY <1>1, RouteW
  <1>3. WorldOK(SetU(Route(SetU(w, "share", Whole), u.te, Whole), "commitAsked", TRUE))
    BY <1>2, SetUW DEF UFields, SeqUFields
  <1> QED
    BY <1>1, <1>3, CommittedW, ProgressTrialW DEF CommitTrial

LEMMA ProgressRollbackW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ProgressRollback(w))
  <1> DEFINE u == U(w)
  <1>1. IsSeq(PreviousRecords(w)) /\ IsSeq(u.targets)
    BY PreviousRecordsSeq, WorldFacts
  <1>2. WorldOK(Settle(Enter(IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w,
                             "rolled_back")))
    BY <1>1, OnRecordsW, EnterW, SettleW
  <1> DEFINE w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
  <1>3. WorldOK(w1)
    BY SetUW, DrainTargetsW DEF UFields, SeqUFields
  <1>4. WorldOK(Settle(Enter(w1, "rolled_back")))
    BY <1>3, EnterW, SettleW
  <1> DEFINE leaving == Filter(u.targets, LAMBDA t : t.launch \notin u.tstaying)
             toStop == Filter(leaving, LAMBDA t : t.launch \notin u.texited)
             w2 == StopAll(SetU(w1, "retire", {}), toStop)
             f == [NoFinish EXCEPT !.k = "rollback", !.growHosts = NodeHosts(leaving)]
  <1>4a. IsSeq(leaving)
    <2> HIDE DEF u
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>4b. IsSeq(toStop)
    <2> HIDE DEF leaving, u
    <2> QED
      BY ONLY <1>4a, FilterSeq, IsaM("blast")
  <1>5. WorldOK(w2)
    BY <1>3, <1>4b, SetUW, StopAllW DEF UFields, SeqUFields
  <1>6. FinishOK(f) /\ f.k \in FinishKinds
    BY NoFinishOK DEF FinishOK, FFields, FinishKinds
  <1>7. \A steps, stopped : WorldOK(StartClaims(w2, steps, f, stopped))
    BY <1>5, <1>6, StartClaimsW
  <1> HIDE DEF w1, w2, f, leaving, toStop
  <1> QED
    BY <1>2, <1>3, <1>4, <1>7 DEF ProgressRollback, w1, w2, f, leaving, toStop

-----------------------------------------------------------------------------
(* The program form.                                                        *)

LEMMA ProgramReplicasSeq ==
  ASSUME NEW nodes, IsSeq(nodes)
  PROVE  IsSeq(ProgramReplicas(nodes))
  <1> DEFINE Op(acc, n) == IF n.launch = n.head THEN Append(acc, [host |-> n.host, launch |-> n.launch]) ELSE acc
  <1>1. \A a : \A i \in 1..Len(nodes) : IsSeq(a) => IsSeq(Op(a, nodes[i]))
    BY IsSeqAppend
  <1>2. IsSeq(<< >>)
    BY IsSeqEmpty
  <1>3. IsSeq(Fold(nodes, << >>, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(nodes), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF ProgramReplicas

LEMMA MarkSwappedW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW add
  PROVE  WorldOK(MarkSwapped(w, i, add))
  <1> DEFINE p == U(w).program
  <1>1. IsSeq(p.swapped) /\ ProgramOK(p)
    BY WorldFacts
  <1>2. IsSeq(Filter(p.swapped, LAMBDA x : x # i))
    <2> HIDE DEF p
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. IsSeq(Filter(p.swapped, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>))
    BY <1>2, IsSeqConcat, IsSeqOne, IsSeqEmpty
  <1>4. ProgramOK([p EXCEPT !.swapped = Filter(@, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>)])
    BY <1>1, <1>3 DEF ProgramOK, PFields
  <1> QED
    BY <1>4, SetUProgramW DEF MarkSwapped

LEMMA StartProgramW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(StartProgram(w))
  <1>1. \A x : ContOK(ProgramsCont(<< x >>))
    BY ProgramsContOK, IsSeqOne
  <1> QED
    BY <1>1, SetContW, ProgramAskW DEF StartProgram

LEMMA SwitchProgramRecordsW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(SwitchProgramRecords(w))
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "switched")
  <1>1. WorldOK(w1)
    BY PreviousRecordsSeq, OnRecordsW
  <1>2. WorldOK(SetU(w1, "switchBegan", TRUE))
    BY <1>1, SetUW DEF UFields, SeqUFields
  <1>3. ProgramOK([U(w1).program EXCEPT !.switched = TRUE])
    BY <1>1, WorldFacts DEF ProgramOK, PFields
  <1> HIDE DEF w1
  <1> QED
    BY <1>2, <1>3, SetUProgramW DEF SwitchProgramRecords, w1

LEMMA CommitProgramW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(CommitProgram(w))
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "committed")
             Op(x, s) == ProgramAsk(x, s.launch, FALSE, FALSE)
  <1>1. WorldOK(w1)
    BY PreviousRecordsSeq, OnRecordsW
  <1>2. IsSeq(U(w1).program.standbys)
    BY <1>1, WorldFacts
  <1>3. WorldOK(Fold(U(w1).program.standbys, w1, Op))
    <2>1. \A acc : \A i \in 1..Len(U(w1).program.standbys) :
            WorldOK(acc) => WorldOK(Op(acc, U(w1).program.standbys[i]))
      BY ProgramAskW
    <2> HIDE DEF Op, w1
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldInv, IsaM("blast")
  <1> HIDE DEF w1
  <1> QED
    BY <1>3, EnterW, SettleW DEF CommitProgram, w1

LEMMA ProgramRolledBackW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ProgramRolledBack(w))
  BY PreviousRecordsSeq, OnRecordsW, EnterW, SettleW DEF ProgramRolledBack

LEMMA ProgramRollBackW ==
  ASSUME NEW w, WorldOK(w), NEW rest, IsSeq(rest)
  PROVE  WorldOK(ProgramRollBack(w, rest))
  <1> DEFINE u == U(w)
             w1 == Enter(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "back", TRUE), "switching")
             Op(s, i) == [w |-> ProgramAsk(s.w, u.program.replicas[i].launch, FALSE, TRUE),
                          p |-> Append(s.p, Pending(Ticket(s.w), i, TRUE, 0))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(u.program.swapped, [w |-> w1, p |-> rest], Op)
  <1>1. WorldOK(w1)
    BY SetContW, NoContOK, SetUW, EnterW DEF UFields, SeqUFields
  <1>2. IsSeq(u.program.swapped)
    BY WorldFacts
  <1>3. P([w |-> w1, p |-> rest])
    BY <1>1 DEF P
  <1>4. \A acc : \A j \in 1..Len(u.program.swapped) : P(acc) => P(Op(acc, u.program.swapped[j]))
    BY ProgramAskW, IsSeqAppend DEF P
  <1>5. P(st)
    <2> HIDE DEF Op, P, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1> HIDE DEF st, w1, Op
  <1> QED
    BY <1>5, ProgramRolledBackW, SetContW, ProgramsContOK DEF ProgramRollBack, P, st, w1, Op

LEMMA ProgramBuiltW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW rest, IsSeq(rest)
  PROVE  WorldOK(ProgramBuilt(w, i, rest))
  <1> DEFINE w1 == SwitchProgramRecords(MarkSwapped(SetCont(w, NoCont), i, TRUE))
             replicas == U(w1).program.replicas
             others == [j \in 1..(Len(replicas) - 1) |-> IF j < i THEN j ELSE j + 1]
             Op(s, j) == [w |-> ProgramAsk(s.w, replicas[j].launch, FALSE, FALSE),
                          p |-> Append(s.p, Pending(Ticket(s.w), j, FALSE, 0))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(others, [w |-> Enter(w1, "switching"), p |-> rest], Op)
  <1>1. WorldOK(w1)
    BY SetContW, NoContOK, MarkSwappedW, SwitchProgramRecordsW
  <1>2. IsSeq(replicas)
    BY <1>1, WorldFacts
  <1>3. IsSeq(others)
    <2>1. Len(replicas) - 1 \in Int
      BY <1>2, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>4. P([w |-> Enter(w1, "switching"), p |-> rest])
    BY <1>1, EnterW DEF P
  <1>5. \A acc : \A j \in 1..Len(others) : P(acc) => P(Op(acc, others[j]))
    BY ProgramAskW, IsSeqAppend DEF P
  <1>6. P(st)
    <2> HIDE DEF Op, P, w1, others, replicas
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldOK(CommitProgram(w1))
    BY <1>1, CommitProgramW
  <1> HIDE DEF st, w1, Op, others, replicas
  <1> QED
    BY <1>6, <1>7, CommitProgramW, SetContW, ProgramsContOK DEF ProgramBuilt, P, st, w1, Op, others, replicas

LEMMA SourcesCopiedW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(SourcesCopied(w))
  <1>1. IsSeq(U(w).nodes)
    BY WorldFacts
  <1> QED
    BY <1>1, StartProgramW, PrepareEachW DEF SourcesCopied

LEMMA PrepareGenerationW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(PrepareGeneration(w))
  <1>1. \A hs : WorldOK(SetCont(w, [NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2, !.ticket = Ticket(w)]))
    BY StepContOK, SetContW
  <1> QED
    BY <1>1, AskW, SourcesCopiedW DEF PrepareGeneration

LEMMA ProgramDeclinedW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ProgramDeclined(w))
  <1> DEFINE w1 == SetU(SetCont(w, NoCont), "program", NoProgram)
  <1>1. WorldOK(w1)
    BY SetContW, NoContOK, SetUProgramW, NoProgramOK
  <1>2. IsSeq(U(w1).nodes)
    BY <1>1, WorldFacts
  <1>3. ProgramDeclined(w) = PrepareEach(w1, U(w1).nodes)
    BY DEF ProgramDeclined
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>2, <1>3, PrepareEachW

LEMMA ProgramUnbuiltW ==
  ASSUME NEW w, WorldOK(w), NEW rest, IsSeq(rest)
  PROVE  WorldOK(ProgramUnbuilt(w, rest))
  BY SetContW, NoContOK, ProgramsContOK, AbandonW DEF ProgramUnbuilt

LEMMA FailsOnW ==
  ASSUME NEW w, WorldOK(w), NEW r
  PROVE  WorldOK(FailsOn(w, r)) /\ WorldOK(AbandonsOn(w, r))
  BY SetUW DEF FailsOn, AbandonsOn, UFields, SeqUFields

LEMMA FailsUntrustedW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(FailsUntrusted(w)) /\ WorldOK(AbandonsUntrusted(w))
  BY SetUW DEF FailsUntrusted, AbandonsUntrusted, UFields, SeqUFields

LEMMA ProgramInstalledW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW rest, IsSeq(rest), NEW ok
  PROVE  WorldOK(ProgramInstalled(w, i, rest, ok))
  <1>1. WorldOK(MarkSwapped(w, i, TRUE))
    BY MarkSwappedW
  <1> QED
    BY <1>1, FailsUntrustedW, ProgramRollBackW, CommitProgramW, SetContW, NoContOK, ProgramsContOK DEF ProgramInstalled

LEMMA ProgramRestoreDoneW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW restore, NEW rest, IsSeq(rest), NEW ok
  PROVE  WorldOK(ProgramRestoreDone(w, i, restore, rest, ok))
  <1> DEFINE u == U(w)
             st == IF ~restore /\ ok
                   THEN LET w1 == MarkSwapped(w, i, TRUE)
                        IN [w |-> ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE),
                            p |-> Append(rest, Pending(Ticket(w1), i, TRUE, 0))]
                   ELSE IF restore THEN [w |-> MarkSwapped(w, i, FALSE), p |-> rest]
                   ELSE [w |-> w, p |-> rest]
  <1>1. WorldOK(st.w) /\ IsSeq(st.p)
    BY MarkSwappedW, ProgramAskW, IsSeqAppend
  <1> HIDE DEF st
  <1> QED
    BY <1>1, SetContW, ProgramsContOK, NoContOK, SettleW, ProgramRolledBackW DEF ProgramRestoreDone, st

LEMMA ProgramDoneW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW outcome
  PROVE  WorldOK(ProgramDone(w, ticket, outcome))
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFacts, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1> HIDE DEF rest
  <1> QED
    BY <1>1, ProgramBuiltW, ProgramDeclinedW, ProgramUnbuiltW, ProgramInstalledW, ProgramRestoreDoneW
    DEF ProgramDone, rest

-----------------------------------------------------------------------------
(* The rollback.                                                            *)

LEMMA RollBackW ==
  ASSUME NEW w, WorldOK(w), NEW failed
  PROVE  WorldOK(RollBack(w, failed))
  <1>1. WorldOK(ProgramRollBack(w, IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>))
    BY ProgramRollBackW, WorldFacts, IsSeqEmpty
  <1> DEFINE w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
             u == U(w1)
  <1>2. WorldOK(w1)
    BY SetUW, EnterW DEF UFields, SeqUFields
  <1>3. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ Len(u.nodes) \in Nat
    BY <1>2, WorldFacts, IsSeqLen
  <1> DEFINE GOp(x, i) == IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                          ELSE RollbackCmd(x, u.nodes[i], u.untrusted)
  <1>4. WorldOK(ProgressRollback(FoldRange(Len(u.nodes), w1, GOp)))
    <2>1. \A acc : \A i \in 1..Len(u.nodes) : WorldOK(acc) => WorldOK(GOp(acc, i))
      BY SetUW, RollbackCmdW DEF UFields, SeqUFields
    <2>2. WorldOK(FoldRange(Len(u.nodes), w1, GOp))
      <3> HIDE DEF GOp, w1, u
      <3> QED
        BY ONLY <1>2, <1>3, <2>1, FoldRangeInv, IsaM("blast")
    <2> QED
      BY <2>2, ProgressRollbackW
  <1> DEFINE w2 == SetRec(w1, u.te, "status", "released")
             w3 == IF failed # 0 /\ failed \notin u.tleft
                   THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                   ELSE w2
             EOp(st, i) ==
               IF i \in u.prevExited
               THEN IF i \in U(st.w).relaunchDue THEN st
                    ELSE [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i}),
                                    !.relaunch = Append(@, i)]
               ELSE IF ~u.draining THEN [st EXCEPT !.still = Append(@, i)]
               ELSE [st EXCEPT !.promote = Append(@, i)]
             SP(st) == /\ DOMAIN st = {"w", "relaunch", "promote", "still"}
                       /\ WorldOK(st.w) /\ IsSeq(st.relaunch) /\ IsSeq(st.promote) /\ IsSeq(st.still)
             p0 == [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>]
             p == FoldRange(Len(u.nodes), p0, EOp)
  <1>5. WorldOK(w3)
    BY <1>2, SetRecW, SetUW, StopW DEF UFields, SeqUFields
  <1>6. SP(p0)
    BY <1>5, IsSeqEmpty DEF SP
  <1>7. \A st : \A i \in 1..Len(u.nodes) : SP(st) => SP(EOp(st, i))
    <2> SUFFICES ASSUME NEW st, NEW i \in 1..Len(u.nodes), SP(st)
                 PROVE  SP(EOp(st, i))
      OBVIOUS
    <2> HIDE DEF w1, w2, w3, GOp, p0, p
    <2>1. CASE i \in u.prevExited /\ i \in U(st.w).relaunchDue
      BY <2>1 DEF EOp
    <2>2. CASE i \in u.prevExited /\ i \notin U(st.w).relaunchDue
      <3>1. WorldOK(SetU(st.w, "relaunchDue", U(st.w).relaunchDue \cup {i}))
        BY SetUW DEF SP, UFields, SeqUFields
      <3>2. IsSeq(Append(st.relaunch, i))
        BY IsSeqAppend DEF SP
      <3> QED
        BY <2>2, <3>1, <3>2 DEF EOp, SP
    <2>3. CASE i \notin u.prevExited /\ ~u.draining
      BY <2>3, IsSeqAppend DEF EOp, SP
    <2>4. CASE i \notin u.prevExited /\ u.draining
      BY <2>4, IsSeqAppend DEF EOp, SP
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>8. SP(p)
    <2> HIDE DEF SP, EOp, p0, w3, w2, w1, u
    <2> QED
      BY ONLY <1>3, <1>6, <1>7, FoldRangeInv, IsaM("blast")
  <1> DEFINE ROp(x, i) == Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch])
             POp(x, i) == PromotePrevious(x, i)
             SOp(x, i) == PreviousServes(x, i)
             CAsk(x, s) == ClaimAsk(x, s)
             w4 == Fold(p.relaunch, p.w, ROp)
             w5 == Fold(p.promote, w4, POp)
             w6 == Fold(p.still, w5, SOp)
             w7 == IF "RetireEarly" \in Hazards THEN Fold(RetireSteps(w6, {u.te}), w6, CAsk) ELSE w6
  <1>9. WorldOK(w4)
    <2>1. \A acc : \A i \in 1..Len(p.relaunch) : WorldOK(acc) => WorldOK(ROp(acc, p.relaunch[i]))
      BY AskW
    <2>2. WorldOK(p.w) /\ IsSeq(p.relaunch)
      BY <1>8 DEF SP
    <2> HIDE DEF ROp, p, SP, EOp, p0, w3, w2, w1, u
    <2> QED
      BY ONLY <2>1, <2>2, FoldInv, IsaM("blast")
  <1>10. WorldOK(w5)
    <2>1. \A acc : \A i \in 1..Len(p.promote) : WorldOK(acc) => WorldOK(POp(acc, p.promote[i]))
      BY PromotePreviousW
    <2>2. IsSeq(p.promote)
      BY <1>8 DEF SP
    <2> HIDE DEF POp, w4, p, SP, EOp, p0, w3, w2, w1, u
    <2> QED
      BY ONLY <1>9, <2>1, <2>2, FoldInv, IsaM("blast")
  <1>11. WorldOK(w6)
    <2>1. \A acc : \A i \in 1..Len(p.still) : WorldOK(acc) => WorldOK(SOp(acc, p.still[i]))
      BY PreviousServesW
    <2>2. IsSeq(p.still)
      BY <1>8 DEF SP
    <2> HIDE DEF SOp, w5, w4, p, SP, EOp, p0, w3, w2, w1, u
    <2> QED
      BY ONLY <1>10, <2>1, <2>2, FoldInv, IsaM("blast")
  <1>12. WorldOK(w7)
    <2>1. IsSeq(RetireSteps(w6, {u.te}))
      BY <1>11, RetireStepsSeq
    <2>2. \A acc : \A i \in 1..Len(RetireSteps(w6, {u.te})) :
             WorldOK(acc) => WorldOK(CAsk(acc, RetireSteps(w6, {u.te})[i]))
      BY ClaimAskW
    <2>3. WorldOK(Fold(RetireSteps(w6, {u.te}), w6, CAsk))
      <3> HIDE DEF CAsk, w6, w5, w4, p, SP, EOp, p0, w3, w2, w1, u
      <3> QED
        BY ONLY <1>11, <2>1, <2>2, FoldInv, IsaM("blast")
    <2> QED
      BY <1>11, <2>3
  <1>13. WorldOK(ProgressRollback(w7))
    BY <1>12, ProgressRollbackW
  <1> HIDE DEF w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk, SP
  <1> QED
    BY <1>1, <1>4, <1>13
    DEF RollBack, w1, u, w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk

-----------------------------------------------------------------------------
(* `progress`.                                                              *)

LEMMA ProgressSwitchW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ProgressSwitch(w))
  <1> DEFINE u == U(w)
             w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
                   THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
  <1>1. WorldOK(w1)
    BY SetUW, DrainNodesW DEF UFields, SeqUFields
  <1>2. IsSeq(PreviousRecords(w1))
    BY <1>1, PreviousRecordsSeq
  <1>3. \A w2 :
          WorldOK(w2) =>
            /\ WorldOK(Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial"))
    <2> SUFFICES ASSUME NEW w2, WorldOK(w2)
                 PROVE  WorldOK(Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial"))
      OBVIOUS
    <2>1. WorldOK([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE])
      BY DEF WorldOK, DaemonOK, UpdateOK, DFields, UFields
    <2> QED
      BY <2>1, EnterW
  <1>4. \A w3 : WorldOK(w3) => WorldOK(CommitTrial(w3))
    BY CommitTrialW
  <1>5. WorldOK(OnRecords(w1, PreviousRecords(w1), "switched")) /\ WorldOK(SetRec(w1, u.te, "status", "trial"))
    BY <1>1, <1>2, OnRecordsW, SetRecW
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF ProgressSwitch, w1

LEMMA ProgressW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(Progress(w))
  BY SwitchW, ProgressSwitchW, ProgressRollbackW, ProgressTrialW DEF Progress

-----------------------------------------------------------------------------
(* Reports, hellos and exits.                                               *)

LEMMA GenerationReportW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW r
  PROVE  WorldOK(GenerationReport(w, i, r))
  <1> DEFINE u == U(w)
  <1>1. IsSeq([u.nodes EXCEPT ![i].gen = r.g])
    BY WorldFacts, IsSeqDomain
  <1>2. WorldOK(SetU(SetU(w, "nodes", [u.nodes EXCEPT ![i].gen = r.g]), "acked", u.acked \cup {i}))
    BY <1>1, SetUSeqW, SetUW DEF UFields, SeqUFields
  <1>3. WorldOK(SetU(w, "acked", u.acked \cup {i}))
    BY SetUW DEF UFields, SeqUFields
  <1> QED
    BY <1>2, <1>3, AbandonW, RollBackW, FailsOnW, FailsUntrustedW DEF GenerationReport

LEMMA TargetReportW ==
  ASSUME NEW w, WorldOK(w), NEW j, NEW r
  PROVE  WorldOK(TargetReport(w, j, r))
  <1> DEFINE u == U(w)
             t == u.targets[j]
  <1>1. IsSeq(u.targets) /\ IsSeq(u.nodes)
    BY WorldFacts
  <1>2. IsSeq([u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares])
    BY <1>1, IsSeqDomain
  <1>3. WorldOK(SetU(SetRec(SetU(w, "targets", [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares]),
                            u.te, "gen", r.g),
                     "parked", u.parked \cup {j}))
    <2>1. WorldOK(SetU(w, "targets", [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares]))
      BY <1>2, SetUSeqW
    <2> QED
      BY <2>1, SetRecW, SetUW DEF UFields, SeqUFields
  <1>5. WorldOK(GrowOn(w, {r.host}, u.nodes))
    BY <1>1, GrowOnW
  <1>6. WorldOK(SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j}))
    BY RouteW, SetUW DEF UFields, SeqUFields
  <1>7. /\ WorldOK(SetU(w, "tleft", u.tleft \cup {j}))
        /\ WorldOK(Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch))
    BY SetUW, StopW DEF UFields, SeqUFields
  <1> HIDE DEF t
  <1> QED
    BY <1>3, <1>5, <1>6, <1>7, AbandonW, RollBackW, FailsOnW, FailsUntrustedW DEF TargetReport, t

LEMMA PreviousReportW ==
  ASSUME NEW w, WorldOK(w), NEW i, NEW r
  PROVE  WorldOK(PreviousReport(w, i, r))
  <1> DEFINE u == U(w)
  <1>1. IsSeq(u.targets)
    BY WorldFacts
  <1>3. WorldOK(SetU(w, "drained", u.drained \cup {i}))
    BY SetUW DEF UFields, SeqUFields
  <1> QED
    BY <1>1, <1>3, PromotePreviousW, PreviousServesW, GrowOnW, AbandonW, RollBackW, FailsOnW, FailsUntrustedW DEF PreviousReport

LEMMA ReportArrivedW ==
  ASSUME NEW w, WorldOK(w), NEW host, NEW launch, NEW r
  PROVE  WorldOK(ReportArrived(w, host, launch, r))
  BY GenerationReportW, TargetReportW, PreviousReportW DEF ReportArrived

LEMMA HelloW ==
  ASSUME NEW w, WorldOK(w), NEW host, NEW launch, NEW build
  PROVE  WorldOK(Hello(w, host, launch, build))
  BY SetUW, AbandonW DEF Hello, UFields, SeqUFields

LEMMA ProveExitW ==
  ASSUME NEW w, WorldOK(w), NEW launch
  PROVE  WorldOK(ProveExit(w, launch))
  <1> DEFINE u == U(w)
             t == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA x : x.launch = launch) ELSE 0
             w1 == SetU(w, "texited", u.texited \cup {launch})
  <1>1. IsSeq(u.nodes)
    BY WorldFacts
  <1>2. WorldOK(w1) /\ WorldOK(GrowOn(w1, {u.targets[t].host}, u.nodes))
    <2>1. WorldOK(w1)
      BY SetUW DEF UFields, SeqUFields
    <2> QED
      BY <1>1, <2>1, GrowOnW
  <1>3. WorldOK(SetU(w, "prevExited", u.prevExited \cup {FirstIndex(u.nodes, LAMBDA x : x.launch = launch)}))
    BY SetUW DEF UFields, SeqUFields
  <1> HIDE DEF t, w1
  <1> QED
    BY <1>2, <1>3 DEF ProveExit, t, w1

LEMMA RelaunchTargetW ==
  ASSUME NEW w, WorldOK(w), NEW j, NEW launch
  PROVE  WorldOK(RelaunchTarget(w, j, launch))
  <1> DEFINE u == U(w)
             w1 == SetU(SetU(w, "trelaunchDue", u.trelaunchDue \cup {j}), "tlost", u.tlost \cup {j})
  <1>1. WorldOK(w1)
    BY SetUW DEF UFields, SeqUFields
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, AskW DEF RelaunchTarget, w1

LEMMA ExitW ==
  ASSUME NEW w, WorldOK(w), NEW host, NEW launch
  PROVE  WorldOK(Exit(w, host, launch))
  <1> DEFINE u == U(w)
             i == NodeOf(u, host, launch).i
  <1>1. WorldOK(ProgramRollBack(FailsUntrusted(w), IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>))
    BY FailsUntrustedW, ProgramRollBackW, WorldFacts, IsSeqEmpty
  <1>2. WorldOK(SetU(w, "acked", u.acked \cup {i}))
    BY SetUW DEF UFields, SeqUFields
  <1>3. /\ WorldOK(SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch}))
        /\ WorldOK(GrowOn(SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch}),
                          {u.targets[i].host}, u.nodes))
    <2>1. IsSeq(u.nodes)
      BY WorldFacts
    <2>2. WorldOK(SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch}))
      BY SetUW DEF UFields, SeqUFields
    <2> QED
      BY <2>1, <2>2, GrowOnW
  <1> DEFINE w1 == SetU(w, "prevExited", u.prevExited \cup {i})
             w3 == SetU(w1, "drained", u.drained \ {i})
  <1>4. WorldOK(w1) /\ WorldOK(SetU(w1, "drained", u.drained \cup {i})) /\ WorldOK(w3)
    BY SetUW DEF UFields, SeqUFields
  <1>5. WorldOK(Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                    [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch]))
    BY <1>4, SetUW, AskW DEF UFields, SeqUFields
  <1> HIDE DEF w1, w3
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, AbandonW, RollBackW, RelaunchTargetW, FailsUntrustedW DEF Exit, w1, w3

LEMMA StopEndedW ==
  ASSUME NEW w, WorldOK(w), NEW launch, NEW proven
  PROVE  WorldOK(StopEnded(w, launch, proven))
  BY ResolveStopsW, ProveExitW DEF StopEnded

LEMMA UndeliveredW ==
  ASSUME NEW w, WorldOK(w), NEW host, NEW launch, NEW n
  PROVE  WorldOK(Undelivered(w, host, launch, n))
  BY AbandonW, RollBackW, StopW, SetUW, FailsUntrustedW DEF Undelivered, UFields, SeqUFields

-----------------------------------------------------------------------------
(* The storage held for engines not proven ended, and the retirement of   *)
(* the epochs awaiting it.                                                  *)

\* An exit drops the pairs held for its engine and queues the epochs no pair names any more: two
\* fields no fold reads, the second read in the world the first changed.
LEMMA ProveHeldW ==
  ASSUME NEW w, WorldOK(w), NEW l
  PROVE  WorldOK(ProveHeld(w, l))
  <1> DEFINE gone == {p \in w.d.held : p[2] = l}
             left == w.d.held \ gone
             freed == {p[1] : p \in gone} \ {p[1] : p \in left}
             w1 == [w EXCEPT !.d["held"] = left]
  <1>0. /\ {"held", "retire"} \subseteq DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
        /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFacts DEF DFields
  <1>1. WorldOK(w1)
    BY <1>0, DFieldW
  <1>2. WorldOK([w1 EXCEPT !.d["retire"] = w.d.retire \cup freed])
    BY <1>0, <1>1, DFieldW
  <1>3. ProveHeld(w, l) = [w1 EXCEPT !.d["retire"] = w.d.retire \cup freed]
    BY <1>0 DEF ProveHeld
  <1> QED
    BY <1>2, <1>3

LEMMA ProveHeldAllW ==
  ASSUME NEW w, WorldOK(w), NEW es, IsSeq(es)
  PROVE  WorldOK(ProveHeldAll(w, es))
  <1> DEFINE Op(x, e) == IF e.k = "exit" /\ ~("DropIdleExits" \in Hazards /\ ~x.d.active) THEN ProveHeld(x, e.launch) ELSE x
             P(x) == WorldOK(x)
  <1>1. P(w)
    BY DEF P
  <1>2. \A acc : \A i \in 1..Len(es) : P(acc) => P(Op(acc, es[i]))
    BY ProveHeldW DEF P
  <1>3. P(Fold(es, w, Op))
    <2> HIDE DEF Op, P
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF ProveHeldAll, P

\* With nothing in flight the retirement begins with its first claim: the retirement record, a
\* field no fold reads, replaced whole.
LEMMA RetireQueuedW ==
  ASSUME NEW w, WorldOK(w), NEW input
  PROVE  WorldOK(RetireQueued(w, input))
  <1>0. "retirement" \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
    BY DEF DFields
  <1>1. \A r : WorldOK([w EXCEPT !.d["retirement"] = r])
    BY <1>0, DFieldW
  <1>2. \A r, s : WorldOK(ClaimAsk([w EXCEPT !.d["retirement"] = r], s))
    BY <1>1, ClaimAskW
  <1> QED
    BY <1>2 DEF RetireQueued

\* The retirement record's cursor, error and ticket changed, or the retirement ended with the epochs
\* awaiting retirement changed: fields no fold reads.
LEMMA RetirementFieldsW ==
  ASSUME NEW w, WorldOK(w), NEW a, NEW e, NEW t, NEW x
  PROVE  /\ WorldOK([w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t])
         /\ WorldOK([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x])
  <1>1. WorldOK([w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t])
    BY DEF WorldOK, DaemonOK, DFields
  <1>2. WorldOK([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x])
    BY DEF WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>1, <1>2

\* A claim of the retirement ends: the next claim goes out with the retirement record's cursor,
\* error and ticket changed, or the retirement ends and the epochs it retired leave those awaiting
\* retirement. The names below are those of `RetirementClaimed`.
LEMMA RetirementClaimedW ==
  ASSUME NEW w, WorldOK(w), NEW ok
  PROVE  WorldOK(RetirementClaimed(w, ok))
  <1> DEFINE r == w.d.retirement
             batch == r.steps[r.cursor].batch
             after == {j \in (r.cursor + 1)..Len(r.steps) : ok \/ r.steps[j].batch # batch}
             cursor == IF after = {} THEN Len(r.steps) + 1 ELSE CHOOSE j \in after : \A x \in after : j <= x
             err == r.err \/ ~ok
  <1>1. WorldOK(ClaimAsk([w EXCEPT !.d.retirement.cursor = cursor, !.d.retirement.err = err,
                                   !.d.retirement.ticket = Ticket(w)], r.steps[cursor]))
    BY RetirementFieldsW, ClaimAskW
  <1>2. WorldOK([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF err THEN @ ELSE @ \ r.retiring])
    BY RetirementFieldsW
  <1> QED
    BY <1>1, <1>2 DEF RetirementClaimed

-----------------------------------------------------------------------------
(* A wake's events: every exit first proves the storage held for its      *)
(* engine, then the update in flight takes them.                            *)

LEMMA EventsW ==
  ASSUME NEW w, WorldOK(w), NEW es, EventsOK(es)
  PROVE  WorldOK(Events(w, es))
  <1> DEFINE Op(x, e) == IF ~x.d.active THEN x
                         ELSE IF Ended(U(x).phase) THEN (IF e.k = "exit" THEN ProveExit(x, e.launch) ELSE x)
                         ELSE CASE e.k = "hello" -> Hello(x, e.host, e.launch, e.build)
                                [] e.k = "report" -> ReportArrived(x, e.host, e.launch, e.r)
                                [] e.k = "exit" -> Exit(x, e.host, e.launch)
  <1>1. IsSeq(es) /\ \A j \in 1..Len(es) : es[j].k \in EventKinds
    BY DEF EventsOK
  <1>2. \A acc : \A j \in 1..Len(es) : WorldOK(acc) => WorldOK(Op(acc, es[j]))
    BY <1>1, ProveExitW, HelloW, ReportArrivedW, ExitW DEF EventKinds
  <1>3. WorldOK(Fold(es, w, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldOK(w), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF Events

LEMMA AdvanceUpdaterW ==
  ASSUME NEW w, WorldOK(w), NEW es, EventsOK(es)
  PROVE  WorldOK(AdvanceUpdater(w, es))
  <1>1. WorldOK(ProveHeldAll(w, es))
    BY ProveHeldAllW DEF EventsOK
  <1> QED
    BY <1>1, EventsW, ResolveStopsW, ProgressW, SettleW DEF AdvanceUpdater

-----------------------------------------------------------------------------
(* Starting an update.                                                      *)

LEMMA NewUpdateOK ==
  ASSUME NEW input, ApplyOK(input), NEW x
  PROVE  UpdateOK(NewUpdate(input, x))
  <1>1. IsSeq(ProgramReplicas(input.nodes))
    BY ProgramReplicasSeq DEF ApplyOK
  <1>2. ProgramOK([NoProgram EXCEPT !.on = TRUE, !.replicas = ProgramReplicas(input.nodes),
                                    !.standbys = input.standbys])
    BY <1>1, NoProgramOK DEF ProgramOK, ApplyOK, PFields
  <1> QED
    BY <1>2, NoProgramOK, NoUpdateOK DEF NewUpdate, UpdateOK, ApplyOK, UFields

LEMMA ClaimPreparedW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(ClaimPrepared(w))
  <1> DEFINE u == U(w)
             f == [NoFinish EXCEPT !.k = "prepare", !.retire = u.retire, !.engines = u.nodes \o u.bystanders,
                                   !.growHosts = Hosts(u)]
  <1>1. IsSeq(u.nodes \o u.bystanders)
    BY WorldFacts, IsSeqConcat
  <1>2. FinishOK(f) /\ f.k \in FinishKinds
    BY <1>1, NoFinishOK DEF FinishOK, FFields, FinishKinds
  <1> HIDE DEF f
  <1> QED
    BY <1>2, StartClaimsW DEF ClaimPrepared, f

LEMMA HeadIndicesSeq ==
  ASSUME NEW ns, IsSeq(ns)
  PROVE  IsSeq(HeadIndices(ns))
  <1> DEFINE Op(acc, i) == IF ns[i].launch = ns[i].head THEN Append(acc, i) ELSE acc
  <1>1. Len(ns) \in Nat
    BY IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(ns) : IsSeq(acc) => IsSeq(Op(acc, i))
    BY IsSeqAppend
  <1>3. IsSeq(<< >>)
    BY IsSeqEmpty
  <1>4. IsSeq(FoldRange(Len(ns), << >>, Op))
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>4 DEF HeadIndices

LEMMA StartSpawnTargetsW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(StartSpawnTargets(w))
  BY StepContOK, SetContW, SpawnAskW, AbandonW DEF StartSpawnTargets

LEMMA PrepareEpochW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(PrepareEpoch(w))
  <1> DEFINE u == U(w)
             heads == HeadIndices(u.nodes)
             Op(s, idx) == [w |-> HoldSanitizerAsk(s.w, u.nodes[idx].launch, TRUE),
                            p |-> Append(s.p, Pending(Ticket(s.w), idx, FALSE, 0))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(heads, [w |-> w, p |-> << >>], Op)
  <1>1. IsSeq(heads)
    BY WorldFacts, HeadIndicesSeq
  <1>2. P([w |-> w, p |-> << >>])
    BY IsSeqEmpty DEF P
  <1>3. \A acc : \A j \in 1..Len(heads) : P(acc) => P(Op(acc, heads[j]))
    BY HoldSanitizerAskW, IsSeqAppend DEF P
  <1>4. P(st)
    <2> HIDE DEF Op, P, heads, u
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldInv, IsaM("blast")
  <1>5. WorldOK(st.w) /\ IsSeq(st.p)
    BY <1>4 DEF P
  <1>6. WorldOK(SetCont(st.w, [NoCont EXCEPT !.k = "sanitizers", !.pending = st.p]))
    BY <1>5, PendingContOK, SetContW
  <1> HIDE DEF st, heads, Op, P
  <1> QED
    BY <1>6, AbandonW, StartSpawnTargetsW DEF PrepareEpoch, st, heads, Op

LEMMA SanitizerHeldDoneW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW outcome
  PROVE  WorldOK(SanitizerHeldDone(w, ticket, outcome))
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             u == U(w)
             entry == c.pending[at]
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
             ok == outcome.k = "done"
             w1 == IF ok THEN SetU(w, "sanHeld", u.sanHeld \cup {entry.index}) ELSE w
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFacts, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>2. WorldOK(w1)
    BY SetUW DEF UFields, SeqUFields
  <1>3. WorldOK(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest]))
    BY <1>1, <1>2, PendingContOK, SetContW
  <1>4. WorldOK(SetCont(w1, NoCont))
    BY <1>2, SetContW, NoContOK
  <1> HIDE DEF w1, rest, entry, ok
  <1> QED
    BY <1>3, <1>4, AbandonW, AbandonClaimsW, StartSpawnTargetsW
    DEF SanitizerHeldDone, w1, rest, entry, ok

LEMMA RecoverySettleW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(RecoverySettle(w))
  <1> DEFINE u == U(w)
             w1 == IF u.rfailed \/ u.started = {} THEN SetU(w, "failed", TRUE) ELSE w
             w2 == Record(w1, u.te, [status |-> IF u.started # {} \/ "ServeUnstarted" \in Hazards
                                                THEN "serving" ELSE "released",
                                     mods |-> u.tmods, prev |-> "none", gen |-> 0])
             Op(s, h) == [w |-> Ask(s.w, [k |-> "publish", ticket |-> Ticket(s.w), host |-> h, epoch |-> u.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, 0))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(u.rhosts, [w |-> Route(w2, u.te, Whole), p |-> << >>], Op)
  <1>1. WorldOK(w2)
    BY SetUW, RecordW DEF UFields, SeqUFields
  <1>2. IsSeq(u.rhosts)
    BY WorldFacts
  <1>3. P([w |-> Route(w2, u.te, Whole), p |-> << >>])
    BY <1>1, RouteW, IsSeqEmpty DEF P
  <1>4. \A acc : \A j \in 1..Len(u.rhosts) : P(acc) => P(Op(acc, u.rhosts[j]))
    BY AskW, IsSeqAppend DEF P
  <1>5. P(st)
    <2> HIDE DEF Op, P, w2, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. WorldOK(st.w) /\ IsSeq(st.p)
    BY <1>5 DEF P
  <1>7. WorldOK(Enter(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), "committed"))
    BY <1>6, PendingContOK, SetContW, EnterW
  <1>8. WorldOK(Settle(Enter(st.w, "committed"))) /\ WorldOK(Settle(Enter(w2, "abandoned")))
    BY <1>1, <1>6, EnterW, SettleW
  <1> HIDE DEF st, w2, w1, Op, P
  <1> QED
    BY <1>7, <1>8 DEF RecoverySettle, st, w2, w1, Op

LEMMA StartRecoveryW ==
  ASSUME NEW w, WorldOK(w), NEW input, ApplyOK(input)
  PROVE  WorldOK(StartRecovery(w, input))
  <1> DEFINE w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE]
             w2 == Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
             Op(s, r) == [w |-> Ask(s.w, [k |-> "restart", ticket |-> Ticket(s.w), replica |-> r.replica,
                                          epoch |-> input.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, r.replica))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(input.replicas, [w |-> w2, p |-> << >>], Op)
  <1>1. WorldOK(w1)
    BY NewUpdateOK DEF WorldOK, DaemonOK, DFields
  <1>2. WorldOK(w2)
    BY <1>1, RecordW
  <1>3. IsSeq(input.replicas)
    BY DEF ApplyOK
  <1>4. P([w |-> w2, p |-> << >>])
    BY <1>2, IsSeqEmpty DEF P
  <1>5. \A acc : \A j \in 1..Len(input.replicas) : P(acc) => P(Op(acc, input.replicas[j]))
    BY AskW, IsSeqAppend DEF P
  <1>6. P(st)
    <2> HIDE DEF Op, P, w2, w1
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldOK(st.w) /\ IsSeq(st.p)
    BY <1>6 DEF P
  <1> HIDE DEF st, w2, w1, Op, P
  <1> QED
    BY <1>7, PendingContOK, SetContW, RecoverySettleW DEF StartRecovery, st, w2, w1, Op

LEMMA RecoveryRestartDoneW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW replica, NEW outcome
  PROVE  WorldOK(RecoveryRestartDone(w, ticket, replica, outcome))
  <1> DEFINE c == w.d.cont
             u == U(w)
             rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
             w1 == IF outcome.k = "started"
                   THEN Send(SetU(w, "started", u.started \cup {[replica |-> replica, launch |-> outcome.launch]}),
                             [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te])
                   ELSE SetU(w, "rfailed", TRUE)
  <1>1. IsSeq(rest)
    <2>1. IsSeq(c.pending)
      BY WorldFacts
    <2> HIDE DEF c
    <2> QED
      BY ONLY <2>1, FilterSeq, IsaM("blast")
  <1>2. WorldOK(w1)
    BY SetUW, SendW DEF UFields, SeqUFields
  <1> HIDE DEF w1, rest
  <1> QED
    BY <1>1, <1>2, ContPendingW, SetContW, NoContOK, RecoverySettleW DEF RecoveryRestartDone, w1, rest

LEMMA RecoveryPublishedW ==
  ASSUME NEW w, WorldOK(w), NEW ticket
  PROVE  WorldOK(RecoveryPublished(w, ticket))
  <1> DEFINE c == w.d.cont
             rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
  <1>1. IsSeq(rest)
    <2>1. IsSeq(c.pending)
      BY WorldFacts
    <2> HIDE DEF c
    <2> QED
      BY ONLY <2>1, FilterSeq, IsaM("blast")
  <1> HIDE DEF rest
  <1> QED
    BY <1>1, ContPendingW, SetContW, NoContOK, SettleW DEF RecoveryPublished, rest

LEMMA ApplyUpdateW ==
  ASSUME NEW w, WorldOK(w), NEW input, ApplyOK(input)
  PROVE  WorldOK(ApplyUpdate(w, input))
  <1> DEFINE w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE,
                             !.d.retire = IF input.form = "epoch" THEN {} ELSE @]
             w2 == IF input.form = "epoch"
                   THEN Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
                   ELSE w1
  <1>1. WorldOK(w1)
    BY NewUpdateOK DEF WorldOK, DaemonOK, DFields
  <1>2. WorldOK(w2)
    BY <1>1, RecordW
  <1> HIDE DEF w1, w2
  <1> QED
    BY <1>2, StartRecoveryW, StartProgramW, PrepareEpochW, PrepareGenerationW DEF ApplyUpdate, w1, w2

-----------------------------------------------------------------------------
(* The retention of closed epochs' weights.                                 *)

LEMMA RetainedW ==
  ASSUME NEW w, WorldOK(w), NEW kept
  PROVE  WorldOK(Retained(w, kept))
  BY SetRetentionW, NoRetentionOK, SendW DEF Retained

LEMMA RetentionProgressW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(RetentionProgress(w))
  <1> DEFINE r == w.d.retention
             POp(acc, h) == acc \o [e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]]
             pairs == FoldRange(Len(r.hosts), << >>, POp)
             Op(s, x) == [w |-> Ask(s.w, [k |-> "keep", ticket |-> Ticket(s.w), host |-> x.host, epoch |-> x.epoch,
                                          toHost |-> FALSE]),
                          p |-> Append(s.p, Ticket(s.w))]
             P(s) == WorldOK(s.w) /\ IsSeq(s.p)
             st == Fold(pairs, [w |-> w, p |-> << >>], Op)
  <1>1. IsSeq(r.hosts) /\ IsSeq(r.epochs) /\ Len(r.hosts) \in Nat /\ Len(r.epochs) \in Nat
    BY WorldFacts, IsSeqLen
  <1>2. IsSeq(pairs)
    <2>1. \A acc : \A h \in 1..Len(r.hosts) : IsSeq(acc) => IsSeq(POp(acc, h))
      <3> SUFFICES ASSUME NEW acc, NEW h \in 1..Len(r.hosts), IsSeq(acc) PROVE IsSeq(POp(acc, h))
        OBVIOUS
      <3>1. IsSeq([e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]])
        BY <1>1, IsSeqFn
      <3> QED
        BY <3>1, IsSeqConcat
    <2>2. IsSeq(<< >>)
      BY IsSeqEmpty
    <2> HIDE DEF POp, r
    <2> QED
      BY ONLY <1>1, <2>1, <2>2, FoldRangeInv, IsaM("blast")
  <1>3. P([w |-> w, p |-> << >>])
    BY IsSeqEmpty DEF P
  <1>4. \A acc : \A j \in 1..Len(pairs) : P(acc) => P(Op(acc, pairs[j]))
    BY AskW, IsSeqAppend DEF P
  <1>5. P(st)
    <2> HIDE DEF Op, P, pairs, POp, r
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. WorldOK(st.w) /\ IsSeq(st.p)
    BY <1>5 DEF P
  <1>7. WorldOK([st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p])
    BY <1>6 DEF WorldOK, DaemonOK, RetentionOK, DFields, RFields
  <1> HIDE DEF st, pairs, POp, Op, P
  <1> QED
    BY <1>6, <1>7, RetainedW DEF RetentionProgress, st, pairs, POp, Op

LEMMA RetainW ==
  ASSUME NEW w, WorldOK(w), NEW input, IsSeq(input.engines), IsSeq(input.epochs), IsSeq(input.hosts)
  PROVE  WorldOK(Retain(w, input))
  <1> DEFINE Op(x, l) == IF l \in input.reaped THEN x
                         ELSE [w |-> Stop(x.w, l), s |-> Append(x.s, [ticket |-> Ticket(x.w), launch |-> l])]
             P(x) == WorldOK(x.w) /\ IsSeq(x.s)
             st == Fold(input.engines, [w |-> w, s |-> << >>], Op)
  <1>1. P([w |-> w, s |-> << >>])
    BY IsSeqEmpty DEF P
  <1>2. \A acc : \A j \in 1..Len(input.engines) : P(acc) => P(Op(acc, input.engines[j]))
    BY StopW, IsSeqAppend DEF P
  <1>3. P(st)
    <2> HIDE DEF Op, P
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(input.engines), FoldInv, IsaM("blast")
  <1>4. RetentionOK([NoRetention EXCEPT !.on = TRUE, !.epochs = input.epochs, !.hosts = input.hosts,
                                        !.stopping = st.s])
    BY <1>3, NoRetentionOK DEF P, RetentionOK, RFields
  <1>5. WorldOK([st.w EXCEPT !.d.retention = [NoRetention EXCEPT !.on = TRUE, !.epochs = input.epochs,
                                                                 !.hosts = input.hosts, !.stopping = st.s]])
    BY <1>3, <1>4, SetRetentionW DEF P
  <1> HIDE DEF st, Op, P
  <1> QED
    BY <1>5, SendW, RetentionProgressW DEF Retain, st, Op

LEMMA RetentionStoppedW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW outcome
  PROVE  WorldOK(RetentionStopped(w, ticket, outcome))
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.stopping)
    BY WorldFacts
  <1>2. IsSeq(Filter(r.stopping, LAMBDA s : s.ticket # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. WorldOK([w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                          !.d.retention.unproven = @ \/ outcome.k # "done"])
    BY <1>2 DEF WorldOK, DaemonOK, RetentionOK, DFields, RFields
  <1> QED
    BY <1>3, RetentionProgressW DEF RetentionStopped

LEMMA RetentionKeptW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW outcome
  PROVE  WorldOK(RetentionKept(w, ticket, outcome))
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.keeping)
    BY WorldFacts
  <1>2. IsSeq(Filter(r.keeping, LAMBDA t : t # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. WorldOK([w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                          !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}])
    BY <1>2 DEF WorldOK, DaemonOK, RetentionOK, DFields, RFields
  <1> QED
    BY <1>3, RetentionProgressW DEF RetentionKept

-----------------------------------------------------------------------------
(* The ends of effects.                                                     *)

LEMMA SourceCopiedW ==
  ASSUME NEW w, WorldOK(w), NEW c, ContOK(c), NEW ok
  PROVE  WorldOK(SourceCopied(w, c, ok))
  <1>1. ContOK([c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)])
    BY DEF ContOK, CFields
  <1>2. WorldOK(Settle(Enter(SetU(w, "failed", TRUE), "abandoned")))
    BY SetUW, EnterW, SettleW DEF UFields, SeqUFields
  <1> QED
    BY <1>1, <1>2, SetContW, AskW, SettleW, SourcesCopiedW DEF SourceCopied

LEMMA SpawnedW ==
  ASSUME NEW w, WorldOK(w), NEW c, NEW ok, NEW lost
  PROVE  WorldOK(Spawned(w, c, ok, lost))
  <1> DEFINE u == U(w)
             l == u.launches[c.next]
             w1 == IF ok \/ lost
                   THEN SetU(w, "targets", Append(u.targets, [launch |-> l.launch, host |-> l.host, head |-> l.head,
                                                              layout |-> l.layout, epoch |-> l.epoch,
                                                              scopes |-> l.scopes, gen |-> 0, shares |-> "none"]))
                   ELSE w
  <1>1. WorldOK(w1)
    BY WorldFacts, IsSeqAppend, SetUSeqW
  <1>2. WorldOK(SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)]),
                         u.launches[c.next + 1].launch))
    BY <1>1, StepContOK, SetContW, SpawnAskW
  <1> HIDE DEF w1, l
  <1> QED
    BY <1>1, <1>2, StopW, AbandonClaimsW, AbandonW, ClaimPreparedW DEF Spawned, w1, l

LEMMA ClaimedW ==
  ASSUME NEW w, WorldOK(w), NEW c, ContOK(c), c.k = "claims", NEW ok
  PROVE  WorldOK(Claimed(w, c, ok))
  <1>1. FinishOK(c.finish) /\ c.finish.k \in FinishKinds
    BY DEF ContOK
  <1> QED
    BY <1>1, ClaimAskW, SetContW, ClaimsContOK, ClaimsEndW DEF Claimed

LEMMA ReplyW ==
  ASSUME NEW w, WorldOK(w), NEW ticket, NEW effect, NEW outcome
  PROVE  WorldOK(Reply(w, ticket, effect, outcome))
  <1>1. WorldOK(SetCont(w, NoCont)) /\ ContOK(w.d.cont)
    BY SetContW, NoContOK, WorldFacts
  <1> QED
    BY <1>1, SourceCopiedW, SpawnedW, ClaimedW DEF Reply

LEMMA TargetRelaunchedW ==
  ASSUME NEW w, WorldOK(w), NEW j, NEW previous, NEW outcome
  PROVE  WorldOK(TargetRelaunched(w, j, previous, outcome))
  <1> DEFINE u == U(w)
             w1 == SetU(w, "trelaunchDue", u.trelaunchDue \ {j})
             launch == outcome.launch
             targets == IF "RelaunchStale" \in Hazards THEN u.targets
                        ELSE [k \in DOMAIN u.targets |->
                                [u.targets[k] EXCEPT !.launch = IF k = j THEN launch ELSE @,
                                                     !.head = IF @ = previous THEN launch ELSE @]]
             w2 == SetU(SetU(w1, "targets", targets), "tlost", u.tlost \ {j})
  <1>1. WorldOK(w1)
    BY SetUW DEF UFields, SeqUFields
  <1>2. IsSeq(targets)
    <2>1. IsSeq(u.targets)
      BY WorldFacts
    <2>2. IsSeq([k \in DOMAIN u.targets |->
                   [u.targets[k] EXCEPT !.launch = IF k = j THEN launch ELSE @,
                                        !.head = IF @ = previous THEN launch ELSE @]])
      BY <2>1, IsSeqDomain
    <2> QED
      BY <2>1, <2>2
  <1>3. WorldOK(w2) /\ WorldOK(Stop(w2, launch)) /\ WorldOK(SetU(w2, "tleft", u.tleft \ {j}))
    BY <1>1, <1>2, SetUSeqW, SetUW, StopW DEF UFields, SeqUFields
  <1> HIDE DEF w1, targets, w2
  <1> QED
    BY <1>1, <1>3, ProgressW, SettleW, RollBackW, FailsUntrustedW DEF TargetRelaunched, w1, targets, w2, launch

LEMMA RelaunchedW ==
  ASSUME NEW w, WorldOK(w), NEW previous, NEW outcome
  PROVE  WorldOK(Relaunched(w, previous, outcome))
  <1> DEFINE u == U(w)
             i == FirstIndex(u.nodes, LAMBDA n : n.launch = previous)
             nodes == [k \in DOMAIN u.nodes |->
                         [u.nodes[k] EXCEPT !.launch = IF k = i THEN outcome.launch ELSE @,
                                            !.head = IF @ = previous THEN outcome.launch ELSE @]]
             w1 == SetU(SetU(w, "nodes", nodes), "relaunchDue", u.relaunchDue \ {i})
  <1>0. IsSeq(u.nodes) /\ nodes = [j \in DOMAIN u.nodes |-> nodes[j]]
    BY WorldFacts
  <1>1. IsSeq(nodes)
    <2> HIDE DEF nodes
    <2> QED
      BY <1>0, IsSeqDomain
  <1>2. WorldOK(w1)
    BY <1>1, SetUSeqW, SetUW DEF UFields, SeqUFields
  <1>3. WorldOK(Settle(Progress(PreviousServes(w1, i))))
    BY <1>2, PreviousServesW, ProgressW, SettleW
  <1> DEFINE x1 == SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i})
             x2 == IF ~u.incorrect /\ ServeOn(u, outcome.beside)
                   THEN SetRec(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving")
                   ELSE x1
  <1>4a. WorldOK(x1)
    BY SetUW DEF UFields, SeqUFields
  <1>4b. WorldOK(x2)
    BY <1>4a, SetUW, SetRecW DEF UFields, SeqUFields
  <1>4. WorldOK(Settle(Progress(x2)))
    BY <1>4b, ProgressW, SettleW
  <1>5. \A j : WorldOK(TargetRelaunched(w, j, previous, outcome))
    BY TargetRelaunchedW
  <1> HIDE DEF w1, nodes, x1, x2
  <1> QED
    BY <1>3, <1>4, <1>5 DEF Relaunched, w1, nodes, x1, x2

LEMMA RevocationDoneW ==
  ASSUME NEW w, WorldOK(w), NEW launch, NEW outcome
  PROVE  WorldOK(RevocationDone(w, launch, outcome))
  BY SetUW, ResolveStopsW DEF RevocationDone, UFields, SeqUFields

LEMMA HandleDoneW ==
  ASSUME NEW w, WorldOK(w), NEW input, input.effect.k \in DoneKinds
  PROVE  WorldOK(HandleDone(w, input))
  <1> DEFINE t == input.ticket
             e == input.effect
             o == input.outcome
             w0 == IF e.k # "command" THEN [w EXCEPT !.d.asked = @ \ {t}] ELSE w
  <1>1. WorldOK(w0)
    BY DFieldW DEF DFields
  <1>2. /\ WorldOK(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))))
        /\ WorldOK(Settle(Progress(StopEnded(w0, e.launch, o.k = "done"))))
        /\ WorldOK(Settle(Progress(RevocationDone(w0, e.launch, o))))
    BY <1>1, UndeliveredW, StopEndedW, RevocationDoneW, ProgressW, SettleW
  <1> HIDE DEF w0
  <1> QED
    BY <1>1, <1>2, RecoveryRestartDoneW, RecoveryPublishedW, RetentionKeptW,
       RetentionStoppedW, ReplyW, RelaunchedW, ProgramDoneW, RevocationDoneW, SanitizerHeldDoneW,
       RetirementClaimedW
    DEF HandleDone, w0, DoneKinds

-----------------------------------------------------------------------------
(* The operator's and the trial's decisions, and the revisions.             *)

LEMMA CommitUpdateW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(CommitUpdate(w))
  BY SetUW, CommitTrialW, SettleW DEF CommitUpdate, UFields, SeqUFields

LEMMA RollbackUpdateW ==
  ASSUME NEW w, WorldOK(w)
  PROVE  WorldOK(RollbackUpdate(w))
  BY SetUW, AbandonW, RollBackW, SettleW DEF RollbackUpdate, UFields, SeqUFields

LEMMA SteerUpdateW ==
  ASSUME NEW w, WorldOK(w), NEW input
  PROVE  WorldOK(SteerUpdate(w, input))
  <1> DEFINE u == U(w)
             share == IF u.draining THEN u.share ELSE input.share
             w1 == SetU(SetU(w, "recompute", input.recompute), "share", share)
             w2 == IF share # u.share /\ u.tserving # {} THEN Route(w1, u.te, share) ELSE w1
  <1>1. WorldOK(w1)
    BY SetUW DEF UFields, SeqUFields
  <1>2. WorldOK(w2)
    BY <1>1, RouteW
  <1> HIDE DEF w1, w2, share
  <1> QED
    BY <1>2, ProgressW, SettleW DEF SteerUpdate, w1, w2, share

LEMMA RevisionStepOK ==
  ASSUME NEW x, DaemonOK(x), NEW input, input.k \in RevisionInputs
  PROVE  DaemonOK(RevisionStep(x, input))
  <1>1. \A y, n, r : DaemonOK(y) => DaemonOK(SetRev(y, n, r))
    BY DEF DaemonOK, SetRev, DFields
  <1>2. \A y : DaemonOK(y) => DaemonOK(Prune(y))
    BY DEF DaemonOK, Prune, DFields
  <1>3. \A y, v : DaemonOK(y) => DaemonOK([y EXCEPT !.cur = v]) /\ DaemonOK([y EXCEPT !.revs = v])
    BY DEF DaemonOK, DFields
  <1>4. CASE input.k = "begin"
    BY <1>1, <1>3, <1>4 DEF RevisionStep
  <1>5. CASE input.k = "converged"
    BY <1>1, <1>2, <1>3, <1>5 DEF RevisionStep
  <1>6. CASE input.k = "ended"
    BY <1>1, <1>6 DEF RevisionStep
  <1>7. CASE input.k = "abandon"
    BY <1>3, <1>7 DEF RevisionStep
  <1>8. CASE input.k = "start"
    BY <1>8 DEF RevisionStep
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8 DEF RevisionInputs

-----------------------------------------------------------------------------
(* One input.                                                               *)

THEOREM ActOK ==
  ASSUME NEW x, DaemonOK(x), NEW input, InputOK(input)
  PROVE  WorldOK(Act(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
  <1>1. WorldOK(w)
    BY IsSeqEmpty DEF WorldOK
  <1>2. input.k \in InputKinds
    BY DEF InputOK
  <1>3. CASE input.k = "adopt"
    <2>1. WorldOK([w EXCEPT !.d.recs = [y \in DOMAIN @ \cup DOMAIN input.recs |->
                                          IF y \in DOMAIN input.recs THEN input.recs[y] ELSE @[y]],
                            !.d.unavailable = @ \cup input.unavailable,
                            !.d.retire = @ \cup input.retire, !.d.held = @ \cup input.held])
      BY <1>1 DEF WorldOK, DaemonOK, DFields
    <2> QED
      BY <1>3, <2>1 DEF Act, RevisionInputs
  <1>4. CASE input.k = "apply"
    BY <1>1, <1>4, ApplyUpdateW DEF Act, RevisionInputs, InputOK
  <1>5. CASE input.k = "advance"
    BY <1>1, <1>5, AdvanceUpdaterW DEF Act, RevisionInputs, InputOK
  <1>6. CASE input.k = "commit"
    BY <1>1, <1>6, CommitUpdateW DEF Act, RevisionInputs
  <1>6a. CASE input.k = "steer"
    BY <1>1, <1>6a, SteerUpdateW DEF Act, RevisionInputs
  <1>7. CASE input.k = "rollback"
    BY <1>1, <1>7, RollbackUpdateW DEF Act, RevisionInputs
  <1>8. CASE input.k = "threshold"
    BY <1>1, <1>8, RollBackW, SettleW DEF Act, RevisionInputs
  <1>9. CASE input.k = "begin_trial"
    <2>1. WorldOK([w EXCEPT !.d.trial = TRUE])
      BY <1>1 DEF WorldOK, DaemonOK, DFields
    <2> QED
      BY <1>1, <1>9, <2>1 DEF Act, RevisionInputs
  <1>10. CASE input.k = "done"
    <2>1. WorldOK([w EXCEPT !.d.refusals = @ + 1])
      BY <1>1 DEF WorldOK, DaemonOK, DFields
    <2> QED
      BY <1>1, <1>10, <2>1, HandleDoneW DEF Act, InputOK, RevisionInputs
  <1>11. CASE input.k = "promote"
    BY <1>1, <1>11, PromoteCmdW, ProgramAskW DEF Act, RevisionInputs
  <1>13. CASE input.k = "retain"
    BY <1>1, <1>13, RetainW DEF Act, RevisionInputs, InputOK
  <1>15. CASE input.k = "retire"
    BY <1>1, <1>15, RetireQueuedW DEF Act, RevisionInputs
  <1>14. CASE input.k \in RevisionInputs
    <2>1. DaemonOK(RevisionStep(x, input))
      BY <1>14, RevisionStepOK
    <2>2. WorldOK([w EXCEPT !.d = RevisionStep(x, input)])
      BY <2>1, IsSeqEmpty DEF WorldOK
    <2>3. input.k \notin {"adopt", "apply", "advance", "commit", "steer", "rollback", "threshold", "begin_trial",
                          "done", "promote", "retain", "retire"}
      BY <1>14 DEF RevisionInputs
    <2>4. Act(x, input) = [[d |-> x, out |-> << >>] EXCEPT !.d = RevisionStep(x, input)]
      BY <1>14, <2>3 DEF Act
    <2> QED
      BY <2>2, <2>4
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>6a, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13, <1>14, <1>15 DEF InputKinds

THEOREM StepOK ==
  ASSUME NEW x, DaemonOK(x), NEW input, InputOK(input)
  PROVE  /\ IsSeq(Act(x, input).out) /\ DaemonOK(Act(x, input).d)
         /\ IsSeq(Sent(x, input)) /\ DaemonOK(Step(x, input))
  BY ActOK DEF WorldOK, Step, Sent
=============================================================================
