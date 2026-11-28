LEMMA GrowHeadsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW heads, IsSeq(heads), NEW engines
  PROVE  WorldR(GrowHeads(w, heads, engines), b) /\ GrowHeads(w, heads, engines).d = w.d
  <1> DEFINE Op(x, h) == LET k == FirstIndex(engines, LAMBDA e : e.launch = h)
                         IN IF k = 0 THEN x ELSE Cmd(x, engines[k], "grow")
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. \A acc : \A i \in 1..Len(heads) : FoldP(acc) => FoldP(Op(acc, heads[i]))
    BY CmdR DEF FoldP
  <1>2. FoldP(Fold(heads, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(heads), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF GrowHeads, FoldP

LEMMA GrowOnR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW hosts, NEW engines, IsSeq(engines)
  PROVE  WorldR(GrowOn(w, hosts, engines), b) /\ GrowOn(w, hosts, engines).d = w.d
  <1>1. IsSeq(Heads(engines, hosts, << >>))
    BY HeadsSeq, IsSeqEmpty
  <1> QED
    BY <1>1, GrowHeadsR DEF GrowOn

LEMMA StopAllR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, IsSeq(es)
  PROVE  /\ WorldR(StopAll(w, es), b) /\ U(StopAll(w, es)) = U(w) /\ StopAll(w, es).d.active = w.d.active
         /\ StopAll(w, es).d.cont = w.d.cont
  <1> DEFINE Op(x, e) == Stop(x, e.launch)
             FoldP(x) == WorldR(x, b) /\ U(x) = U(w) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont
  <1>1. \A acc : \A i \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[i]))
    BY StopR DEF FoldP
  <1>2. FoldP(Fold(es, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF StopAll, FoldP

LEMMA BeginAbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k = "abandon", NEW stopped
  PROVE  WorldR(BeginWith(w, steps, f, stopped, AbandonEnd), b)
  BY ClaimAskR, SetContR, ContKinds, ClaimsContOK, AbandonEndR DEF BeginWith, ClaimsCont, NoCont, FinishKinds

LEMMA StartAbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k = "abandon", NEW stopped
  PROVE  WorldR(StartWith(w, steps, f, stopped, AbandonEnd), b)
  BY SetContR, ContKinds, ClaimsContOK, BeginAbandonR DEF StartWith, ClaimsCont, NoCont, FinishKinds

LEMMA AbandonClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(AbandonClaims(w), b)
  <1> DEFINE u == U(w)
             f == [NoFinish EXCEPT !.k = "abandon", !.epoch = u.te, !.growHosts = NodeHosts(u.targets),
                                   !.claimed = u.claimed]
  <1>1. FinishOK(f) /\ f.k = "abandon"
    BY NoFinishOK DEF FinishOK, FFields, NoFinish
  <1> HIDE DEF f
  <1> QED
    BY <1>1, StartAbandonR DEF AbandonClaims, f

(* `ClaimsEnd`: a rollback's claims end only with every target proven.      *)

LEMMA ClaimsEndR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped, NEW err, NEW reply,
         f.k = "rollback" => EpochOn(w.d) /\ TL(U(w)) \subseteq U(w).texited /\ ~Preparing(w.d)
                            /\ U(w).trelaunchDue = {},
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(ClaimsEnd(w, f, stopped, err, reply), b)
  <1>1. IsSeq(f.engines) /\ IsSeq(U(w).nodes)
    BY WorldFactsR DEF FinishOK
  <1>2. CASE f.k = "prepare"
    BY <1>2, AbandonClaimsR, AbandonR, PrepareClaimedR DEF ClaimsEnd
  <1>3. CASE f.k = "abandon"
    BY <1>3, AbandonEndR DEF ClaimsEnd
  <1>4. CASE f.k = "commit"
    BY <1>1, <1>4, GrowOnR, SettleR DEF ClaimsEnd
  <1>5. CASE f.k = "rollback"
    <2> DEFINE w1 == GrowOn(w, f.growHosts, U(w).nodes)
    <2>1. WorldR(w1, b) /\ w1.d = w.d
      BY <1>1, GrowOnR
    <2>2. WorldR(Enter(w1, "rolled_back"), b)
      <3>1. ~Preparing(w1.d) /\ ~GenOn(w1.d) /\ TL(U(w1)) \subseteq U(w1).texited /\ U(w1).trelaunchDue = {}
        BY <1>5, <2>1 DEF U, EpochOn, GenOn
      <3> QED
        BY <2>1, <3>1, EnterR
    <2> QED
      BY <1>5, <2>2, SettleR DEF ClaimsEnd
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF FinishKinds

LEMMA BeginClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped,
         f.k = "rollback" => /\ EpochOn(w.d) /\ stopped = TL(U(w)) /\ Unproven(U(w), stopped) = {}
                            /\ ~Preparing(w.d) /\ U(w).trelaunchDue = {} /\ U(w).back,
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(BeginClaims(w, steps, f, stopped), b)
  <1>1. f.k = "rollback" => TL(U(w)) \subseteq U(w).texited
    BY ProvenTargets DEF WorldR, EpochOn, U
  <1>2. Ticket(w) # 0
    BY DEF WorldR, RollD, Ticket
  <1> QED
    BY <1>1, <1>2, ClaimAskR, SetContR, ContKinds, ClaimsContOK, ClaimsEndR DEF BeginClaims, BeginWith, ClaimsCont, NoCont

LEMMA StartClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped,
         f.k = "rollback" => EpochOn(w.d) /\ stopped = TL(U(w)) /\ ~Preparing(w.d) /\ U(w).trelaunchDue = {}
                            /\ U(w).back,
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(StartClaims(w, steps, f, stopped), b)
  <1>1. WorldR(BeginWith(w, steps, f, stopped, ClaimsEnd), b) \/ Unproven(U(w), stopped) # {}
    BY BeginClaimsR DEF BeginClaims
  <1> QED
    BY <1>1, SetContR, ContKinds, ClaimsContOK DEF StartClaims, StartWith, ClaimsCont, NoCont

LEMMA ResolveStopsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW dropped
  PROVE  WorldR(ResolveStops(w, dropped), b)
  <1> DEFINE c == w.d.cont
             revoke == c.finish.k = "rollback" /\ dropped \in c.awaiting
             w1 == IF revoke
                   THEN Ask(w, [k |-> "revoke", ticket |-> Ticket(w), launch |-> dropped, epoch |-> U(w).te])
                   ELSE w
             left == Unproven(U(w), c.awaiting) \ (IF revoke THEN {} ELSE {dropped})
  <1>0. WorldR(w1, b) /\ w1.d.cont = c /\ U(w1) = U(w) /\ w1.d.active = w.d.active
    BY AskR
  <1>a. CASE ~w.d.active \/ c.k # "claims" \/ c.ticket # 0 \/ c.awaiting = {}
    BY <1>a DEF ResolveStops
  <1>b. CASE w.d.active /\ c.k = "claims" /\ c.ticket = 0 /\ c.awaiting # {}
    <2>1. /\ c.finish.k = "rollback" =>
               /\ EpochOn(w.d) /\ c.stopped = TL(U(w)) /\ Unproven(U(w), c.stopped) \subseteq c.awaiting
               /\ U(w).trelaunchDue = {} /\ U(w).back
          /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
      BY <1>b DEF WorldR, RollD, Preparing
    <2>2. c.finish.k = "rollback" => Unproven(U(w), c.stopped) \subseteq left
      BY <2>1 DEF Unproven
    <2>3. FinishOK(c.finish) /\ c.finish.k \in FinishKinds
      BY <1>b, WorldFactsR
    <2>4. WorldR([w1 EXCEPT !.d.cont.awaiting = left], b)
      BY <1>0, <1>b, <2>2, AwaitingR
    <2>5. left = {} => WorldR(BeginClaims(SetCont(w1, NoCont), c.steps, c.finish, c.stopped), b)
      <3> SUFFICES ASSUME left = {} PROVE WorldR(BeginClaims(SetCont(w1, NoCont), c.steps, c.finish, c.stopped), b)
        OBVIOUS
      <3>1. WorldR(SetCont(w1, NoCont), b) /\ U(SetCont(w1, NoCont)) = U(w)
            /\ SetCont(w1, NoCont).d.active = w.d.active
        BY <1>0, SetContR, ContKinds, NoContOK
      <3>2. c.finish.k = "rollback" => Unproven(U(w), c.stopped) = {}
        BY <2>2
      <3>3. ~Preparing(SetCont(w1, NoCont).d)
        BY ContKinds DEF SetCont
      <3> QED
        BY <2>1, <2>3, <3>1, <3>2, <3>3, BeginClaimsR DEF EpochOn
    <2> QED
      BY <1>b, <2>4, <2>5 DEF ResolveStops
  <1> QED
    BY <1>a, <1>b

LEMMA PreviousServesR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, ~GenOn(w.d)
  PROVE  /\ WorldR(PreviousServes(w, i), b) /\ PreviousServes(w, i).d.active = w.d.active
         /\ PreviousServes(w, i).d.cont = w.d.cont /\ U(PreviousServes(w, i)).nodes = U(w).nodes
         /\ U(PreviousServes(w, i)).phase = U(w).phase /\ U(PreviousServes(w, i)).back = U(w).back
         /\ U(PreviousServes(w, i)).form = U(w).form /\ U(PreviousServes(w, i)).program = U(w).program
  <1> DEFINE u == U(w)
             e == u.nodes[i].epoch
             w1 == IF (~\E j \in u.acked : u.nodes[j].epoch = e) /\ u.form = "epoch" THEN Route(w, e, Whole) ELSE w
  <1>1. WorldR(w1, b) /\ w1.d = w.d
    BY RouteR
  <1>2. ~GenOn(w1.d) /\ U(w1) = u
    BY <1>1 DEF U
  <1>3. WorldR(SetU(w1, "acked", u.acked \cup {i}), b) /\ SetU(w1, "acked", u.acked \cup {i}).d.active = w.d.active
        /\ SetU(w1, "acked", u.acked \cup {i}).d.cont = w.d.cont
        /\ U(SetU(w1, "acked", u.acked \cup {i})) = [u EXCEPT !.acked = u.acked \cup {i}]
    BY <1>1, <1>2, SetUAckedR
  <1> HIDE DEF w1
  <1> QED
    BY <1>3 DEF PreviousServes, w1, U

LEMMA SwitchEachR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, b.active /\ b.u.phase = "preparing",
         ~(GenOn(w.d) /\ U(w).phase = "switching" /\ U(w).back), ~(GenOn(w.d) /\ U(w).phase = "rolled_back"),
         NEW ns, IsSeq(ns), \A i \in 1..Len(ns) : ns[i].launch \in NL(b.u)
  PROVE  WorldR(SwitchEach(w, ns), b) /\ SwitchEach(w, ns).d = w.d
  <1> DEFINE Op(x, n) == SwitchCmd(x, n, n.gen)
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. \A acc : \A i \in 1..Len(ns) : FoldP(acc) => FoldP(Op(acc, ns[i]))
    BY SwitchCmdR DEF FoldP, U
  <1>2. FoldP(Fold(ns, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF SwitchEach, FoldP

LEMMA CommitEachR ==
  ASSUME NEW b, NEW w, WorldR(w, b), Decided(w.d), NEW ns, IsSeq(ns)
  PROVE  WorldR(CommitEach(w, ns), b) /\ CommitEach(w, ns).d = w.d
  <1> DEFINE Op(x, n) == Cmd(x, n, "commit")
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. \A acc : \A i \in 1..Len(ns) : FoldP(acc) => FoldP(Op(acc, ns[i]))
    BY CmdCommitR DEF FoldP
  <1>2. FoldP(Fold(ns, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF CommitEach, FoldP

LEMMA PromoteTargetsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ts, IsSeq(ts)
  PROVE  WorldR(PromoteTargets(w, ts), b) /\ PromoteTargets(w, ts).d = w.d
  <1> DEFINE Op(x, t) == PromoteCmd(x, t, U(x).recompute, GrowsAcross(U(x), t))
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. \A acc : \A i \in 1..Len(ts) : FoldP(acc) => FoldP(Op(acc, ts[i]))
    BY PromoteCmdR DEF FoldP
  <1>2. FoldP(Fold(ts, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(ts), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PromoteTargets, FoldP

(* A prepare names the update in flight, as every generation command does. *)
LEMMA PrepareCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW node
  PROVE  WorldR(PrepareCmd(w, node), b) /\ PrepareCmd(w, node).d = w.d
  <1>1. [k |-> "prepare", to |-> node.launch, n |-> U(w).n, g |-> U(w).n + 1].k \in GenCmd \ {"switch", "commit"}
        /\ [k |-> "prepare", to |-> node.launch, n |-> U(w).n, g |-> U(w).n + 1].n = U(w).n
    BY DEF GenCmd
  <1> QED
    BY <1>1, TaggedOutR DEF PrepareCmd

LEMMA PrepareEachR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW ns, IsSeq(ns)
  PROVE  WorldR(PrepareEach(w, ns), b) /\ PrepareEach(w, ns).d = w.d
  <1> DEFINE Op(x, n) == PrepareCmd(x, n)
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. \A acc : \A i \in 1..Len(ns) : FoldP(acc) => FoldP(Op(acc, ns[i]))
    BY PrepareCmdR DEF FoldP
  <1>2. FoldP(Fold(ns, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(ns), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PrepareEach, FoldP

LEMMA PublishHostsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW hosts, IsSeq(hosts), NEW epoch
  PROVE  /\ WorldR(PublishHosts(w, hosts, epoch), b) /\ U(PublishHosts(w, hosts, epoch)) = U(w)
         /\ PublishHosts(w, hosts, epoch).d.active = w.d.active /\ PublishHosts(w, hosts, epoch).d.cont = w.d.cont
  <1> DEFINE Op(x, h) == Ask(x, [k |-> "publish", ticket |-> Ticket(x), host |-> h, epoch |-> epoch])
             FoldP(x) == WorldR(x, b) /\ U(x) = U(w) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont
  <1>1. \A acc : \A i \in 1..Len(hosts) : FoldP(acc) => FoldP(Op(acc, hosts[i]))
    BY AskR DEF FoldP
  <1>2. FoldP(Fold(hosts, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(hosts), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF PublishHosts, FoldP

(* `Switch`: from a preparation, every engine switches or every target is   *)
(* promoted.                                                                *)

LEMMA SwitchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "preparing", w.d.cont.k = "none",
         U(w).form \in {"generation", "epoch"}
  PROVE  WorldR(Switch(w), b)
  <1> DEFINE w0 == Enter(w, "switching")
             w1 == SetU(w0, "switchBegan", TRUE)
  <1>0. b.active /\ b.u.phase = "preparing" /\ ~U(w).back
    BY DEF WorldR, RollRel, RollD
  <1>1. WorldR(w0, b) /\ w0.d.active /\ U(w0).nodes = U(w).nodes /\ U(w0).phase = "switching" /\ ~U(w0).back
    BY <1>0, EnterR
  <1>2. WorldR(w1, b) /\ w1.d.active /\ U(w1).nodes = U(w).nodes /\ U(w1).phase = "switching" /\ ~U(w1).back
        /\ U(w1).form = U(w).form /\ U(w1).targets = U(w).targets
    BY <1>1, SetUR DEF UFields, SeqUFields, TrackedU, SetU, U
  <1>3. U(w).form = "generation" => \A i \in 1..Len(U(w).nodes) : U(w).nodes[i].launch \in NL(b.u)
    <2> SUFFICES ASSUME U(w).form = "generation" PROVE \A i \in 1..Len(U(w).nodes) : U(w).nodes[i].launch \in NL(b.u)
      OBVIOUS
    <2>1. b.u.form = "generation" /\ DOMAIN U(w).nodes = DOMAIN b.u.nodes
          /\ \A i \in DOMAIN b.u.nodes : U(w).nodes[i].launch = b.u.nodes[i].launch
      BY <1>0 DEF WorldR, RollRel
    <2>2. IsSeq(U(w).nodes) /\ DOMAIN U(w).nodes = 1..Len(U(w).nodes)
      BY WorldFactsR, IsSeqLen
    <2> QED
      BY <2>1, <2>2 DEF NL
  <1>4. IsSeq(U(w).nodes) /\ IsSeq(U(w).targets)
    BY WorldFactsR
  <1> HIDE DEF w0, w1
  <1> QED
    BY <1>0, <1>2, <1>3, <1>4, SwitchEachR, PromoteTargetsR DEF Switch, w0, w1

(* `Committed`: the decision is recorded, then the commands or the claims  *)
(* that release the kept side go out.                                       *)

LEMMA CommittedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "trial", w.d.cont.k = "none",
         U(w).trelaunchDue = {}
  PROVE  WorldR(Committed(w), b)
  <1> DEFINE u == U(w)
             hosts == Sorted(Hosts(u))
  <1>1. IsSeq(u.nodes) /\ IsSeq(u.targets)
    BY WorldFactsR
  <1>2. IsSeq(hosts)
    BY <1>1, HostsFinite, SortedSeq
  <1>3. IsSeq(PreviousRecords(w))
    BY PreviousRecordsSeqR
  <1>4. WorldR(Settle(CommitEach(Enter(OnRecords(w, PreviousRecords(w), "committed"), "committed"), u.nodes)), b)
    <2> DEFINE w0 == OnRecords(w, PreviousRecords(w), "committed")
               w1 == Enter(w0, "committed")
    <2>1. WorldR(w0, b) /\ U(w0) = u /\ w0.d.active /\ w0.d.cont = w.d.cont
      BY <1>3, OnRecordsR
    <2>2. WorldR(w1, b) /\ w1.d.active /\ U(w1).phase = "committed"
      BY <2>1, EnterR DEF ContKinds, Preparing
    <2>3. Decided(w1.d)
      BY <2>2 DEF Decided, U
    <2> HIDE DEF w0, w1
    <2> QED
      BY <1>1, <2>2, <2>3, CommitEachR, SettleR DEF w1
  <1> DEFINE w1 == Enter(SetRec(w, u.te, "status", "serving"), "committed")
             w2 == StopAll(PublishHosts(w1, hosts, u.te), u.nodes)
             f == [NoFinish EXCEPT !.k = "commit", !.growHosts = NodeHosts(u.nodes), !.engines = u.targets]
  <1>5. WorldR(w2, b)
    <2>1. WorldR(SetRec(w, u.te, "status", "serving"), b) /\ U(SetRec(w, u.te, "status", "serving")) = u
          /\ SetRec(w, u.te, "status", "serving").d.active /\ SetRec(w, u.te, "status", "serving").d.cont = w.d.cont
      BY SetRecR
    <2>2. WorldR(w1, b)
      BY <2>1, EnterR DEF Preparing
    <2> QED
      BY <1>1, <1>2, <2>2, PublishHostsR, StopAllR
  <1>6. FinishOK(f) /\ f.k = "commit"
    BY <1>1, NoFinishOK DEF FinishOK, FFields, NoFinish
  <1>7. \A steps, stopped : WorldR(StartClaims(w2, steps, f, stopped), b)
    BY <1>5, <1>6, StartClaimsR DEF FinishKinds
  <1> HIDE DEF w2, f
  <1> QED
    BY <1>4, <1>7 DEF Committed, w2, f, w1, hosts, u

LEMMA DrainNodesR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(DrainNodes(w), b) /\ DrainNodes(w).d = w.d
  <1> DEFINE Op(x, i) == IF i \in U(x).drained THEN x
                         ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch, DrainsAcross(U(x), U(x).nodes[i]))
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. Len(U(w).nodes) \in Nat
    BY WorldFactsR, IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(U(w).nodes) : FoldP(acc) => FoldP(Op(acc, i))
    BY DrainCmdR DEF FoldP
  <1>3. FoldP(FoldRange(Len(U(w).nodes), w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF DrainNodes, FoldP

LEMMA DrainTargetsR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(DrainTargets(w), b) /\ DrainTargets(w).d = w.d
  <1> DEFINE Op(x, j) == IF j \in U(x).tleft THEN x
                         ELSE DrainCmd(x, U(x).targets[j], U(x).te, GrowsAcross(U(x), U(x).targets[j]))
             FoldP(x) == WorldR(x, b) /\ x.d = w.d
  <1>1. Len(U(w).targets) \in Nat
    BY WorldFactsR, IsSeqLen
  <1>2. \A acc : \A i \in 1..Len(U(w).targets) : FoldP(acc) => FoldP(Op(acc, i))
    BY DrainCmdR DEF FoldP
  <1>3. FoldP(FoldRange(Len(U(w).targets), w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF DrainTargets, FoldP

LEMMA ProgressRollbackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "switching", U(w).back
  PROVE  WorldR(ProgressRollback(w), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
  <1>1. ~Preparing(w.d)
    BY DEF WorldR, RollD
  <1>2. IsSeq(PreviousRecords(w)) /\ IsSeq(u.targets)
    BY PreviousRecordsSeqR, WorldFactsR
  <1>3. u.acked = DOMAIN u.nodes /\ u.form # "epoch" =>
          WorldR(Settle(Enter(IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w,
                              "rolled_back")), b)
    <2> SUFFICES ASSUME u.acked = DOMAIN u.nodes, u.form # "epoch"
                 PROVE  WorldR(Settle(Enter(IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back")
                                            ELSE w, "rolled_back")), b)
      OBVIOUS
    <2> DEFINE w0 == IF u.trialBegan THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w
    <2>1. GenOn(w.d) => \A i \in DOMAIN u.nodes : SafeOut(u.nodes[i].launch, w.out)
      BY DEF WorldR, RollD
    <2>2. WorldR(w0, b) /\ U(w0) = u /\ w0.d.active = w.d.active /\ w0.d.cont = w.d.cont /\ w0.out = w.out
      BY <1>2, OnRecordsR
    <2>3. ~EpochOn(w0.d) /\ (GenOn(w0.d) <=> GenOn(w.d))
      BY <2>2 DEF EpochOn, GenOn, U
    <2>3a. U(w0).trelaunchDue = {} /\ ~Preparing(w0.d)
      BY <1>1, <2>2, DueEmptyR DEF Preparing
    <2>4. WorldR(Enter(w0, "rolled_back"), b)
      BY <1>1, <2>1, <2>2, <2>3, <2>3a, EnterR
    <2> HIDE DEF w0
    <2> QED
      BY <2>4, SettleR DEF w0
  <1>4. u.form = "epoch" =>
          WorldR(LET w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
                 IN IF U(w1).tleft # DOMAIN u.targets \/ U(w1).trelaunchDue # {}
                    THEN (IF "EarlyRolledBack" \in Hazards THEN Settle(Enter(w1, "rolled_back")) ELSE w1)
                    ELSE LET retire == U(w1).retire \cup {u.te}
                             w2 == StopAll(SetU(w1, "retire", {}), u.targets)
                         IN StartClaims(w2, RetireSteps(w2, retire),
                                        [NoFinish EXCEPT !.k = "rollback", !.growHosts = NodeHosts(u.targets)],
                                        {u.targets[j].launch : j \in DOMAIN u.targets}), b)
    <2> SUFFICES ASSUME u.form = "epoch"
                 PROVE  WorldR(LET w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
                               IN IF U(w1).tleft # DOMAIN u.targets \/ U(w1).trelaunchDue # {}
                                  THEN (IF "EarlyRolledBack" \in Hazards THEN Settle(Enter(w1, "rolled_back"))
                                        ELSE w1)
                                  ELSE LET retire == U(w1).retire \cup {u.te}
                                           w2 == StopAll(SetU(w1, "retire", {}), u.targets)
                                       IN StartClaims(w2, RetireSteps(w2, retire),
                                                      [NoFinish EXCEPT !.k = "rollback",
                                                                       !.growHosts = NodeHosts(u.targets)],
                                                      {u.targets[j].launch : j \in DOMAIN u.targets}), b)
      OBVIOUS
    <2> DEFINE w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
    <2>1. WorldR(w1, b) /\ U(w1).targets = u.targets /\ w1.d.active /\ U(w1).form = "epoch"
          /\ w1.d.cont = w.d.cont /\ U(w1).back /\ U(w1).trelaunchDue = u.trelaunchDue
      BY SetUR, DrainTargetsR DEF UFields, SeqUFields, TrackedU, SetU, U
    <2> DEFINE w2 == StopAll(SetU(w1, "retire", {}), u.targets)
               f == [NoFinish EXCEPT !.k = "rollback", !.growHosts = NodeHosts(u.targets)]
    <2>2. WorldR(w2, b) /\ U(w2).targets = u.targets /\ w2.d.active /\ U(w2).form = "epoch"
          /\ w2.d.cont = w.d.cont /\ U(w2).back /\ U(w2).trelaunchDue = u.trelaunchDue
      BY <1>2, <2>1, SetUR, StopAllR DEF UFields, SeqUFields, TrackedU, SetU, U
    <2>3. FinishOK(f) /\ f.k = "rollback"
      BY NoFinishOK DEF FinishOK, FFields, NoFinish
    <2>4. u.trelaunchDue = {} =>
            \A steps : WorldR(StartClaims(w2, steps, f, {u.targets[j].launch : j \in DOMAIN u.targets}), b)
      <3>1. u.trelaunchDue = {} =>
              /\ EpochOn(w2.d) /\ {u.targets[j].launch : j \in DOMAIN u.targets} = TL(U(w2))
              /\ ~Preparing(w2.d) /\ U(w2).trelaunchDue = {} /\ U(w2).back
        BY <1>1, <2>2 DEF EpochOn, TL, U, Preparing
      <3> QED
        BY <2>2, <2>3, <3>1, StartClaimsR DEF FinishKinds
    <2> HIDE DEF w1, w2, f
    <2> QED
      BY <1>0, <2>1, <2>4 DEF w2, f
  <1> QED
    BY <1>0, <1>3, <1>4 DEF ProgressRollback

(* `RollBack`: the failed engine is safe when it counts.                    *)

LEMMA RollBackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW failed,
         w.d.active => U(w).phase \in {"switching", "trial"},
         GenOn(w.d) /\ failed # 0 =>
            failed \in DOMAIN U(w).nodes /\ SafeOut(U(w).nodes[failed].launch, w.out)
  PROVE  WorldR(RollBack(w, failed), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>a. CASE ~w.d.active \/ (U(w).phase = "switching" /\ U(w).back)
    BY <1>a DEF RollBack
  <1>b. CASE w.d.active /\ ~(U(w).phase = "switching" /\ U(w).back) /\ U(w).program.on /\ U(w).phase = "switching"
             /\ U(w).form # "epoch"
    BY <1>b, ProgramRollBackR, WorldFactsR, IsSeqEmpty DEF RollBack
  <1>c. CASE w.d.active /\ ~(U(w).phase = "switching" /\ U(w).back)
             /\ ~(U(w).program.on /\ U(w).phase = "switching" /\ U(w).form # "epoch")
    <2>0. U(w).phase \notin {"preparing", "abandoned"}
      BY <1>c
    <2> DEFINE w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
               u == U(w1)
    <2>1. /\ WorldR(w1, b) /\ w1.d.active /\ w1.d.cont = w.d.cont /\ w1.out = w.out
          /\ u.nodes = U(w).nodes /\ u.targets = U(w).targets /\ u.acked = {} /\ u.phase = "switching" /\ u.back
          /\ u.form = U(w).form /\ u.program = U(w).program
      BY <1>c, <2>0, BackEnterR
    <2>2. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ Len(u.nodes) \in Nat
      BY <2>1, WorldFactsR, IsSeqLen
    <2> DEFINE GOp(x, i) == IF i = failed THEN SetU(x, "acked", U(x).acked \cup {i})
                            ELSE Cmd(x, u.nodes[i], "rollback")
               GP(x) == /\ WorldR(x, b) /\ x.d.active /\ U(x).nodes = u.nodes /\ U(x).phase = "switching"
                        /\ U(x).back /\ U(x).form = u.form /\ U(x).program = u.program
                        /\ x.d.cont = w.d.cont
                        /\ (GenOn(w.d) /\ failed # 0 =>
                               SafeOut(U(w).nodes[failed].launch, x.out))
                        /\ U(x).acked \subseteq {failed}
    <2>3. u.form # "epoch" => WorldR(ProgressRollback(FoldRange(Len(u.nodes), w1, GOp)), b)
      <3> SUFFICES ASSUME u.form # "epoch" PROVE WorldR(ProgressRollback(FoldRange(Len(u.nodes), w1, GOp)), b)
        OBVIOUS
      <3>1. GP(w1)
        BY <1>c, <2>1 DEF GP
      <3>2. \A acc : \A i \in 1..Len(u.nodes) : GP(acc) => GP(GOp(acc, i))
        <4> SUFFICES ASSUME NEW acc, NEW i \in 1..Len(u.nodes), GP(acc) PROVE GP(GOp(acc, i))
          OBVIOUS
        <4>1. CASE i = failed
          <5>1. GenOn(acc.d) /\ U(acc).phase = "switching" /\ U(acc).back =>
                  \A k \in U(acc).acked \cup {i} : k \in DOMAIN U(acc).nodes /\ SafeOut(U(acc).nodes[k].launch, acc.out)
            BY <1>c, <2>1, <2>2, <4>1 DEF GP, GenOn, U
          <5> QED
            BY <4>1, <5>1, SetUAckedR DEF GP, U
        <4>2. CASE i # failed
          <5>1. WorldR(Cmd(acc, u.nodes[i], "rollback"), b) /\ Cmd(acc, u.nodes[i], "rollback").d = acc.d
            BY CmdR DEF GP
          <5>2. \A l : SafeOut(l, acc.out) => SafeOut(l, Cmd(acc, u.nodes[i], "rollback").out)
            BY WorldFactsR, IsSeqLen, IsSeqAppend DEF GP, Cmd, Send, SafeOut
          <5> QED
            BY <4>2, <5>1, <5>2 DEF GP, U
        <4> QED
          BY <4>1, <4>2
      <3>3. GP(FoldRange(Len(u.nodes), w1, GOp))
        <4> HIDE DEF GOp, GP, w1, u
        <4> QED
          BY ONLY <2>2, <3>1, <3>2, FoldRangeInv, IsaM("blast")
      <3>4. LET x == FoldRange(Len(u.nodes), w1, GOp)
            IN WorldR(x, b) /\ x.d.active /\ U(x).phase = "switching" /\ U(x).back
        BY <3>3 DEF GP
      <3> QED
        BY <3>4, ProgressRollbackR
    <2>4. u.form = "epoch" =>
            WorldR(LET w2 == SetRec(w1, u.te, "status", "released")
                       w3 == IF failed # 0 /\ failed \notin u.tleft
                             THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                             ELSE w2
                       p == FoldRange(Len(u.nodes), [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>],
                                      LAMBDA st, i :
                                        IF u.prevStopped \/ i \in u.prevExited
                                        THEN IF i \in U(st.w).relaunchDue THEN st
                                             ELSE [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i}),
                                                             !.relaunch = Append(@, i)]
                                        ELSE IF ~u.draining THEN [st EXCEPT !.still = Append(@, i)]
                                        ELSE IF i \in u.drained THEN [st EXCEPT !.promote = Append(@, i)]
                                        ELSE st)
                       w4 == Fold(p.relaunch, p.w, LAMBDA x, i :
                                    Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch]))
                       w5 == Fold(p.promote, w4, LAMBDA x, i : PromotePrevious(x, i))
                       w6 == Fold(p.still, w5, LAMBDA x, i : PreviousServes(x, i))
                       w7 == IF "RetireEarly" \in Hazards
                             THEN Fold(RetireSteps(w6, {u.te}), w6, LAMBDA x, s : ClaimAsk(x, s))
                             ELSE w6
                   IN ProgressRollback(w7), b)
      <3> HAVE u.form = "epoch"
      <3> DEFINE w2 == SetRec(w1, u.te, "status", "released")
                 w3 == IF failed # 0 /\ failed \notin u.tleft
                       THEN Stop(SetU(w2, "tleft", u.tleft \cup {failed}), u.targets[failed].launch)
                       ELSE w2
                 EOp(st, i) ==
                   IF u.prevStopped \/ i \in u.prevExited
                   THEN IF i \in U(st.w).relaunchDue THEN st
                        ELSE [st EXCEPT !.w = SetU(@, "relaunchDue", U(@).relaunchDue \cup {i}),
                                        !.relaunch = Append(@, i)]
                   ELSE IF ~u.draining THEN [st EXCEPT !.still = Append(@, i)]
                   ELSE IF i \in u.drained THEN [st EXCEPT !.promote = Append(@, i)]
                   ELSE st
                 Keep(x) == /\ WorldR(x, b) /\ x.d.active /\ U(x).phase = "switching" /\ U(x).back
                            /\ U(x).form = "epoch"
                 SP(st) == /\ DOMAIN st = {"w", "relaunch", "promote", "still"}
                           /\ Keep(st.w) /\ IsSeq(st.relaunch) /\ IsSeq(st.promote) /\ IsSeq(st.still)
                 p0 == [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>]
                 p == FoldRange(Len(u.nodes), p0, EOp)
                 ROp(x, i) == Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch])
                 POp(x, i) == PromotePrevious(x, i)
                 SOp(x, i) == PreviousServes(x, i)
      <3>1. Keep(w3)
        BY <2>1, SetRecR, SetUR, StopR DEF Keep, UFields, SeqUFields, TrackedU, SetU, U
      <3>2. SP(p0)
        BY <3>1, IsSeqEmpty DEF SP
      <3>3. \A st : \A i \in 1..Len(u.nodes) : SP(st) => SP(EOp(st, i))
        BY SetUR, IsSeqAppend DEF SP, Keep, UFields, SeqUFields, TrackedU, SetU, U
      <3>4. SP(p)
        <4> HIDE DEF SP, EOp, p0, w3, w2, Keep
        <4> QED
          BY ONLY <2>2, <3>2, <3>3, FoldRangeInv, IsaM("blast")
      <3>5. Keep(Fold(p.relaunch, p.w, ROp))
        <4>1. \A acc : \A i \in 1..Len(p.relaunch) : Keep(acc) => Keep(ROp(acc, p.relaunch[i]))
          BY AskR DEF Keep, U
        <4>2. Keep(p.w) /\ IsSeq(p.relaunch)
          BY <3>4 DEF SP
        <4> HIDE DEF ROp, p, SP, EOp, p0, w3, w2, Keep
        <4> QED
          BY ONLY <4>1, <4>2, FoldInv, IsaM("blast")
      <3>6. Keep(Fold(p.promote, Fold(p.relaunch, p.w, ROp), POp))
        <4>1. \A acc : \A i \in 1..Len(p.promote) : Keep(acc) => Keep(POp(acc, p.promote[i]))
          BY PromoteCmdR DEF Keep, PromotePrevious, U
        <4>2. IsSeq(p.promote)
          BY <3>4 DEF SP
        <4> HIDE DEF POp, ROp, p, SP, EOp, p0, w3, w2, Keep
        <4> QED
          BY ONLY <3>5, <4>1, <4>2, FoldInv, IsaM("blast")
      <3>7. Keep(Fold(p.still, Fold(p.promote, Fold(p.relaunch, p.w, ROp), POp), SOp))
        <4>1. \A acc : \A i \in 1..Len(p.still) : Keep(acc) => Keep(SOp(acc, p.still[i]))
          BY PreviousServesR DEF Keep, GenOn
        <4>2. IsSeq(p.still)
          BY <3>4 DEF SP
        <4> HIDE DEF SOp, POp, ROp, p, SP, EOp, p0, w3, w2, Keep
        <4> QED
          BY ONLY <3>6, <4>1, <4>2, FoldInv, IsaM("blast")
      <3>8. WorldR(ProgressRollback(Fold(p.still, Fold(p.promote, Fold(p.relaunch, p.w, ROp), POp), SOp)), b)
        <4> HIDE DEF SOp, POp, ROp, p, SP, EOp, p0, w3, w2
        <4> QED
          BY <3>7, ProgressRollbackR DEF Keep
      <3> HIDE DEF SOp, POp, ROp, p, SP, EOp, p0, w3, w2, Keep
      <3> QED
        BY <1>0, <3>8 DEF SOp, POp, ROp, p, EOp, p0, w3, w2
    <2> QED
      BY <1>0, <2>3, <2>4 DEF RollBack
  <1> QED
    BY <1>a, <1>b, <1>c

LEMMA ProgressTrialR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "trial", w.d.cont.k = "none"
  PROVE  WorldR(ProgressTrial(w), b)
  <1> DEFINE u == U(w)
             w1 == IF ~u.draining /\ ~Part(u) THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             u1 == U(w1)
             drained == u1.draining /\ u1.drained = DOMAIN u1.nodes
             stops == drained /\ ~u1.prevStopped /\ u1.keeps # "parked"
             w2 == IF stops THEN StopAll(SetU(w1, "prevStopped", TRUE), u1.nodes) ELSE w1
             w3 == SetU(w2, "commitAsked", FALSE)
  <1>a. {"draining", "prevStopped", "commitAsked"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. WorldR(w1, b) /\ w1.d.active /\ w1.d.cont.k = "none" /\ u1.phase = "trial"
        /\ u1.trelaunchDue = u.trelaunchDue
    BY <1>a, SetUR, DrainNodesR DEF SetU, U
  <1>2. IsSeq(u1.nodes)
    BY <1>1, WorldFactsR
  <1>3. WorldR(w2, b) /\ w2.d.active /\ w2.d.cont.k = "none" /\ U(w2).phase = "trial"
        /\ U(w2).trelaunchDue = u1.trelaunchDue
    <2>1. WorldR(SetU(w1, "prevStopped", TRUE), b) /\ SetU(w1, "prevStopped", TRUE).d.active
          /\ SetU(w1, "prevStopped", TRUE).d.cont.k = "none" /\ U(SetU(w1, "prevStopped", TRUE)).phase = "trial"
          /\ U(SetU(w1, "prevStopped", TRUE)).trelaunchDue = u1.trelaunchDue
      BY <1>a, <1>1, SetUR DEF SetU, U
    <2> QED
      BY <1>1, <1>2, <2>1, StopAllR
  <1>4. WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
        /\ U(w3).trelaunchDue = u1.trelaunchDue
    BY <1>a, <1>3, SetUR DEF SetU, U
  <1>5. u1.trelaunchDue = {} => WorldR(Committed(w3), b)
    BY <1>4, CommittedR
  <1> HIDE DEF w1, u1, drained, stops, w2, w3
  <1> QED
    BY <1>3, <1>5 DEF ProgressTrial, w1, u1, drained, stops, w2, w3

(* `commit_trial`: an epoch update makes its share whole first.              *)
LEMMA CommitTrialR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "trial", w.d.cont.k = "none"
  PROVE  WorldR(CommitTrial(w), b)
  <1> DEFINE u == U(w)
             w1 == SetU(w, "share", Whole)
             w2 == Route(w1, u.te, Whole)
             w3 == SetU(w2, "commitAsked", TRUE)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>a. {"share", "commitAsked"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. u.form # "epoch" => WorldR(Committed(w), b)
    BY DueEmptyR, CommittedR
  <1>2. WorldR(w1, b) /\ w1.d.active /\ w1.d.cont.k = "none" /\ U(w1).phase = "trial"
    BY <1>a, SetUR DEF SetU, U
  <1>3. WorldR(w2, b) /\ w2.d = w1.d
    BY <1>2, RouteR
  <1>4. WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
    BY <1>a, <1>2, <1>3, SetUR DEF SetU, U
  <1>5. WorldR(SetU(w, "commitAsked", TRUE), b) /\ SetU(w, "commitAsked", TRUE).d.active
        /\ SetU(w, "commitAsked", TRUE).d.cont.k = "none" /\ U(SetU(w, "commitAsked", TRUE)).phase = "trial"
    BY <1>a, SetUR DEF SetU, U
  <1>6. WorldR(ProgressTrial(w3), b) /\ WorldR(ProgressTrial(SetU(w, "commitAsked", TRUE)), b)
    BY <1>4, <1>5, ProgressTrialR
  <1> HIDE DEF w1, w2, w3
  <1> QED
    BY <1>0, <1>1, <1>6 DEF CommitTrial, w1, w2, w3

LEMMA ProgressSwitchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "switching", ~U(w).back, w.d.cont.k = "none"
  PROVE  WorldR(ProgressSwitch(w), b)
  <1> DEFINE u == U(w)
             w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
                   THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
  <1>1. WorldR(w1, b) /\ w1.d.active /\ w1.d.cont = w.d.cont /\ U(w1).phase = "switching" /\ ~U(w1).back
        /\ U(w1).nodes = u.nodes /\ U(w1).form = u.form
    BY SetUR, DrainNodesR DEF UFields, SeqUFields, TrackedU, SetU, U
  <1>2. IsSeq(PreviousRecords(w1))
    BY <1>1, PreviousRecordsSeqR
  <1>3. \A stops : \A asked : \A w2 :
          WorldR(w2, b) /\ w2.d.active /\ w2.d.cont.k = "none" /\ U(w2).phase = "switching" /\ ~U(w2).back =>
            LET w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.prevStopped = @ \/ stops,
                                       !.d.u.rollbackAsked = FALSE,
                                       !.d.u.commitAsked = IF asked THEN @ ELSE FALSE], "trial")
            IN /\ WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
               /\ U(w3).nodes = U(w2).nodes
    <2> SUFFICES ASSUME NEW stops, NEW asked, NEW w2, WorldR(w2, b), w2.d.active, w2.d.cont.k = "none",
                        U(w2).phase = "switching", ~U(w2).back
                 PROVE  LET w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.prevStopped = @ \/ stops,
                                                   !.d.u.rollbackAsked = FALSE,
                                                   !.d.u.commitAsked = IF asked THEN @ ELSE FALSE], "trial")
                        IN /\ WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
                           /\ U(w3).nodes = U(w2).nodes
      OBVIOUS
    <2> DEFINE x == [w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.prevStopped = @ \/ stops,
                               !.d.u.rollbackAsked = FALSE, !.d.u.commitAsked = IF asked THEN @ ELSE FALSE]
    <2>1. WorldOK(x)
      BY DEF WorldR, WorldOK, DaemonOK, UpdateOK, DFields, UFields
    <2>2. WorldR(x, b) /\ x.d.active /\ x.d.cont = w2.d.cont /\ U(x).phase = "switching" /\ U(x).nodes = U(w2).nodes
      <3>1. \A f \in TrackedU : U(x)[f] = U(w2)[f]
        BY DEF TrackedU, U, WorldR, WorldOK, DaemonOK, UpdateOK, DFields, UFields
      <3> QED
        BY <2>1, <3>1, FrameR DEF U, WorldR, WorldOK, DaemonOK, UpdateOK, DFields, UFields
    <2> QED
      BY <2>2, EnterR DEF U, Preparing
  <1>4. \A w3 : WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial" =>
                  /\ WorldR(RollBack(w3, 0), b)
                  /\ WorldR(StopAll(w3, U(w3).nodes), b) /\ StopAll(w3, U(w3).nodes).d.active
                  /\ StopAll(w3, U(w3).nodes).d.cont.k = "none" /\ U(StopAll(w3, U(w3).nodes)).phase = "trial"
                  /\ WorldR(CommitTrial(w3), b) /\ WorldR(CommitTrial(StopAll(w3, U(w3).nodes)), b)
    <2> SUFFICES ASSUME NEW w3, WorldR(w3, b), w3.d.active, w3.d.cont.k = "none", U(w3).phase = "trial"
                 PROVE  /\ WorldR(RollBack(w3, 0), b)
                        /\ WorldR(StopAll(w3, U(w3).nodes), b) /\ StopAll(w3, U(w3).nodes).d.active
                        /\ StopAll(w3, U(w3).nodes).d.cont.k = "none" /\ U(StopAll(w3, U(w3).nodes)).phase = "trial"
                        /\ WorldR(CommitTrial(w3), b) /\ WorldR(CommitTrial(StopAll(w3, U(w3).nodes)), b)
      OBVIOUS
    <2>1. WorldR(StopAll(w3, U(w3).nodes), b) /\ U(StopAll(w3, U(w3).nodes)) = U(w3)
          /\ StopAll(w3, U(w3).nodes).d.active = w3.d.active /\ StopAll(w3, U(w3).nodes).d.cont = w3.d.cont
      BY StopAllR, WorldFactsR
    <2> QED
      BY <2>1, RollBackR, CommitTrialR
  <1>5. WorldR(OnRecords(w1, PreviousRecords(w1), "switched"), b) /\ WorldR(SetRec(w1, u.te, "status", "trial"), b)
        /\ OnRecords(w1, PreviousRecords(w1), "switched").d.active /\ SetRec(w1, u.te, "status", "trial").d.active
        /\ OnRecords(w1, PreviousRecords(w1), "switched").d.cont.k = "none"
        /\ SetRec(w1, u.te, "status", "trial").d.cont.k = "none"
        /\ U(OnRecords(w1, PreviousRecords(w1), "switched")) = U(w1) /\ U(SetRec(w1, u.te, "status", "trial")) = U(w1)
    BY <1>1, <1>2, OnRecordsR, SetRecR
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF ProgressSwitch, w1

LEMMA ProgressR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(Progress(w), b)
  <1> DEFINE u == U(w)
  <1>1. CASE w.d.cont.k # "none" \/ ~w.d.active \/ u.program.on
    BY <1>1 DEF Progress
  <1>2. CASE w.d.cont.k = "none" /\ w.d.active /\ ~u.program.on
    <2>1. u.phase = "preparing" /\ Prepared(u) => WorldR(Switch(w), b)
      BY <1>2, SwitchR DEF Prepared
    <2>2. u.phase = "switching" /\ ~u.back => WorldR(ProgressSwitch(w), b)
      BY <1>2, ProgressSwitchR
    <2>3. u.phase = "switching" /\ u.back => WorldR(ProgressRollback(w), b)
      BY <1>2, ProgressRollbackR
    <2>4. u.phase = "trial" /\ u.form = "epoch" => WorldR(ProgressTrial(w), b)
      BY <1>2, ProgressTrialR
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3, <2>4 DEF Progress
  <1> QED
    BY <1>1, <1>2

LEMMA GenerationReportR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW r,
         r.k = "prepared" /\ r.n = U(w).n /\ i \in DOMAIN U(w).nodes => NodeGenOK(U(w).nodes[i].launch, r.g),
         r.k = "rolled_back" /\ r.n = U(w).n /\ GenOn(w.d) =>
            i \in DOMAIN U(w).nodes /\ SafeOut(U(w).nodes[i].launch, w.out)
  PROVE  WorldR(GenerationReport(w, i, r), b)
  <1> DEFINE u == U(w)
             v == [u.nodes EXCEPT ![i].gen = r.g]
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>a. CASE u.program.on \/ (r.k \in UpdateReports /\ r.n # u.n)
    BY <1>0, <1>a DEF GenerationReport
  <1>b. CASE ~(u.program.on \/ (r.k \in UpdateReports /\ r.n # u.n))
  <1>1. IsSeq(u.nodes)
    BY WorldFactsR
  <1>2. u.phase = "preparing" /\ r.k = "prepared" /\ r.n = u.n =>
          WorldR(SetU(SetU(w, "nodes", v), "acked", u.acked \cup {i}), b)
    <2> SUFFICES ASSUME u.phase = "preparing", r.k = "prepared", r.n = u.n
                 PROVE  WorldR(SetU(SetU(w, "nodes", v), "acked", u.acked \cup {i}), b)
      OBVIOUS
    <2>1. /\ IsSeq(v) /\ DOMAIN v = DOMAIN u.nodes /\ \A k \in DOMAIN v : v[k].launch = u.nodes[k].launch
          /\ (GenOn(w.d) /\ u.phase # "committed" => \A k \in DOMAIN v : GenOK(v[k]))
      <3>1. IsSeq(v) /\ DOMAIN v = DOMAIN u.nodes /\ \A k \in DOMAIN v : v[k].launch = u.nodes[k].launch
        BY <1>1, IsSeqDomain DEF WorldR, RollD
      <3>2. GenOn(w.d) /\ u.phase # "committed" => \A k \in DOMAIN u.nodes : GenOK(u.nodes[k])
        BY DEF WorldR, RollD, U
      <3>3. \A k \in DOMAIN v : v[k] = IF k = i THEN [u.nodes[k] EXCEPT !.gen = r.g] ELSE u.nodes[k]
        BY <3>1
      <3>4. i \in DOMAIN u.nodes => "gen" \in DOMAIN u.nodes[i] /\ "launch" \in DOMAIN u.nodes[i]
        BY DEF WorldR, RollD, U
      <3>5. i \in DOMAIN u.nodes => GenOK(v[i])
        BY <3>3, <3>4 DEF GenOK
      <3> QED
        BY <3>1, <3>2, <3>3, <3>5
    <2>2. WorldR(SetU(w, "nodes", v), b) /\ U(SetU(w, "nodes", v)).phase = "preparing"
      BY <2>1, SetUNodesR
    <2> QED
      BY <2>2, SetUAckedR
  <1>3. u.phase = "switching" /\ ~u.back => WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    BY SetUAckedR
  <1>4. u.phase = "switching" /\ u.back /\ r.k = "rolled_back" => WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    BY SetUAckedR DEF WorldR, RollD
  <1>5. u.phase \in {"switching", "trial"} /\ r.k = "rolled_back" => WorldR(RollBack(w, i), b)
    BY RollBackR
  <1>6. u.phase \in {"switching", "trial"} => WorldR(RollBack(w, 0), b)
    BY RollBackR
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, AbandonR DEF GenerationReport

LEMMA TargetReportR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j, NEW r, U(w).form = "epoch"
  PROVE  WorldR(TargetReport(w, j, r), b)
  <1> DEFINE u == U(w)
             t == u.targets[j]
             v == [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares]
  <1>1. IsSeq(u.targets) /\ IsSeq(u.nodes)
    BY WorldFactsR
  <1>2. IsSeq(v) /\ DOMAIN v = DOMAIN u.targets /\ \A k \in DOMAIN v : v[k].launch = u.targets[k].launch
    BY <1>1, IsSeqDomain
  <1>3. WorldR(SetU(SetRec(SetU(w, "targets", v), u.te, "gen", r.g), "parked", u.parked \cup {j}), b)
    <2>1. WorldR(SetU(w, "targets", v), b)
      BY <1>2, SetUTargetsSameR
    <2> QED
      BY <2>1, SetRecR, SetUR DEF UFields, SeqUFields, TrackedU
  <1>4. IsSeq(Filter(u.nodes, LAMBDA n : DrainsAcross(u, n)))
    <2> HIDE DEF u
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>5. WorldR(GrowOn(w, {r.host}, Filter(u.nodes, LAMBDA n : DrainsAcross(u, n))), b)
    BY <1>4, GrowOnR
  <1>6. WorldR(SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j}), b)
    BY RouteR, SetUR DEF UFields, SeqUFields, TrackedU, U
  <1>7. /\ WorldR(SetU(w, "tleft", u.tleft \cup {j}), b)
        /\ WorldR(Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch), b)
    BY SetUR, StopR DEF UFields, SeqUFields, TrackedU
  <1>8. ~GenOn(w.d) \/ u.form # "epoch"
    BY DEF GenOn
  <1>9. u.form = "epoch" /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(w, j), b)
    BY RollBackR DEF GenOn
  <1>10. \A m : m.k = "ask_room" => WorldR(Ask(w, m), b)
    BY AskR
  <1> HIDE DEF t, v
  <1> QED
    BY <1>3, <1>5, <1>6, <1>7, <1>9, <1>10, RefuseRoomR, AbandonR DEF TargetReport, t, v

LEMMA PreviousReportR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW r, U(w).form = "epoch"
  PROVE  WorldR(PreviousReport(w, i, r), b)
  <1> DEFINE u == U(w)
  <1>1. IsSeq(u.targets)
    BY WorldFactsR
  <1>2. IsSeq(Filter(u.targets, LAMBDA t : GrowsAcross(u, t)))
    <2> HIDE DEF u
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. WorldR(SetU(w, "drained", u.drained \cup {i}), b) /\ ~GenOn(SetU(w, "drained", u.drained \cup {i}).d)
    BY SetUR DEF UFields, SeqUFields, TrackedU, GenOn, SetU, U
  <1>4. ~GenOn(w.d)
    BY DEF GenOn
  <1> QED
    BY <1>2, <1>3, <1>4, PromotePreviousR, PreviousServesR, GrowOnR DEF PreviousReport

LEMMA ReportArrivedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW host, NEW launch, NEW r,
         r.k = "prepared" /\ r.n = U(w).n => NodeGenOK(launch, r.g),
         r.k = "rolled_back" /\ r.n = U(w).n =>
            Safe(launch) /\ \A k \in 1..Len(w.out) : w.out[k].k = "switch" => w.out[k].to # launch
  PROVE  WorldR(ReportArrived(w, host, launch, r), b)
  <1> DEFINE u == U(w)
             at == NodeOf(u, host, launch)
             PN(x) == x.host = host /\ x.launch = launch
  <1>1. IsSeq(u.nodes)
    BY WorldFactsR
  <1>2. at.i # 0 /\ ~at.target => at.i \in DOMAIN u.nodes /\ u.nodes[at.i].launch = launch
    <2> SUFFICES ASSUME at.i # 0, ~at.target PROVE at.i \in DOMAIN u.nodes /\ u.nodes[at.i].launch = launch
      OBVIOUS
    <2>1. at.i = FirstIndex(u.nodes, PN) /\ FirstIndex(u.nodes, PN) # 0
      BY DEF NodeOf, PN
    <2>2. FirstIndex(u.nodes, PN) \in DOMAIN u.nodes /\ PN(u.nodes[FirstIndex(u.nodes, PN)])
      <3> HIDE DEF PN, u
      <3> QED
        BY ONLY <1>1, <2>1, FirstIndexProp, IsaM("blast")
    <2> QED
      BY <2>1, <2>2 DEF PN
  <1>3. at.i # 0 /\ ~at.target /\ u.form # "epoch" => WorldR(GenerationReport(w, at.i, r), b)
    <2> SUFFICES ASSUME at.i # 0, ~at.target, u.form # "epoch" PROVE WorldR(GenerationReport(w, at.i, r), b)
      OBVIOUS
    <2>1. r.k = "rolled_back" /\ r.n = u.n => SafeOut(u.nodes[at.i].launch, w.out)
      BY <1>2 DEF SafeOut
    <2>2. r.k = "prepared" /\ r.n = u.n => NodeGenOK(u.nodes[at.i].launch, r.g)
      BY <1>2
    <2> QED
      BY <1>2, <2>1, <2>2, GenerationReportR
  <1>4. at.i # 0 /\ u.form = "epoch" => WorldR(TargetReport(w, at.i, r), b) /\ WorldR(PreviousReport(w, at.i, r), b)
    BY TargetReportR, PreviousReportR
  <1>5. at.i # 0 /\ at.target => u.form = "epoch"
    BY DEF NodeOf
  <1> HIDE DEF at
  <1> QED
    BY <1>3, <1>4, <1>5, RefuseRoomR DEF ReportArrived, at

LEMMA ProveExitR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, Dead(launch)
  PROVE  WorldR(ProveExit(w, launch), b)
  <1> DEFINE u == U(w)
  <1>1. WorldR(SetU(w, "texited", u.texited \cup {launch}), b)
    BY SetUTexitedR DEF WorldR, RollD
  <1>2. WorldR(SetU(w, "prevExited", u.prevExited \cup {FirstIndex(u.nodes, LAMBDA x : x.launch = launch)}), b)
    BY SetUR DEF UFields, SeqUFields, TrackedU
  <1> QED
    BY <1>1, <1>2, KeepWeightsR DEF ProveExit

LEMMA RelaunchTargetR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j, NEW launch, j \in DOMAIN U(w).targets,
         U(w).targets[j].launch = launch, launch \in U(w).texited,
         U(w).form = "epoch", U(w).phase \in {"trial", "switching"},
         ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback")
  PROVE  WorldR(RelaunchTarget(w, j, launch), b)
  <1> DEFINE u == U(w)
             w0 == SetU(w, "trelaunchDue", u.trelaunchDue \cup {j})
             w1 == SetU(w0, "tlost", u.tlost \cup {j})
  <1>1. CASE j \in u.trelaunchDue
    BY <1>1 DEF RelaunchTarget
  <1>2. CASE j \notin u.trelaunchDue
    <2>1. WorldOK(w0)
      BY SetUW DEF WorldR, UFields, SeqUFields
    <2>2. WorldR(w0, b) /\ w0.d.active = w.d.active /\ w0.d.cont = w.d.cont
      BY <2>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
                  TL, NL, Decided, Unproven, Proven, CommitSent, LastEnd, SafeOut, Preparing
    <2>3. WorldR(w1, b)
      BY <2>2, SetUR DEF UFields, SeqUFields, TrackedU
    <2>4. WorldR(Ask(w1, [k |-> "relaunch", ticket |-> Ticket(w), launch |-> launch]), b)
      BY <2>3, AskR
    <2> QED
      BY <1>2, <2>4 DEF RelaunchTarget
  <1> QED
    BY <1>1, <1>2

LEMMA ExitR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW host, NEW launch, Dead(launch), ~Alive(launch)
  PROVE  WorldR(Exit(w, host, launch), b)
  <1> DEFINE u == U(w)
             PN(x) == x.host = host /\ x.launch = launch
             at == NodeOf(u, host, launch)
             i == at.i
  <1>0. IsSeq(u.nodes)
    BY WorldFactsR
  <1>a. i # 0 /\ ~at.target => i \in DOMAIN u.nodes /\ u.nodes[i].launch = launch
    <2> SUFFICES ASSUME i # 0, ~at.target PROVE i \in DOMAIN u.nodes /\ u.nodes[i].launch = launch
      OBVIOUS
    <2>1. i = FirstIndex(u.nodes, PN) /\ FirstIndex(u.nodes, PN) # 0
      BY DEF NodeOf, PN
    <2>2. FirstIndex(u.nodes, PN) \in DOMAIN u.nodes /\ PN(u.nodes[FirstIndex(u.nodes, PN)])
      <3> HIDE DEF PN, u
      <3> QED
        BY ONLY <1>0, <2>1, FirstIndexProp, IsaM("blast")
    <2> QED
      BY <2>1, <2>2 DEF PN
  <1>b. at.target => u.form = "epoch"
    BY DEF NodeOf
  <1>c. at.target => i \in DOMAIN u.targets /\ u.targets[i].launch = launch
    <2> DEFINE PT(x) == x.host = host /\ x.launch = launch
    <2> SUFFICES ASSUME at.target PROVE i \in DOMAIN u.targets /\ u.targets[i].launch = launch
      OBVIOUS
    <2>0. IsSeq(u.targets)
      BY WorldFactsR
    <2>1. i = FirstIndex(u.targets, PT) /\ FirstIndex(u.targets, PT) # 0
      BY DEF NodeOf, PT
    <2>2. FirstIndex(u.targets, PT) \in DOMAIN u.targets /\ PT(u.targets[FirstIndex(u.targets, PT)])
      <3> HIDE DEF PT, u
      <3> QED
        BY <2>0, <2>1, FirstIndexProp
    <2> QED
      BY <2>1, <2>2 DEF PT
  <1>1. u.program.on /\ u.phase = "switching" /\ u.form # "epoch" =>
          WorldR(ProgramRollBack(w, IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>), b)
    BY ProgramRollBackR, WorldFactsR, IsSeqEmpty
  <1>2. i # 0 /\ ~at.target => WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    BY <1>a, SetUAckedR DEF SafeOut, WorldR, RollD
  <1>3. i # 0 /\ ~at.target /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(w, i), b)
    BY <1>a, RollBackR DEF SafeOut
  <1>4. i # 0 /\ at.target =>
          LET w1 == SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch})
          IN /\ WorldR(w1, b)
             /\ (u.phase \in {"switching", "trial"} => WorldR(RollBack(w1, i), b))
             /\ (u.phase = "preparing" => WorldR(Abandon(w1), b))
             /\ (u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) => WorldR(RelaunchTarget(w1, i, launch), b))
    <2> SUFFICES ASSUME i # 0, at.target
                 PROVE  LET w1 == SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch})
                        IN /\ WorldR(w1, b)
                           /\ (u.phase \in {"switching", "trial"} => WorldR(RollBack(w1, i), b))
                           /\ (u.phase = "preparing" => WorldR(Abandon(w1), b))
                           /\ (u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) => WorldR(RelaunchTarget(w1, i, launch), b))
      OBVIOUS
    <2> DEFINE w0 == SetU(w, "tleft", u.tleft \cup {i})
               w1 == SetU(w0, "texited", u.texited \cup {launch})
    <2>1. WorldR(w0, b) /\ U(w0).texited = u.texited /\ w0.d.active = w.d.active /\ U(w0).phase = u.phase
          /\ U(w0).form = u.form
      BY SetUR DEF UFields, SeqUFields, TrackedU, SetU, U
    <2>2. WorldR(w1, b) /\ w1.d.active = w.d.active /\ U(w1).phase = u.phase /\ U(w1).form = "epoch"
      BY <1>b, <2>1, SetUTexitedR DEF WorldR, RollD, SetU, U
    <2>3. ~GenOn(w1.d)
      BY <2>2 DEF GenOn
    <2>4. U(w1).targets = u.targets /\ launch \in U(w1).texited /\ w1.d.active
      BY <2>1, <1>c DEF SetU, U, WorldR, WorldOK, DaemonOK, UpdateOK, DFields, UFields
    <2>5. u.phase = "preparing" => WorldR(Abandon(w1), b)
      BY <2>2, <2>4, AbandonR
    \* No rollback's claims run while the update goes forward or is on trial.
    <2>6. u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) =>
            ~(w1.d.cont.k = "claims" /\ w1.d.cont.finish.k = "rollback")
      <3>1. w1.d.cont = w.d.cont
        BY DEF SetU, WorldR, WorldOK, DaemonOK, DFields
      <3> QED
        BY <3>1 DEF WorldR, RollD, U
    <2> QED
      BY <1>c, <2>2, <2>3, <2>4, <2>5, <2>6, RollBackR, RelaunchTargetR
  <1>5. LET w1 == SetU(w, "prevExited", u.prevExited \cup {i})
            w3 == SetU(w1, "drained", u.drained \ {i})
        IN /\ WorldR(w1, b) /\ WorldR(SetU(w1, "drained", u.drained \cup {i}), b) /\ WorldR(w3, b)
           /\ WorldR(Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                         [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch]), b)
           /\ \A w2 \in {w1, SetU(w1, "drained", u.drained \cup {i}), w3,
                         Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                             [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch])} :
                 (u.phase = "preparing" => WorldR(Abandon(w2), b)) /\ WorldR(KeepWeights(w2, i), b)
    BY SetUR, AskR, AbandonR, KeepWeightsR DEF UFields, SeqUFields, TrackedU, SetU, U
  <1> HIDE DEF at, i
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, AbandonR DEF Exit, at, i

LEMMA StopEndedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW proven, proven => Dead(launch)
  PROVE  WorldR(StopEnded(w, launch, proven), b)
  BY ResolveStopsR, ProveExitR DEF StopEnded

LEMMA UndeliveredR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW host, NEW launch, NEW n,
         n \in {0, U(w).n} /\ GenOn(w.d) /\ U(w).phase \in {"switching", "trial"} /\ ~U(w).back =>
            Safe(launch) /\ \A k \in 1..Len(w.out) : w.out[k].k = "switch" => w.out[k].to # launch
  PROVE  WorldR(Undelivered(w, host, launch, n), b)
  <1> DEFINE u == U(w)
             PN(x) == x.host = host /\ x.launch = launch
             at == NodeOf(u, host, launch)
             i == at.i
  <1>0. IsSeq(u.nodes)
    BY WorldFactsR
  <1>a. i # 0 /\ ~at.target => i \in DOMAIN u.nodes /\ u.nodes[i].launch = launch
    <2> SUFFICES ASSUME i # 0, ~at.target PROVE i \in DOMAIN u.nodes /\ u.nodes[i].launch = launch
      OBVIOUS
    <2>1. i = FirstIndex(u.nodes, PN) /\ FirstIndex(u.nodes, PN) # 0
      BY DEF NodeOf, PN
    <2>2. FirstIndex(u.nodes, PN) \in DOMAIN u.nodes /\ PN(u.nodes[FirstIndex(u.nodes, PN)])
      <3> HIDE DEF PN, u
      <3> QED
        BY ONLY <1>0, <2>1, FirstIndexProp, IsaM("blast")
    <2> QED
      BY <2>1, <2>2 DEF PN
  <1>b. at.target => u.form = "epoch"
    BY DEF NodeOf
  <1>1. i # 0 /\ ~at.target /\ u.form # "epoch" /\ u.phase \in {"switching", "trial"} /\ ~(u.phase = "switching" /\ u.back)
          /\ n \in {0, u.n} => WorldR(RollBack(w, i), b)
    BY <1>a, RollBackR DEF SafeOut
  <1>2. i # 0 /\ at.target /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(w, i), b)
    BY <1>b, RollBackR DEF GenOn
  <1>3. WorldR(Stop(w, launch), b)
    BY StopR
  <1>4. \A v : WorldR(Stop(SetU(w, "tleft", v), launch), b) /\ WorldR(Stop(SetU(w, "drained", v), launch), b)
    BY SetUR, StopR DEF UFields, SeqUFields, TrackedU
  <1>5. u.form = "epoch" => \A v : WorldR(Stop(SetU(w, "acked", v), launch), b)
    BY SetUAckedR, StopR DEF GenOn
  <1> HIDE DEF at, i
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, AbandonR DEF Undelivered, at, i

LEMMA EventsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, EventsOK(es), \A j \in 1..Len(es) : EvFact(es[j], b)
  PROVE  WorldR(Events(w, es), b)
  <1> DEFINE Op(x, e) == IF ~x.d.active THEN x
                         ELSE IF Ended(U(x).phase) THEN (IF e.k = "exit" THEN ProveExit(x, e.launch) ELSE x)
                         ELSE CASE e.k = "hello" -> Hello(x, e.host, e.launch, e.build)
                                [] e.k = "report" -> ReportArrived(x, e.host, e.launch, e.r)
                                [] e.k = "exit" -> Exit(x, e.host, e.launch)
  <1>1. IsSeq(es) /\ \A j \in 1..Len(es) : es[j].k \in EventKinds
    BY DEF EventsOK
  <1>2. \A acc : \A j \in 1..Len(es) : WorldR(acc, b) => WorldR(Op(acc, es[j]), b)
    <2> SUFFICES ASSUME NEW acc, NEW j \in 1..Len(es), WorldR(acc, b) PROVE WorldR(Op(acc, es[j]), b)
      OBVIOUS
    <2> DEFINE e == es[j]
    <2>1. EvFact(e, b)
      OBVIOUS
    <2>2. e.k = "report" /\ e.r.k = "rolled_back" /\ acc.d.active /\ e.r.n = U(acc).n =>
            \A k \in 1..Len(acc.out) : acc.out[k].k = "switch" => acc.out[k].to # e.launch
      <3> SUFFICES ASSUME e.k = "report", e.r.k = "rolled_back", acc.d.active, e.r.n = U(acc).n,
                          NEW k \in 1..Len(acc.out), acc.out[k].k = "switch"
                   PROVE  acc.out[k].to # e.launch
        OBVIOUS
      <3>1. b.active /\ b.u.phase = "preparing" /\ acc.out[k].to \in NL(b.u) /\ U(acc).n = b.u.n
        BY DEF WorldR, RollRel
      <3> QED
        BY <2>1, <3>1 DEF EvFact
    <2>3. acc.d.active => b.active /\ U(acc).n = b.u.n
      BY DEF WorldR, RollRel
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, ProveExitR, HelloR, ReportArrivedR, ExitR DEF EventKinds, EvFact
  <1>3. WorldR(Fold(es, w, Op), b)
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldR(w, b), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF Events

LEMMA RecoveryRoomR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e
  PROVE  WorldR(RecoveryRoom(w, e), b)
  BY AskR, RefuseRoomR DEF RecoveryRoom, GenCmd

LEMMA RecoveryRoomMadeR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW outcome
  PROVE  WorldR(RecoveryRoomMade(w, e, outcome), b)
  BY SendR DEF RecoveryRoomMade, GenCmd

LEMMA AdvanceUpdaterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, EventsOK(es), \A j \in 1..Len(es) : EvFact(es[j], b)
  PROVE  WorldR(AdvanceUpdater(w, es), b)
  <1> DEFINE Op(x, e) == IF e.k = "report" THEN RefuseRoom(x, e.launch, e.r) ELSE x
             RecoveryOp(x, e) == IF e.k = "report" THEN RecoveryRoom(x, e) ELSE x
  <1>1. IsSeq(es)
    BY DEF EventsOK
  <1>2. \A acc : \A j \in 1..Len(es) : WorldR(acc, b) => WorldR(Op(acc, es[j]), b)
    BY RefuseRoomR
  <1>3. WorldR(Fold(es, w, Op), b)
    <2> HIDE DEF Op
    <2> QED
      BY ONLY <1>1, <1>2, WorldR(w, b), FoldInv, IsaM("blast")
  <1>2a. \A acc : \A j \in 1..Len(es) : WorldR(acc, b) => WorldR(RecoveryOp(acc, es[j]), b)
    BY RecoveryRoomR
  <1>3a. WorldR(Fold(es, w, RecoveryOp), b)
    <2> HIDE DEF RecoveryOp
    <2> QED
      BY ONLY <1>1, <1>2a, WorldR(w, b), FoldInv, IsaM("blast")
  <1>4. WorldR(Settle(Progress(ResolveStops(Events(w, es), 0))), b)
    BY EventsR, ResolveStopsR, ProgressR, SettleR
  <1> QED
    BY <1>3, <1>3a, <1>4 DEF AdvanceUpdater

LEMMA ClaimPreparedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(ClaimPrepared(w), b)
  <1> DEFINE u == U(w)
             f == [NoFinish EXCEPT !.k = "prepare", !.retire = u.retire, !.engines = u.nodes \o u.bystanders,
                                   !.growHosts = Hosts(u)]
  <1>1. IsSeq(u.nodes \o u.bystanders)
    BY WorldFactsR, IsSeqConcat
  <1>2. FinishOK(f) /\ f.k = "prepare"
    BY <1>1, NoFinishOK DEF FinishOK, FFields, NoFinish
  <1> HIDE DEF f
  <1> QED
    BY <1>2, StartClaimsR DEF ClaimPrepared, f, FinishKinds

LEMMA PrepareEpochR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(PrepareEpoch(w), b)
  <1> DEFINE u == U(w)
             c == [NoCont EXCEPT !.k = "spawns", !.next = 1, !.ticket = Ticket(w)]
  <1>1. u.launches # << >> => 1 \in DOMAIN u.launches
    <2>1. IsSeq(u.launches)
      BY DEF WorldR, RollD
    <2> QED
      BY <2>1, IsSeqLen, IsSeqEmpty
  <1>2. u.launches # << >> => WorldR(SetCont(w, c), b)
    <2>1. ContOK(c) /\ c.k = "spawns" /\ c.next = 1
      BY StepContOK DEF NoCont
    <2> QED
      BY <1>1, <2>1, SetContR
  <1> HIDE DEF c
  <1> QED
    BY <1>2, SpawnAskR, ClaimPreparedR DEF PrepareEpoch, c

LEMMA SourcesCopiedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(SourcesCopied(w), b)
  <1>1. IsSeq(U(w).nodes) /\ w.d.active
    BY WorldFactsR DEF WorldR, RollD, U
  <1> QED
    BY <1>1, StartProgramR, PrepareEachR DEF SourcesCopied

LEMMA PrepareGenerationR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(PrepareGeneration(w), b)
  <1>1. \A hs : WorldR(SetCont(w, [NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2, !.ticket = Ticket(w)]), b)
    BY StepContOK, SetContR, ContKinds
  <1>2. WorldR(SourcesCopied(w), b)
    BY SourcesCopiedR
  <1> QED
    BY <1>1, <1>2, AskR DEF PrepareGeneration

LEMMA SourceCopiedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c), c.k = "copies", NEW ok, w.d.cont.k = "none",
         U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(SourceCopied(w, c, ok), b)
  <1>1. ContOK([c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)])
        /\ [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)].k = "copies"
    BY DEF ContOK, CFields
  <1>2. WorldR(Settle(Enter(SetU(w, "failed", TRUE), "abandoned")), b)
    BY SetUR, EnterR, SettleR DEF UFields, SeqUFields, TrackedU, SetU
  <1>4. ~Ended(U(w).phase) => WorldR(SetCont(w, [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)]), b)
    BY <1>1, SetContR
  <1>5. ~Ended(U(w).phase) => WorldR(SourcesCopied(w), b)
    BY SourcesCopiedR DEF Ended
  <1> QED
    BY <1>2, <1>4, <1>5, AskR, SettleR DEF SourceCopied

LEMMA SpawnedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, c.next \in DOMAIN U(w).launches, NEW ok, NEW lost,
         w.d.cont.k = "none", U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(Spawned(w, c, ok, lost), b)
  <1> DEFINE u == U(w)
             l == u.launches[c.next]
             t == [launch |-> l.launch, host |-> l.host, head |-> l.head, layout |-> l.layout, epoch |-> l.epoch,
                   scopes |-> l.scopes, gen |-> 0, shares |-> "none"]
             w1 == IF ok \/ lost THEN SetU(w, "targets", Append(u.targets, t)) ELSE w
  <1>0. IsSeq(u.launches) /\ Len(u.launches) \in Nat /\ DOMAIN u.launches = 1..Len(u.launches)
        /\ l.launch \in Launches /\ Info[l.launch].kind = "target"
    BY IsSeqLen DEF WorldR, RollD
  <1>1. WorldR(w1, b) /\ U(w1).launches = u.launches /\ U(w1).phase = u.phase /\ w1.d.cont.k = "none"
    BY <1>0, SetUTargetsAppendR DEF SetU, U, t
  <1>2. c.next < Len(u.launches) /\ ~Ended(u.phase) =>
          WorldR(SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)]),
                          u.launches[c.next + 1].launch), b)
    <2> SUFFICES ASSUME c.next < Len(u.launches), ~Ended(u.phase)
                 PROVE  WorldR(SpawnAsk(SetCont(w1, [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1,
                                                                   !.ticket = Ticket(w1)]),
                                        u.launches[c.next + 1].launch), b)
      OBVIOUS
    <2>1. ContOK([NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)])
          /\ [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)].k = "spawns"
          /\ [NoCont EXCEPT !.k = "spawns", !.next = c.next + 1, !.ticket = Ticket(w1)].next = c.next + 1
      BY StepContOK DEF NoCont
    <2>2. c.next + 1 \in DOMAIN U(w1).launches /\ U(w1).phase \in {"preparing", "abandoned"}
      BY <1>0, <1>1
    <2> QED
      BY <1>1, <2>1, <2>2, SetContR, SpawnAskR
  <1>3. WorldR(Stop(w1, l.launch), b)
    BY <1>1, StopR
  <1> HIDE DEF w1, l, t
  <1> QED
    BY <1>1, <1>2, <1>3, StopR, AbandonClaimsR, AbandonR, ClaimPreparedR DEF Spawned, w1, l, t

LEMMA ClaimedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c), c.k = "claims", c.ticket # 0, NEW ok,
         w.d.cont.k = "none",
         c.finish.k = "rollback" => EpochOn(w.d) /\ c.stopped = TL(U(w)) /\ TL(U(w)) \subseteq U(w).texited
                                    /\ U(w).trelaunchDue = {} /\ U(w).back,
         c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(Claimed(w, c, ok), b)
  <1>1. FinishOK(c.finish) /\ c.finish.k \in FinishKinds
    BY DEF ContOK
  <1>2. Ticket(w) # 0
    BY DEF WorldR, RollD, Ticket
  <1> QED
    BY <1>1, <1>2, ClaimAskR, SetContR, ContKinds, ClaimsContOK, ClaimsEndR DEF Claimed, ClaimsCont, NoCont,
                                                                                Preparing

LEMMA ReplyR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW effect, NEW outcome
  PROVE  WorldR(Reply(w, ticket, effect, outcome), b)
  <1> DEFINE c == w.d.cont
             w0 == SetCont(w, NoCont)
  <1>1. WorldR(w0, b) /\ U(w0) = U(w) /\ w0.d.active = w.d.active /\ w0.d.cont.k = "none" /\ ContOK(c)
    BY SetContR, ContKinds, NoContOK, WorldFactsR DEF SetCont
  <1>2. c.k \in {"spawns", "copies"} => U(w).phase \in {"preparing", "abandoned"}
    BY DEF WorldR, RollD
  <1>3. c.k = "spawns" => c.next \in DOMAIN U(w).launches
    BY DEF WorldR, RollD
  <1>4. /\ c.k = "claims" /\ c.ticket # 0 /\ c.finish.k = "rollback" =>
             EpochOn(w.d) /\ c.stopped = TL(U(w)) /\ TL(U(w)) \subseteq U(w).texited /\ U(w).trelaunchDue = {}
             /\ U(w).back
        /\ c.k = "claims" /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
    BY DEF WorldR, RollD, Preparing
  <1>5. EpochOn(w0.d) = EpochOn(w.d)
    BY <1>1 DEF EpochOn, U
  <1> HIDE DEF w0
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, SourceCopiedR, SpawnedR, ClaimedR DEF Reply, w0, U

(* `target_relaunched`: the target started again replaces the one lost, whose *)
(* earlier launch was proven ended; one that did not start rolls back.      *)
LEMMA TargetRelaunchedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW j \in U(w).trelaunchDue, NEW previous,
         U(w).targets[j].launch = previous, NEW outcome,
         outcome.k = "started" => previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous]
  PROVE  WorldR(TargetRelaunched(w, j, previous, outcome), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
             w1 == SetU(w, "trelaunchDue", u.trelaunchDue \ {j})
             L == outcome.launch
             v == [k \in DOMAIN u.targets |->
                     [u.targets[k] EXCEPT !.launch = IF k = j THEN L ELSE @,
                                          !.head = IF @ = previous THEN L ELSE @]]
             w2 == SetU(SetU(w1, "targets", v), "tlost", u.tlost \ {j})
  <1>a. /\ j \in DOMAIN u.targets /\ previous \in u.texited /\ u.form = "epoch"
        /\ u.phase \in {"trial", "switching"} /\ ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback")
    BY DEF WorldR, RollD, EpochOn
  <1>1. /\ WorldR(w1, b) /\ w1.d.active /\ w1.d.cont = w.d.cont
        /\ U(w1) = [u EXCEPT !.trelaunchDue = u.trelaunchDue \ {j}]
    <2>1. WorldOK(w1)
      BY SetUFieldOK DEF WorldR, UFields, SeqUFields
    <2> QED
      BY <2>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn,
                  Preparing, TL, NL, Decided, Unproven, Proven, SafeOut, CommitSent, LastEnd
  <1>b. /\ U(w1).targets = u.targets /\ U(w1).texited = u.texited /\ U(w1).phase = u.phase /\ U(w1).back = u.back
        /\ U(w1).form = u.form /\ j \notin U(w1).trelaunchDue /\ DOMAIN u = UFields
    BY <1>1, WorldFactsR DEF UFields
  <1>2. CASE outcome.k = "started"
    <2>1. IsSeq(u.targets) /\ IsSeq(v) /\ DOMAIN v = DOMAIN u.targets
      <3>1. IsSeq(u.targets)
        BY WorldFactsR
      <3> QED
        BY <3>1, IsSeqDomain
    <2>2. L \in Launches /\ Info[L].kind = "relaunch"
      BY <1>2, KindAssumption
    <2>3. /\ \A k \in DOMAIN v : k # j => v[k].launch = u.targets[k].launch
          /\ v[j].launch = L
      BY <1>a, <2>1
    <2>4. /\ WorldR(SetU(w1, "targets", v), b) /\ SetU(w1, "targets", v).d.active
          /\ SetU(w1, "targets", v).d.cont = w.d.cont
          /\ U(SetU(w1, "targets", v)) = [U(w1) EXCEPT !.targets = v]
      BY <1>1, <1>a, <1>b, <2>1, <2>2, <2>3, SetUTargetsRelaunchR
    <2>5. WorldR(w2, b) /\ WorldR(SetU(w2, "tleft", u.tleft \ {j}), b)
      BY <2>4, SetUR DEF UFields, SeqUFields, TrackedU
    <2> HIDE DEF w1, w2, v
    <2> QED
      BY <1>0, <1>2, <2>5, ProgressR, SettleR DEF TargetRelaunched, w1, w2, v, L
  <1>3. CASE outcome.k # "started"
    <2>1. WorldR(RollBack(w1, 0), b)
      BY <1>1, <1>a, <1>b, RollBackR
    <2> QED
      BY <1>0, <1>1, <1>3, <2>1, ProgressR, SettleR DEF TargetRelaunched
  <1> QED
    BY <1>2, <1>3

LEMMA RelaunchedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW previous, NEW outcome,
         w.d.active => U(w).form # "generation",
         outcome.k = "started" => previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous]
  PROVE  WorldR(Relaunched(w, previous, outcome), b)
  <1> DEFINE u == U(w)
             PL(n) == n.launch = previous
             i == FirstIndex(u.nodes, PL)
             nodes == [k \in DOMAIN u.nodes |->
                         [u.nodes[k] EXCEPT !.launch = IF k = i THEN outcome.launch ELSE @,
                                            !.head = IF @ = previous THEN outcome.launch ELSE @]]
             w1 == SetU(SetU(w, "nodes", nodes), "relaunchDue", u.relaunchDue \ {i})
             PT(t) == t.launch = previous
             jt == IF u.form = "epoch" THEN FirstIndex(u.targets, PT) ELSE 0
             tb == w.d.active /\ jt # 0 /\ jt \in u.trelaunchDue
  \* A target lost and being started again is replaced by the launch the relaunch started.
  <1>t. tb => WorldR(Relaunched(w, previous, outcome), b)
    <2> SUFFICES ASSUME tb PROVE WorldR(Relaunched(w, previous, outcome), b)
      OBVIOUS
    <2>0. IsSeq(u.targets)
      BY WorldFactsR
    <2>1. jt = FirstIndex(u.targets, PT) /\ FirstIndex(u.targets, PT) # 0
      OBVIOUS
    <2>2. FirstIndex(u.targets, PT) \in DOMAIN u.targets /\ PT(u.targets[FirstIndex(u.targets, PT)])
      <3> HIDE DEF PT, u
      <3> QED
        BY <2>0, <2>1, FirstIndexProp
    <2>3. WorldR(TargetRelaunched(w, jt, previous, outcome), b)
      BY <2>1, <2>2, TargetRelaunchedR DEF PT
    <2> QED
      BY <2>3 DEF Relaunched
  <1>a. CASE ~tb /\ (~w.d.active \/ ~(u.phase = "switching" /\ u.back) \/ i = 0)
    BY <1>a DEF Relaunched
  <1>b. CASE ~tb /\ w.d.active /\ u.phase = "switching" /\ u.back /\ i # 0
    <2>0. IsSeq(u.nodes) /\ u.form # "generation" /\ ~GenOn(w.d)
      BY <1>b, WorldFactsR DEF GenOn
    <2>1. CASE outcome.k = "started"
      <3>1. nodes = [j \in DOMAIN u.nodes |-> nodes[j]]
        OBVIOUS
      <3>2. IsSeq(nodes) /\ DOMAIN nodes = DOMAIN u.nodes
        <4> HIDE DEF nodes
        <4> QED
          BY <2>0, <3>1, IsSeqDomain
      <3>3. \A k \in DOMAIN nodes : nodes[k].launch \in Launches /\ Info[nodes[k].launch].kind # "target"
        <4> SUFFICES ASSUME NEW k \in DOMAIN nodes
                     PROVE  nodes[k].launch \in Launches /\ Info[nodes[k].launch].kind # "target"
          OBVIOUS
        <4>1. u.nodes[k].launch \in Launches /\ Info[u.nodes[k].launch].kind # "target"
          BY <3>2 DEF WorldR, RollD
        <4>2. outcome.launch \in Launches /\ Info[outcome.launch].kind = "relaunch"
          BY <2>1, KindAssumption
        <4> QED
          BY <3>2, <4>1, <4>2
      <3>4. WorldR(w1, b) /\ ~GenOn(w1.d) /\ w1.d.active
        BY <2>0, <3>2, <3>3, SetUNodesRelaunchR, SetUR DEF UFields, SeqUFields, TrackedU, SetU, U, GenOn
      <3>5. WorldR(Settle(Progress(PreviousServes(w1, i))), b)
        BY <3>4, PreviousServesR, ProgressR, SettleR
      <3> HIDE DEF w1, nodes
      <3> QED
        BY <1>b, <2>1, <3>5 DEF Relaunched, w1, nodes, i, PL
    <2>2. CASE outcome.k # "started"
      <3>1. WorldR(SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i}), b)
        BY <2>0, SetUR, SetUAckedR DEF UFields, SeqUFields, TrackedU, SetU, U, GenOn
      <3> QED
        BY <1>b, <2>2, <3>1, ProgressR, SettleR DEF Relaunched, i, PL
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>t, <1>a, <1>b

LEMMA RevocationDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW outcome, outcome.k = "done" => Dead(launch)
  PROVE  WorldR(RevocationDone(w, launch, outcome), b)
  <1>1. outcome.k = "done" => WorldR(SetU(w, "texited", U(w).texited \cup {launch}), b)
    BY SetUTexitedR DEF WorldR, RollD
  <1> QED
    BY <1>1, ResolveStopsR DEF RevocationDone

LEMMA HandleDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.out = << >>, w.d = b, NEW input, input.effect.k \in DoneKinds,
         DoneFactR(input, b)
  PROVE  WorldR(HandleDone(w, input), b)
  <1> DEFINE t == input.ticket
             e == input.effect
             o == input.outcome
             w0 == IF e.k # "command" THEN [w EXCEPT !.d.asked = @ \ {t}] ELSE w
  <1>1. WorldR(w0, b) /\ w0.out = << >> /\ w0.d.active = b.active /\ U(w0) = b.u
    BY DFieldR DEF DFields, U
  <1>2. e.k = "command" => WorldR(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))), b)
    <2> SUFFICES ASSUME e.k = "command" PROVE WorldR(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))), b)
      OBVIOUS
    <2>1. e.n \in {0, U(w0).n} /\ GenOn(w0.d) /\ U(w0).phase \in {"switching", "trial"} /\ ~U(w0).back =>
            Safe(e.launch) /\ \A k \in 1..Len(w0.out) : w0.out[k].k = "switch" => w0.out[k].to # e.launch
      BY <1>1, IsSeqEmpty DEF DoneFactR, GenOn
    <2> QED
      BY <1>1, <2>1, UndeliveredR, ProgressR, SettleR
  <1>3. e.k = "stop" => WorldR(Settle(Progress(StopEnded(w0, e.launch, o.k = "done"))), b)
    BY <1>1, StopEndedR, ProgressR, SettleR DEF DoneFactR
  <1>4. e.k = "revoke" => WorldR(Settle(Progress(RevocationDone(w0, e.launch, o))), b)
    BY <1>1, RevocationDoneR, ProgressR, SettleR DEF DoneFactR
  <1>5. e.k = "relaunch" => WorldR(Relaunched(w0, e.launch, o), b)
    <2> SUFFICES ASSUME e.k = "relaunch" PROVE WorldR(Relaunched(w0, e.launch, o), b)
      OBVIOUS
    <2>1. (w0.d.active => U(w0).form # "generation")
          /\ (o.k = "started" => e.launch \in DOMAIN Relaunch /\ o.launch = Relaunch[e.launch])
      BY <1>1 DEF DoneFactR
    <2> QED
      BY <1>1, <2>1, RelaunchedR
  <1> HIDE DEF w0
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, RecoveryRestartDoneR, RecoveryRoomMadeR, RecoveryPublishedR,
       RetentionKeptR, RetentionStoppedR, ReplyR, RoomMadeR, ProgramDoneR
    DEF HandleDone, w0, DoneKinds

LEMMA CommitUpdateR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(CommitUpdate(w), b)
  <1>1. U(w).phase = "trial" => w.d.cont.k = "none"
    BY DEF WorldR, RollD, U
  <1>2. w.d.active /\ U(w).phase = "trial" => WorldR(Settle(CommitTrial(w)), b)
    BY <1>1, CommitTrialR, SettleR
  <1> QED
    BY <1>2, SetUR DEF CommitUpdate, UFields, SeqUFields, TrackedU

LEMMA RollbackUpdateR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(RollbackUpdate(w), b)
  BY SetUR, AbandonR, RollBackR, SettleR DEF RollbackUpdate, UFields, SeqUFields, TrackedU

LEMMA MarkSwappedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW add
  PROVE  /\ WorldR(MarkSwapped(w, i, add), b) /\ MarkSwapped(w, i, add).d.active = w.d.active
         /\ MarkSwapped(w, i, add).d.cont = w.d.cont /\ MarkSwapped(w, i, add).out = w.out
         /\ U(MarkSwapped(w, i, add)).program.on = U(w).program.on
         /\ \A f \in TrackedU \cup {"nodes", "targets"} : U(MarkSwapped(w, i, add))[f] = U(w)[f]
  <1> DEFINE p == U(w).program
             v == [p EXCEPT !.swapped = Filter(@, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>)]
  <1>1. IsSeq(p.swapped) /\ ProgramOK(p)
    BY WorldFactsR
  <1>2. IsSeq(Filter(p.swapped, LAMBDA x : x # i))
    <2> HIDE DEF p
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  <1>3. IsSeq(Filter(p.swapped, LAMBDA x : x # i) \o (IF add THEN << i >> ELSE << >>))
    BY <1>2, IsSeqConcat, IsSeqOne, IsSeqEmpty
  <1>4. ProgramOK(v) /\ v.on = p.on
    BY <1>1, <1>3 DEF ProgramOK, PFields
  <1> QED
    BY <1>4, SetUProgramR DEF MarkSwapped, SetU, U, TrackedU

LEMMA SwitchProgramRecordsR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  /\ WorldR(SwitchProgramRecords(w), b) /\ SwitchProgramRecords(w).d.active = w.d.active
         /\ SwitchProgramRecords(w).d.cont = w.d.cont
         /\ U(SwitchProgramRecords(w)).program.on = U(w).program.on
         /\ \A f \in TrackedU \cup {"nodes", "targets"} : U(SwitchProgramRecords(w))[f] = U(w)[f]
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "switched")
  <1>1. WorldR(w1, b) /\ U(w1) = U(w) /\ w1.d.active = w.d.active /\ w1.d.cont = w.d.cont
    BY PreviousRecordsSeqR, OnRecordsR
  <1>2. WorldR(SetU(w1, "switchBegan", TRUE), b) /\ U(SetU(w1, "switchBegan", TRUE)).program = U(w).program
        /\ SetU(w1, "switchBegan", TRUE).d.active = w.d.active /\ SetU(w1, "switchBegan", TRUE).d.cont = w.d.cont
    BY <1>1, SetUR DEF UFields, SeqUFields, TrackedU, SetU, U
  <1>3. ProgramOK([U(w1).program EXCEPT !.switched = TRUE]) /\ [U(w1).program EXCEPT !.switched = TRUE].on = U(w).program.on
    BY <1>1, WorldFactsR DEF ProgramOK, PFields
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>2, <1>3, SetUProgramR DEF SwitchProgramRecords, w1, SetU, U, TrackedU

LEMMA CommitProgramR ==
  ASSUME NEW b, NEW w, WorldR(w, b), ~Preparing(w.d), U(w).phase # "trial"
  PROVE  WorldR(CommitProgram(w), b)
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "committed")
             Op(x, s) == ProgramAsk(x, s.launch, FALSE, FALSE)
             FoldP(x) == WorldR(x, b) /\ x.d.cont = w.d.cont /\ U(x) = U(w)
  <1>1. FoldP(w1)
    BY PreviousRecordsSeqR, OnRecordsR DEF FoldP
  <1>2. IsSeq(U(w1).program.standbys)
    BY <1>1, WorldFactsR DEF FoldP
  <1>3. FoldP(Fold(U(w1).program.standbys, w1, Op))
    <2>1. \A acc : \A i \in 1..Len(U(w1).program.standbys) : FoldP(acc) => FoldP(Op(acc, U(w1).program.standbys[i]))
      BY ProgramAskR DEF FoldP
    <2> HIDE DEF Op, w1, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, <2>1, FoldInv, IsaM("blast")
  <1> HIDE DEF w1, FoldP
  <1> QED
    BY <1>3, EnterR, SettleR DEF CommitProgram, w1, FoldP

LEMMA ProgramRolledBackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), ~Preparing(w.d), U(w).program.on
  PROVE  WorldR(ProgramRolledBack(w), b)
  <1> DEFINE w1 == IF U(w).program.switched THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w
  <1>1. WorldR(w1, b) /\ U(w1) = U(w) /\ w1.d.cont = w.d.cont /\ w1.d.active = w.d.active
    BY PreviousRecordsSeqR, OnRecordsR
  <1>3. ~GenOn(w1.d)
    BY <1>1 DEF GenOn
  <1>4. EpochOn(w1.d) => TL(U(w1)) \subseteq U(w1).texited
    BY <1>1 DEF WorldR, RollD, EpochOn, U
  <1> HIDE DEF w1
  <1> QED
    BY <1>1, <1>3, <1>4, EnterR, SettleR DEF ProgramRolledBack, w1

LEMMA ProgramRollBackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW rest, IsSeq(rest), U(w).program.on, U(w).phase # "preparing"
  PROVE  WorldR(ProgramRollBack(w, rest), b)
  <1> DEFINE u == U(w)
             w1 == Enter(SetU(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "rollbackAsked", FALSE), "back", TRUE),
                         "switching")
             Op(s, i) == [w |-> ProgramAsk(s.w, u.program.replicas[i].launch, FALSE, TRUE),
                          p |-> Append(s.p, Pending(Ticket(s.w), i, TRUE, 0))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.cont.k = "none" /\ U(s.w).program.on
                     /\ U(s.w).phase = "switching" /\ U(s.w).back
             st == Fold(u.program.swapped, [w |-> w1, p |-> rest], Op)
  <1>1. WorldR(w1, b) /\ w1.d.cont.k = "none" /\ U(w1).program = u.program /\ U(w1).phase = "switching" /\ U(w1).back
    BY ProgramBackEnterR
  <1>2. IsSeq(u.program.swapped)
    BY WorldFactsR
  <1>3. FoldP([w |-> w1, p |-> rest])
    BY <1>1 DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(u.program.swapped) : FoldP(acc) => FoldP(Op(acc, u.program.swapped[j]))
    BY ProgramAskR, IsSeqAppend DEF FoldP, U
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. st.p # << >> => WorldR(SetCont(st.w, ProgramsCont(st.p)), b)
    BY <1>5, SetContR, ContKinds, ProgramsContOK DEF FoldP
  <1>7. WorldR(ProgramRolledBack(st.w), b)
    BY <1>5, ProgramRolledBackR DEF FoldP
  <1> HIDE DEF st, w1, Op, FoldP
  <1> QED
    BY <1>6, <1>7 DEF ProgramRollBack, st, w1, Op

LEMMA ProgramBuiltR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW rest, IsSeq(rest), U(w).program.on,
         U(w).phase = "preparing"
  PROVE  WorldR(ProgramBuilt(w, i, rest), b)
  <1> DEFINE w0 == SetCont(w, NoCont)
             w1 == SwitchProgramRecords(MarkSwapped(w0, i, TRUE))
             replicas == U(w1).program.replicas
             others == [j \in 1..(Len(replicas) - 1) |-> IF j < i THEN j ELSE j + 1]
             Op(s, j) == [w |-> ProgramAsk(s.w, replicas[j].launch, FALSE, FALSE),
                          p |-> Append(s.p, Pending(Ticket(s.w), j, FALSE, 0))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.cont.k = "none" /\ U(s.w).program.on
                     /\ U(s.w).phase = "switching"
             st == Fold(others, [w |-> Enter(w1, "switching"), p |-> rest], Op)
  <1>0. WorldR(w0, b) /\ U(w0) = U(w) /\ w0.d.cont.k = "none"
    BY SetContR, ContKinds, NoContOK DEF SetCont
  <1>1. WorldR(w1, b) /\ w1.d.cont.k = "none" /\ U(w1).program.on /\ U(w1).phase = "preparing"
    BY <1>0, MarkSwappedR, SwitchProgramRecordsR DEF TrackedU
  <1>2. IsSeq(replicas)
    BY <1>1, WorldFactsR
  <1>3. IsSeq(others)
    <2>1. Len(replicas) - 1 \in Int
      BY <1>2, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>4. FoldP([w |-> Enter(w1, "switching"), p |-> rest])
    BY <1>1, EnterR DEF FoldP
  <1>5. \A acc : \A j \in 1..Len(others) : FoldP(acc) => FoldP(Op(acc, others[j]))
    BY ProgramAskR, IsSeqAppend DEF FoldP, U
  <1>6. FoldP(st)
    <2> HIDE DEF Op, FoldP, w1, others, replicas
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldR(CommitProgram(w1), b) /\ WorldR(CommitProgram(st.w), b)
    BY <1>1, <1>6, CommitProgramR DEF FoldP
  <1>8. st.p # << >> => WorldR(SetCont(st.w, ProgramsCont(st.p)), b)
    BY <1>6, SetContR, ContKinds, ProgramsContOK DEF FoldP
  <1> HIDE DEF st, w1, Op, others, replicas, w0
  <1> QED
    BY <1>7, <1>8 DEF ProgramBuilt, st, w1, Op, others, replicas, w0

LEMMA ProgramDeclinedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(ProgramDeclined(w), b)
  <1> DEFINE w0 == SetCont(w, NoCont)
             w1 == SetU(w0, "program", NoProgram)
  <1>1. WorldR(w0, b) /\ U(w0) = U(w)
    BY SetContR, ContKinds, NoContOK
  <1>2. WorldR(w1, b) /\ U(w1).phase = "preparing"
    BY <1>1, SetUProgramR, NoProgramOK DEF NoProgram, SetU, U
  <1>3. IsSeq(U(w1).nodes) /\ w1.d.active
    BY <1>2, WorldFactsR DEF WorldR, RollD, U
  <1>4. ProgramDeclined(w) = PrepareEach(w1, U(w1).nodes)
    BY DEF ProgramDeclined
  <1> HIDE DEF w0, w1
  <1> QED
    BY <1>2, <1>3, <1>4, PrepareEachR

LEMMA ProgramUnbuiltR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW rest, IsSeq(rest)
  PROVE  WorldR(ProgramUnbuilt(w, rest), b)
  BY SetContR, ContKinds, NoContOK, ProgramsContOK, AbandonR DEF ProgramUnbuilt

LEMMA ProgramInstalledR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW rest, IsSeq(rest), NEW ok, U(w).program.on,
         U(w).phase = "switching"
  PROVE  WorldR(ProgramInstalled(w, i, rest, ok), b)
  <1>1. WorldR(MarkSwapped(w, i, TRUE), b) /\ U(MarkSwapped(w, i, TRUE)).program.on
        /\ U(MarkSwapped(w, i, TRUE)).phase = "switching"
    BY MarkSwappedR DEF TrackedU
  <1>2. WorldR(SetCont(MarkSwapped(w, i, TRUE), NoCont), b)
        /\ SetCont(MarkSwapped(w, i, TRUE), NoCont).d.cont.k = "none"
        /\ U(SetCont(MarkSwapped(w, i, TRUE), NoCont)).phase = "switching"
    BY <1>1, SetContR, ContKinds, NoContOK DEF SetCont
  <1> QED
    BY <1>1, <1>2, ProgramRollBackR, CommitProgramR, SetContR, ContKinds, ProgramsContOK DEF ProgramInstalled

LEMMA ProgramRestoreDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW restore, NEW rest, IsSeq(rest), NEW ok, U(w).program.on
  PROVE  WorldR(ProgramRestoreDone(w, i, restore, rest, ok), b)
  <1> DEFINE u == U(w)
             st == IF ~restore /\ ok
                   THEN LET w1 == MarkSwapped(w, i, TRUE)
                        IN [w |-> ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE),
                            p |-> Append(rest, Pending(Ticket(w1), i, TRUE, 0))]
                   ELSE IF restore THEN [w |-> MarkSwapped(w, i, FALSE), p |-> rest]
                   ELSE [w |-> w, p |-> rest]
  <1>1. WorldR(st.w, b) /\ IsSeq(st.p) /\ U(st.w).program.on /\ U(st.w).phase = u.phase
    BY MarkSwappedR, ProgramAskR, IsSeqAppend DEF TrackedU, U
  <1>2. WorldR(SetCont(st.w, NoCont), b) /\ SetCont(st.w, NoCont).d.cont.k = "none"
        /\ U(SetCont(st.w, NoCont)).program.on
    BY <1>1, SetContR, ContKinds, NoContOK DEF SetCont, U
  <1> HIDE DEF st
  <1> QED
    BY <1>1, <1>2, SetContR, ContKinds, ProgramsContOK, SettleR, ProgramRolledBackR DEF ProgramRestoreDone, st

LEMMA ProgramDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW outcome
  PROVE  WorldR(ProgramDone(w, ticket, outcome), b)
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
             u == U(w)
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFactsR, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>2. u.program.on /\ u.phase = "preparing" =>
          /\ WorldR(ProgramBuilt(w, (c.pending[at]).index, rest), b)
          /\ WorldR(ProgramDeclined(w), b)
    BY <1>1, ProgramBuiltR, ProgramDeclinedR
  <1>3. u.program.on /\ u.phase = "switching" =>
          WorldR(ProgramInstalled(w, (c.pending[at]).index, rest, outcome.k = "done"), b)
    BY <1>1, ProgramInstalledR
  <1>4. u.program.on =>
          WorldR(ProgramRestoreDone(w, (c.pending[at]).index, (c.pending[at]).restore, rest, outcome.k = "done"), b)
    BY <1>1, ProgramRestoreDoneR
  <1>5. WorldR(ProgramUnbuilt(w, rest), b)
    BY <1>1, ProgramUnbuiltR
  <1> HIDE DEF rest
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF ProgramDone, rest, U

LEMMA RecoverySettleR ==
  ASSUME NEW b, NEW w, WorldR(w, b), ~Preparing(w.d), U(w).phase # "trial"
  PROVE  WorldR(RecoverySettle(w), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
             w1 == IF u.rfailed \/ u.started = {} THEN SetU(w, "failed", TRUE) ELSE w
             w2 == Record(w1, u.te, [status |-> IF u.started # {} \/ "ServeUnstarted" \in Hazards
                                                THEN "serving" ELSE "released",
                                     mods |-> u.tmods, prev |-> "none", gen |-> 0])
             Op(s, h) == [w |-> Ask(s.w, [k |-> "publish", ticket |-> Ticket(s.w), host |-> h, epoch |-> u.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, 0))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.cont = w.d.cont /\ U(s.w).phase = u.phase
             st == Fold(u.rhosts, [w |-> Route(w2, u.te, Whole), p |-> << >>], Op)
  <1>1. WorldR(w2, b) /\ w2.d.cont = w.d.cont /\ U(w2).phase = u.phase
    BY SetUR, RecordR DEF UFields, SeqUFields, TrackedU, SetU, U
  <1>2. IsSeq(u.rhosts)
    BY WorldFactsR
  <1>3. FoldP([w |-> Route(w2, u.te, Whole), p |-> << >>])
    BY <1>1, RouteR, IsSeqEmpty DEF FoldP, U
  <1>4. \A acc : \A j \in 1..Len(u.rhosts) : FoldP(acc) => FoldP(Op(acc, u.rhosts[j]))
    BY AskR, IsSeqAppend DEF FoldP
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, w2, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. WorldR(Enter(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), "committed"), b)
    <2>1. WorldR(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), b)
          /\ SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]).d.cont.k = "publications"
      BY <1>5, PendingContOK, SetContR, ContKinds DEF FoldP, SetCont
    <2> QED
      BY <2>1, EnterR
  <1>7. WorldR(Settle(Enter(st.w, "committed")), b) /\ WorldR(Settle(Enter(w2, "abandoned")), b)
    BY <1>1, <1>5, EnterR, SettleR DEF FoldP
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>0, <1>6, <1>7 DEF RecoverySettle, st, w2, w1, Op

LEMMA RecoveryRestartDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW replica, NEW outcome
  PROVE  WorldR(RecoveryRestartDone(w, ticket, replica, outcome), b)
  <1> DEFINE c == w.d.cont
             u == U(w)
             rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
             w1 == IF outcome.k = "started"
                   THEN Send(SetU(w, "started", u.started \cup {[replica |-> replica, launch |-> outcome.launch]}),
                             [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te])
                   ELSE SetU(w, "rfailed", TRUE)
  <1>1. IsSeq(rest)
    <2>1. IsSeq(c.pending)
      BY WorldFactsR
    <2> HIDE DEF c
    <2> QED
      BY ONLY <2>1, FilterSeq, IsaM("blast")
  <1>2. WorldR(w1, b) /\ w1.d.cont = c /\ U(w1).phase = u.phase
    BY SetUR, SendR DEF UFields, SeqUFields, TrackedU, SetU, U, Send
  <1>3. c.k = "restarts" => c.k \notin {"spawns", "copies", "claims"} /\ u.phase # "trial"
    BY DEF WorldR, RollD, U
  <1>4. WorldR(SetCont(w1, NoCont), b) /\ SetCont(w1, NoCont).d.cont.k = "none" /\ U(SetCont(w1, NoCont)).phase = u.phase
    BY <1>2, SetContR, ContKinds, NoContOK DEF SetCont, U
  <1> HIDE DEF w1, rest
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, ContPendingR, RecoverySettleR DEF RecoveryRestartDone, w1, rest

LEMMA StartRecoveryR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), ~x.active, x.cont.k = "none",
         NEW input, input.k = "apply", ApplyOK(input), ApplyFactR(input)
  PROVE  WorldR(StartRecovery([d |-> x, out |-> << >>], input), ActBase(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
             b == ActBase(x, input)
             w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE]
             w2 == Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
             Op(s, r) == [w |-> Ask(s.w, [k |-> "restart", ticket |-> Ticket(s.w), replica |-> r.replica,
                                          epoch |-> input.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, r.replica))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ U(s.w) = U(w2) /\ s.w.d.cont = w2.d.cont
             st == Fold(input.replicas, [w |-> w2, p |-> << >>], Op)
  <1>0. WorldOK(w1) /\ w1.out = << >> /\ w1.d.active /\ w1.d.u = NewUpdate(input, x) /\ w1.d.ended = x.ended
        /\ w1.d.ticket = x.ticket /\ w1.d.cont = x.cont
    BY NewUpdateOK, IsSeqEmpty DEF WorldOK, DaemonOK, DFields
  <1>1. WorldR(w1, b) /\ U(w1).phase = "preparing"
    BY <1>0, ActivateR
  <1>2. WorldR(w2, b) /\ U(w2) = U(w1) /\ w2.d.cont = w1.d.cont
    BY <1>1, RecordR
  <1>3. IsSeq(input.replicas)
    BY DEF ApplyOK
  <1>4. FoldP([w |-> w2, p |-> << >>])
    BY <1>2, IsSeqEmpty DEF FoldP
  <1>5. \A acc : \A j \in 1..Len(input.replicas) : FoldP(acc) => FoldP(Op(acc, input.replicas[j]))
    BY AskR, IsSeqAppend DEF FoldP
  <1>6. FoldP(st)
    <2> HIDE DEF Op, FoldP, w2, w1
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>7. WorldR(st.w, b) /\ IsSeq(st.p) /\ U(st.w).phase = "preparing" /\ st.w.d.cont.k = "none"
    BY <1>0, <1>1, <1>2, <1>6 DEF FoldP
  <1>8. ContOK([NoCont EXCEPT !.k = "restarts", !.pending = st.p])
    BY <1>7, PendingContOK
  <1>9. [NoCont EXCEPT !.k = "restarts", !.pending = st.p].k = "restarts"
    BY DEF NoCont
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>7, <1>8, <1>9, SetContR, RecoverySettleR DEF StartRecovery, st, w2, w1, Op, w

LEMMA ApplyUpdateR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), NEW input, input.k = "apply", ApplyOK(input),
         InputFactR(x, input)
  PROVE  WorldR(ApplyUpdate([d |-> x, out |-> << >>], input), ActBase(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
             b == ActBase(x, input)
  <1>1. CASE x.active
    <2>1. b = x /\ ApplyUpdate(w, input) = w
      BY <1>1 DEF ActBase, ApplyUpdate
    <2> QED
      BY <2>1, BaseR
  <1>2. CASE ~x.active /\ input.form = "recovery"
    <2>1. ApplyUpdate(w, input) = StartRecovery(w, input)
      BY <1>2 DEF ApplyUpdate
    <2> QED
      BY <1>2, <2>1, StartRecoveryR DEF InputFactR
  <1>3. CASE ~x.active /\ input.form # "recovery"
    <2> DEFINE w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE,
                               !.d.retire = IF input.form = "epoch" THEN {} ELSE @]
               w2 == IF input.form = "epoch"
                     THEN Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
                     ELSE w1
    <2>0. WorldOK(w1) /\ w1.out = << >> /\ w1.d.active /\ w1.d.u = NewUpdate(input, x) /\ w1.d.ended = x.ended
          /\ w1.d.ticket = x.ticket /\ w1.d.cont = x.cont
      BY NewUpdateOK, IsSeqEmpty DEF WorldOK, DaemonOK, DFields
    <2>1. WorldR(w1, b) /\ U(w1).phase = "preparing"
      BY <1>3, <2>0, ActivateR DEF InputFactR
    <2>2. WorldR(w2, b) /\ U(w2).phase = "preparing"
      BY <2>1, RecordR
    <2>3. ApplyUpdate(w, input) = IF U(w2).program.on /\ "ProgramUncopied" \in Hazards THEN StartProgram(w2)
                                  ELSE IF input.form = "epoch" THEN PrepareEpoch(w2)
                                  ELSE PrepareGeneration(w2)
      BY <1>3 DEF ApplyUpdate
    <2> HIDE DEF w1, w2
    <2> QED
      BY <2>2, <2>3, StartProgramR, PrepareEpochR, PrepareGenerationR
  <1> QED
    BY <1>1, <1>2, <1>3

THEOREM ActR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), NEW input, InputOK(input), InputFactR(x, input)
  PROVE  WorldR(Act(x, input), ActBase(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
  <1>0. input.k # "apply" => ActBase(x, input) = x
    BY DEF ActBase
  <1>1. WorldR(w, x)
    BY BaseR
  <1>2. input.k \in InputKinds
    BY DEF InputOK
  <1>3. CASE input.k = "adopt"
    <2>1. WorldR([w EXCEPT !.d.recs = [y \in DOMAIN @ \cup DOMAIN input.recs |->
                                          IF y \in DOMAIN input.recs THEN input.recs[y] ELSE @[y]],
                            !.d.unavailable = @ \cup input.unavailable], x)
      <3>1. WorldOK([w EXCEPT !.d.recs = [y \in DOMAIN @ \cup DOMAIN input.recs |->
                                            IF y \in DOMAIN input.recs THEN input.recs[y] ELSE @[y]],
                              !.d.unavailable = @ \cup input.unavailable])
        BY IsSeqEmpty DEF WorldOK, DaemonOK, DFields
      <3> QED
        BY <1>1, <3>1, FrameR DEF U, DaemonOK, DFields
    <2> QED
      BY <1>0, <1>3, <2>1 DEF Act, RevisionInputs
  <1>4. CASE input.k = "apply"
    BY <1>4, ApplyUpdateR DEF Act, RevisionInputs, InputOK
  <1>5. CASE input.k = "advance"
    BY <1>0, <1>1, <1>5, AdvanceUpdaterR DEF Act, RevisionInputs, InputOK, InputFactR
  <1>6. CASE input.k = "commit"
    BY <1>0, <1>1, <1>6, CommitUpdateR DEF Act, RevisionInputs
  <1>7. CASE input.k = "rollback"
    BY <1>0, <1>1, <1>7, RollbackUpdateR DEF Act, RevisionInputs
  <1>8. CASE input.k = "threshold"
    <2>1. w.d.active /\ U(w).phase = "trial" => WorldR(Settle(RollBack(w, 0)), x)
      BY <1>1, RollBackR, SettleR
    <2> QED
      BY <1>0, <1>1, <1>8, <2>1 DEF Act, RevisionInputs
  <1>9. CASE input.k = "begin_trial"
    <2>1. WorldR([w EXCEPT !.d.trial = TRUE], x)
      BY <1>1, DFieldR DEF DFields
    <2> QED
      BY <1>0, <1>1, <1>9, <2>1 DEF Act, RevisionInputs
  <1>10. CASE input.k = "done"
    <2>1. WorldR([w EXCEPT !.d.refusals = @ + 1], x)
      BY <1>1, DFieldR DEF DFields
    <2>2. WorldR(HandleDone(w, input), x)
      BY <1>1, <1>10, HandleDoneR DEF InputOK, InputFactR
    <2> QED
      BY <1>0, <1>10, <2>1, <2>2 DEF Act, RevisionInputs
  <1>11. CASE input.k = "promote"
    BY <1>0, <1>1, <1>11, PromoteCmdR, ProgramAskR DEF Act, RevisionInputs
  <1>13. CASE input.k = "retain"
    BY <1>0, <1>1, <1>13, RetainR DEF Act, RevisionInputs, InputOK
  <1>14. CASE input.k \in RevisionInputs
    <2>1. DaemonOK(RevisionStep(x, input))
      BY <1>14, RevisionStepOK
    <2>2. WorldR([w EXCEPT !.d = RevisionStep(x, input)], x)
      <3>1. WorldOK([w EXCEPT !.d = RevisionStep(x, input)])
        BY <2>1, IsSeqEmpty DEF WorldOK
      <3> QED
        BY <1>1, <3>1, RevisionFrameR, FrameR DEF U
    <2>3. input.k \notin {"adopt", "apply", "advance", "commit", "rollback", "threshold", "begin_trial",
                          "done", "promote", "retain"}
      BY <1>14 DEF RevisionInputs
    <2>4. Act(x, input) = [[d |-> x, out |-> << >>] EXCEPT !.d = RevisionStep(x, input)]
      BY <1>14, <2>3 DEF Act
    <2> QED
      BY <1>0, <2>2, <2>3, <2>4
  <1>15. CASE input.k = "steer"
    BY <1>0, <1>1, <1>15, SteerUpdateR DEF Act, RevisionInputs
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13, <1>14, <1>15
    DEF InputKinds

LEMMA AbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(Abandon(w), b)
  <1> DEFINE u == U(w)
             w0 == SetU(w, "failed", TRUE)
             Op(x, n) == Cmd(x, n, "rollback")
             FoldP(x) == WorldR(x, b) /\ x.d = w0.d
  <1>0. w.d.active /\ u.trelaunchDue = {}
    BY DueEmptyR DEF WorldR, RollD
  <1>1. /\ WorldR(w0, b) /\ w0.d.active /\ w0.d.cont = w.d.cont
        /\ U(w0).phase = u.phase /\ U(w0).form = u.form /\ U(w0).program = u.program
        /\ U(w0).te = u.te /\ U(w0).targets = u.targets /\ U(w0).nodes = u.nodes
        /\ U(w0).trelaunchDue = u.trelaunchDue
    <2>1. "failed" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>2. WorldR(w0, b) /\ w0.d.active
      BY <1>0, <2>1, SetUR
    <2>3. w0.d.cont = w.d.cont /\ U(w0) = [u EXCEPT !.failed = TRUE] /\ DOMAIN u = UFields
      BY WorldFactsR DEF SetU, U, WorldR, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>2, <2>3 DEF UFields
  <1>2. IsSeq(u.nodes) /\ IsSeq(u.targets)
    BY WorldFactsR
  <1>3. FoldP(Fold(u.nodes, w0, Op))
    <2>1. \A acc : \A i \in 1..Len(u.nodes) : FoldP(acc) => FoldP(Op(acc, u.nodes[i]))
      BY <1>1, CmdR DEF FoldP
    <2>2. FoldP(w0)
      BY <1>1 DEF FoldP
    <2> HIDE DEF Op, FoldP, w0, u
    <2> QED
      BY ONLY <1>2, <2>1, <2>2, FoldInv, IsaM("blast")
  <1>4. CASE u.form # "epoch"
    <2> DEFINE w1 == IF u.program.on THEN w0 ELSE Fold(u.nodes, w0, Op)
    <2>1. WorldR(w1, b) /\ w1.d = w0.d
      BY <1>0, <1>1, <1>3 DEF FoldP
    <2>2. WorldR(Enter(w1, "abandoned"), b)
      BY <1>0, <1>1, <2>1, EnterR DEF U
    <2> QED
      BY <1>4, <2>2, SettleR DEF Abandon
  <1>5. CASE u.form = "epoch"
    <2> DEFINE w1 == StopAll(SetRec(w0, u.te, "status", "released"), u.targets)
               w2 == Enter(w1, "abandoned")
    <2>1. WorldR(w1, b) /\ U(w1) = U(w0) /\ w1.d.active /\ w1.d.cont = w.d.cont
      BY <1>1, <1>2, SetRecR, StopAllR
    <2>2. WorldR(w2, b)
      BY <1>0, <1>1, <2>1, EnterR
    <2> QED
      BY <1>5, <2>2, AbandonClaimsR DEF Abandon
  <1> QED
    BY <1>4, <1>5

