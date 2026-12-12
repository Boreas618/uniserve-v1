---------------------------- MODULE RouteInvariant ----------------------------
(***************************************************************************)
(* What the daemon routes to, through every operator of `Updater.tla`: an  *)
(* epoch the daemon routes requests to has an engine that started.         *)
(*                                                                         *)
(* `RouteOK` of the world `[d, out]` one input acts on: every epoch a      *)
(* "route" output names has an engine that is not absent (`LaunchedEpoch`), *)
(* and every restart asked names a replica that can start again; the       *)
(* update's serving engines started and execute their epoch, its targets   *)
(* and the launches it spawns execute its target epoch, so do the engines  *)
(* a recovery started, which started; a spawn continuation names one of    *)
(* the update's launches. The engines' lives (`eng`) are those of the      *)
(* state the input is taken in: no operator changes them. Every operator   *)
(* keeps `RouteOK` given what the input it acts on states (`InputS`): a    *)
(* report of a target serving comes from an engine that started, and a    *)
(* relaunch or a restart that ended `started` names the engine it started. *)
(***************************************************************************)
EXTENDS ConvergenceTypeInvariant

(* A relaunch starts the world again at the previous epoch it names.        *)
ASSUME RelaunchAssumption ==
    \A l \in DOMAIN Relaunch : Relaunch[l] \in Launches /\ Info[Relaunch[l]].epoch = Info[l].epoch

Launched(l) == l \in Launches /\ eng[l].life # "absent"
LaunchedEpoch(e) == \E l \in Launches : Info[l].epoch = e /\ eng[l].life # "absent"

OutOK(m) ==
    /\ m.k = "route" => LaunchedEpoch(m.epoch)
    /\ m.k = "restart" => m.replica \in DOMAIN Restarts

RouteUFields == {"started", "te", "launches", "form", "tserving", "phase", "back", "draining"}

UpdateRouted(u) ==
    /\ \A i \in DOMAIN u.nodes :
          /\ {"launch", "epoch"} \subseteq DOMAIN u.nodes[i]
          /\ Launched(u.nodes[i].launch) /\ Info[u.nodes[i].launch].epoch = u.nodes[i].epoch
    /\ \A j \in DOMAIN u.targets :
          /\ "launch" \in DOMAIN u.targets[j]
          /\ u.targets[j].launch \in Launches /\ Info[u.targets[j].launch].epoch = u.te
    /\ IsSeq(u.launches)
    /\ \A j \in DOMAIN u.launches : u.launches[j].launch \in Launches /\ Info[u.launches[j].launch].epoch = u.te
    /\ \A s \in u.started : Launched(s.launch) /\ Info[s.launch].epoch = u.te
    /\ \A j \in u.tserving : j \in DOMAIN u.targets /\ Launched(u.targets[j].launch)
    /\ u.form = "recovery" => \A r \in DOMAIN Restarts : Restarts[r] \in Launches /\ Info[Restarts[r]].epoch = u.te
    \* A program update is of the generation form.
    /\ u.program.on => u.form # "epoch"
    \* An epoch update switches only with targets (`Prepared`), drains its previous epoch only
    \* once a target serves, and is on trial only with a target serving: so its trial's routes
    \* name an epoch an engine of which started.
    /\ u.form = "epoch" /\ u.phase = "switching" /\ ~u.back => u.targets # << >>
    /\ u.form = "epoch" /\ u.draining /\ ~u.back => u.tserving # {}
    /\ u.form = "epoch" /\ u.phase = "trial" => u.tserving # {}

DaemonRouted(x) ==
    /\ UpdateRouted(x.u)
    /\ x.cont.k = "spawns" => x.active /\ x.cont.next \in DOMAIN x.u.launches

RouteOK(w) == DaemonRouted(w.d) /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
WorldS(w) == WorldOK(w) /\ RouteOK(w)
DaemonS(x) == DaemonOK(x) /\ DaemonRouted(x)

(* What the inputs the daemon takes state.                                  *)
EventFact(e) == e.k = "report" /\ e.r.k = "serving" => Launched(e.launch)
DoneFact(i) ==
    i.outcome.k = "started" =>
        /\ Launched(i.outcome.launch)
        /\ i.effect.k = "relaunch" => i.effect.launch \in DOMAIN Relaunch /\ i.outcome.launch = Relaunch[i.effect.launch]
        /\ i.effect.k = "restart" => i.effect.replica \in DOMAIN Restarts /\ i.outcome.launch = Restarts[i.effect.replica]
ApplyFact(i) ==
    /\ \A j \in DOMAIN i.nodes :
          /\ {"launch", "epoch"} \subseteq DOMAIN i.nodes[j]
          /\ Launched(i.nodes[j].launch) /\ Info[i.nodes[j].launch].epoch = i.nodes[j].epoch
    /\ IsSeq(i.launches)
    /\ \A j \in DOMAIN i.launches : i.launches[j].launch \in Launches /\ Info[i.launches[j].launch].epoch = i.te
    /\ i.form = "recovery" =>
          /\ \A r \in DOMAIN Restarts : Restarts[r] \in Launches /\ Info[Restarts[r]].epoch = i.te
          /\ \A j \in DOMAIN i.replicas : i.replicas[j].replica \in DOMAIN Restarts
InputS(i) ==
    /\ InputOK(i)
    /\ i.k = "apply" => ApplyFact(i)
    /\ i.k = "advance" => \A j \in 1..Len(i.events) : EventFact(i.events[j])
    /\ i.k = "done" => DoneFact(i)

-----------------------------------------------------------------------------
(* The first index of a sequence that satisfies a predicate.                *)

LEMMA FirstIndexProp ==
  ASSUME NEW s, IsSeq(s), NEW FoldP(_), FirstIndex(s, FoldP) # 0
  PROVE  FirstIndex(s, FoldP) \in DOMAIN s /\ FoldP(s[FirstIndex(s, FoldP)])
  <1>1. DOMAIN s = 1..Len(s) /\ Len(s) \in Nat
    BY IsSeqLen
  <1>2. \E i \in DOMAIN s : FoldP(s[i])
    BY DEF FirstIndex
  <1> DEFINE Q(i) == i \in DOMAIN s /\ FoldP(s[i])
  <1>3. PICK n \in Nat : Q(n)
    BY <1>1, <1>2
  <1> HIDE DEF Q
  <1>4. \E m \in Nat : Q(m) /\ \A k \in 0..(m - 1) : ~Q(k)
    BY <1>3, SmallestNatural
  <1> USE DEF Q
  <1>5. \E i \in DOMAIN s : FoldP(s[i]) /\ \A j \in 1..(i - 1) : ~FoldP(s[j])
    BY <1>1, <1>4
  <1> QED
    BY <1>2, <1>5 DEF FirstIndex

(* A sequence that is not empty has index 1, so no function of its domain   *)
(* is empty.                                                                *)
LEMMA NonEmptyDomain ==
  ASSUME NEW s, IsSeq(s), s # << >>
  PROVE  /\ DOMAIN s # {}
         /\ \A t : DOMAIN t = DOMAIN s => t # << >>
  <1>1. Len(s) \in Nat \ {0} /\ DOMAIN s = 1..Len(s)
    BY IsSeqTail, IsSeqLen
  <1>2. 1 \in DOMAIN s
    BY <1>1
  <1>3. DOMAIN << >> = {}
    BY IsSeqEmpty
  <1> QED
    BY <1>2, <1>3

-----------------------------------------------------------------------------
(* The continuations' kinds.                                                *)

LEMMA ContKinds ==
  /\ NoCont.k = "none"
  /\ \A p : ProgramsCont(p).k = "programs"
  /\ \A s, cu, er, f, t, st, aw : ClaimsCont(s, cu, er, f, t, st, aw).k = "claims"
  /\ \A kk, p : [NoCont EXCEPT !.k = kk, !.pending = p].k = kk
  /\ \A kk, nx, t : [NoCont EXCEPT !.k = kk, !.next = nx, !.ticket = t].k = kk
  /\ \A kk, hs, nx, t : [NoCont EXCEPT !.k = kk, !.hosts = hs, !.next = nx, !.ticket = t].k = kk
  BY DEF NoCont, ProgramsCont, ClaimsCont

-----------------------------------------------------------------------------
(* A world's fields, and the changes that keep it.                          *)

LEMMA WorldFactsS ==
  ASSUME NEW w, WorldS(w)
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
         /\ WorldOK(w) /\ RouteOK(w) /\ UpdateRouted(U(w))
  BY WorldFacts DEF WorldS, RouteOK, DaemonRouted, U

(* The conjuncts of `UpdateRouted` one by one, with the epochs they show    *)
(* launched. A step that needs one of them cites this lemma instead of      *)
(* expanding `UpdateRouted` beside `WorldFactsS`, whose conclusion and the  *)
(* whole definition together exceed what the backends prove in time.       *)
LEMMA RoutedFactsS ==
  ASSUME NEW w, WorldS(w)
  PROVE  LET u == U(w) IN
         /\ IsSeq(u.nodes) /\ IsSeq(u.targets) /\ IsSeq(u.launches)
         /\ \A i \in DOMAIN u.nodes :
               /\ {"launch", "epoch"} \subseteq DOMAIN u.nodes[i]
               /\ Launched(u.nodes[i].launch) /\ Info[u.nodes[i].launch].epoch = u.nodes[i].epoch
               /\ LaunchedEpoch(u.nodes[i].epoch)
         /\ \A j \in DOMAIN u.targets :
               /\ "launch" \in DOMAIN u.targets[j]
               /\ u.targets[j].launch \in Launches /\ Info[u.targets[j].launch].epoch = u.te
         /\ \A j \in DOMAIN u.launches :
               u.launches[j].launch \in Launches /\ Info[u.launches[j].launch].epoch = u.te
         /\ \A s \in u.started : Launched(s.launch) /\ Info[s.launch].epoch = u.te
         /\ \A j \in u.tserving : j \in DOMAIN u.targets /\ Launched(u.targets[j].launch)
         /\ (u.started # {} \/ u.tserving # {}) => LaunchedEpoch(u.te)
         /\ u.form = "recovery" => \A r \in DOMAIN Restarts : Restarts[r] \in Launches /\ Info[Restarts[r]].epoch = u.te
         /\ u.program.on => u.form # "epoch"
         /\ u.form = "epoch" /\ u.phase = "switching" /\ ~u.back => u.targets # << >>
         /\ u.form = "epoch" /\ u.draining /\ ~u.back => u.tserving # {}
         /\ u.form = "epoch" /\ u.phase = "trial" => u.tserving # {}
  <1> DEFINE u == U(w)
  <1>1. UpdateRouted(u) /\ IsSeq(u.nodes) /\ IsSeq(u.targets)
    BY WorldFactsS
  <1>2. \A i \in DOMAIN u.nodes :
          /\ {"launch", "epoch"} \subseteq DOMAIN u.nodes[i]
          /\ Launched(u.nodes[i].launch) /\ Info[u.nodes[i].launch].epoch = u.nodes[i].epoch
    BY <1>1 DEF UpdateRouted
  <1>3. \A i \in DOMAIN u.nodes : LaunchedEpoch(u.nodes[i].epoch)
    BY <1>2 DEF Launched, LaunchedEpoch
  <1>4. \A j \in u.tserving : j \in DOMAIN u.targets /\ Launched(u.targets[j].launch)
    BY <1>1 DEF UpdateRouted
  <1>5. \A j \in DOMAIN u.targets :
          /\ "launch" \in DOMAIN u.targets[j]
          /\ u.targets[j].launch \in Launches /\ Info[u.targets[j].launch].epoch = u.te
    BY <1>1 DEF UpdateRouted
  <1>6. \A s \in u.started : Launched(s.launch) /\ Info[s.launch].epoch = u.te
    BY <1>1 DEF UpdateRouted
  <1>7. (u.started # {} \/ u.tserving # {}) => LaunchedEpoch(u.te)
    <2> SUFFICES ASSUME u.started # {} \/ u.tserving # {} PROVE LaunchedEpoch(u.te)
      OBVIOUS
    <2>1. CASE u.started # {}
      <3>1. PICK s \in u.started : TRUE
        BY <2>1
      <3> QED
        BY <3>1, <1>6 DEF Launched, LaunchedEpoch
    <2>2. CASE u.tserving # {}
      <3>1. PICK j \in u.tserving : TRUE
        BY <2>2
      <3> QED
        BY <3>1, <1>4, <1>5 DEF Launched, LaunchedEpoch
    <2> QED
      BY <2>1, <2>2
  <1>8. /\ IsSeq(u.launches)
        /\ \A j \in DOMAIN u.launches :
              u.launches[j].launch \in Launches /\ Info[u.launches[j].launch].epoch = u.te
        /\ u.form = "recovery" => \A r \in DOMAIN Restarts : Restarts[r] \in Launches /\ Info[Restarts[r]].epoch = u.te
        /\ u.program.on => u.form # "epoch"
        /\ u.form = "epoch" /\ u.phase = "switching" /\ ~u.back => u.targets # << >>
        /\ u.form = "epoch" /\ u.draining /\ ~u.back => u.tserving # {}
        /\ u.form = "epoch" /\ u.phase = "trial" => u.tserving # {}
    BY <1>1 DEF UpdateRouted
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8

LEMMA PreviousRecordsSeqS ==
  ASSUME NEW w, WorldS(w)
  PROVE  IsSeq(PreviousRecords(w))
  BY PreviousRecordsSeq DEF WorldS

LEMMA RetireStepsSeqS ==
  ASSUME NEW w, WorldS(w), NEW retire
  PROVE  IsSeq(RetireSteps(w, retire))
  BY RetireStepsSeq DEF WorldS

(* A change that keeps what the routing facts read keeps them.             *)
LEMMA FrameS ==
  ASSUME NEW w, WorldS(w), NEW w2, WorldOK(w2), w2.out = w.out,
         U(w2).nodes = U(w).nodes, U(w2).targets = U(w).targets, U(w2).launches = U(w).launches,
         U(w2).started = U(w).started, U(w2).te = U(w).te, U(w2).form = U(w).form,
         U(w2).tserving = U(w).tserving, U(w2).phase = U(w).phase, U(w2).back = U(w).back,
         U(w2).draining = U(w).draining, U(w2).program.on = U(w).program.on,
         w2.d.cont.k = w.d.cont.k, w2.d.cont.next = w.d.cont.next, w2.d.active = w.d.active
  PROVE  WorldS(w2)
  BY DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

(* One field of the update replaced.                                        *)
LEMMA SetUShape ==
  ASSUME NEW w, WorldOK(w), NEW f \in UFields, NEW v
  PROVE  /\ U(SetU(w, f, v))[f] = v
         /\ \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
         /\ SetU(w, f, v).out = w.out /\ SetU(w, f, v).d.cont = w.d.cont
         /\ SetU(w, f, v).d.active = w.d.active
  BY DEF SetU, U, WorldOK, DaemonOK, UpdateOK, DFields

(* The daemon's state changes but for its update's routed fields, its       *)
(* continuation's kind and whether an update is active.                     *)
LEMMA DFieldS ==
  ASSUME NEW w, WorldS(w), NEW f \in DFields \ {"u", "cont", "retention", "active"}, NEW v
  PROVE  WorldS([w EXCEPT !.d[f] = v]) /\ U([w EXCEPT !.d[f] = v]) = U(w)
  <1>1. WorldOK([w EXCEPT !.d[f] = v])
    BY DFieldW DEF WorldS, DFields
  <1>2. /\ [w EXCEPT !.d[f] = v].out = w.out /\ [w EXCEPT !.d[f] = v].d.u = w.d.u
        /\ [w EXCEPT !.d[f] = v].d.cont = w.d.cont /\ [w EXCEPT !.d[f] = v].d.active = w.d.active
    BY DEF WorldS, WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>1, <1>2, FrameS DEF U

LEMMA SetUS ==
  ASSUME NEW w, WorldS(w), NEW f \in UFields \ (SeqUFields \cup RouteUFields), NEW v
  PROVE  /\ WorldS(SetU(w, f, v))
         /\ U(SetU(w, f, v)).nodes = U(w).nodes
  <1>1. WorldOK(SetU(w, f, v))
    BY SetUW DEF WorldS
  <1>2. \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
    BY SetUShape DEF WorldS
  <1>3. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "back", "draining", "program"} \subseteq UFields \ {f}
    BY DEF UFields, SeqUFields, RouteUFields
  <1>4. SetU(w, f, v).out = w.out /\ SetU(w, f, v).d.cont = w.d.cont /\ SetU(w, f, v).d.active = w.d.active
    BY SetUShape DEF WorldS
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, FrameS

LEMMA SetUSeqS ==
  ASSUME NEW w, WorldS(w), NEW f \in {"bystanders", "rhosts"}, NEW v, IsSeq(v)
  PROVE  WorldS(SetU(w, f, v))
  <1>1. WorldOK(SetU(w, f, v))
    BY SetUSeqW DEF WorldS
  <1>2. f \in UFields /\ {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "back", "draining", "program"} \subseteq UFields \ {f}
    BY DEF UFields
  <1>3. \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
    BY <1>2, SetUShape DEF WorldS
  <1>4. SetU(w, f, v).out = w.out /\ SetU(w, f, v).d.cont = w.d.cont /\ SetU(w, f, v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, FrameS

(* A program update stays of the generation form.                           *)
LEMMA SetUProgramS ==
  ASSUME NEW w, WorldS(w), NEW v, ProgramOK(v), v.on => U(w).form # "epoch"
  PROVE  /\ WorldS(SetU(w, "program", v)) /\ U(SetU(w, "program", v)).nodes = U(w).nodes
         /\ U(SetU(w, "program", v)).form = U(w).form
  <1>1. WorldOK(SetU(w, "program", v))
    BY SetUProgramW DEF WorldS
  <1>2. "program" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "program", v)).program = v
        /\ \A g \in UFields \ {"program"} : U(SetU(w, "program", v))[g] = U(w)[g]
        /\ SetU(w, "program", v).out = w.out /\ SetU(w, "program", v).d.cont = w.d.cont
        /\ SetU(w, "program", v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "back", "draining"}
          \subseteq UFields \ {"program"}
    BY DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

LEMMA SetUNodesS ==
  ASSUME NEW w, WorldS(w), NEW v, IsSeq(v),
         \A i \in DOMAIN v : /\ {"launch", "epoch"} \subseteq DOMAIN v[i]
                             /\ Launched(v[i].launch) /\ Info[v[i].launch].epoch = v[i].epoch
  PROVE  WorldS(SetU(w, "nodes", v))
  <1>1. WorldOK(SetU(w, "nodes", v))
    BY SetUSeqW DEF WorldS, UFields, SeqUFields
  <1>2. "nodes" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "nodes", v)).nodes = v
        /\ \A g \in UFields \ {"nodes"} : U(SetU(w, "nodes", v))[g] = U(w)[g]
        /\ SetU(w, "nodes", v).out = w.out /\ SetU(w, "nodes", v).d.cont = w.d.cont
        /\ SetU(w, "nodes", v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. /\ U(SetU(w, "nodes", v)).targets = U(w).targets
        /\ U(SetU(w, "nodes", v)).launches = U(w).launches
        /\ U(SetU(w, "nodes", v)).started = U(w).started
        /\ U(SetU(w, "nodes", v)).te = U(w).te
        /\ U(SetU(w, "nodes", v)).form = U(w).form
        /\ U(SetU(w, "nodes", v)).tserving = U(w).tserving
        /\ U(SetU(w, "nodes", v)).phase = U(w).phase
        /\ U(SetU(w, "nodes", v)).back = U(w).back
        /\ U(SetU(w, "nodes", v)).draining = U(w).draining
        /\ U(SetU(w, "nodes", v)).program = U(w).program
    BY <1>3 DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  \* Each conjunct of `UpdateRouted` reads its fields, which the setter keeps but one.
  <1>6. UpdateRouted(U(SetU(w, "nodes", v)))
    BY <1>3, <1>4, <1>5 DEF UpdateRouted
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF WorldS, RouteOK, DaemonRouted, U

LEMMA SetUTargetsS ==
  ASSUME NEW w, WorldS(w), NEW v, IsSeq(v),
         \A j \in DOMAIN v : /\ "launch" \in DOMAIN v[j]
                             /\ v[j].launch \in Launches /\ Info[v[j].launch].epoch = U(w).te,
         \A j \in U(w).tserving : j \in DOMAIN v /\ Launched(v[j].launch),
         U(w).targets # << >> => v # << >>
  PROVE  WorldS(SetU(w, "targets", v)) /\ U(SetU(w, "targets", v)).nodes = U(w).nodes
  <1>1. WorldOK(SetU(w, "targets", v))
    BY SetUSeqW DEF WorldS, UFields, SeqUFields
  <1>2. "targets" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "targets", v)).targets = v
        /\ \A g \in UFields \ {"targets"} : U(SetU(w, "targets", v))[g] = U(w)[g]
        /\ SetU(w, "targets", v).out = w.out /\ SetU(w, "targets", v).d.cont = w.d.cont
        /\ SetU(w, "targets", v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. /\ U(SetU(w, "targets", v)).nodes = U(w).nodes
        /\ U(SetU(w, "targets", v)).launches = U(w).launches
        /\ U(SetU(w, "targets", v)).started = U(w).started
        /\ U(SetU(w, "targets", v)).te = U(w).te
        /\ U(SetU(w, "targets", v)).form = U(w).form
        /\ U(SetU(w, "targets", v)).tserving = U(w).tserving
        /\ U(SetU(w, "targets", v)).phase = U(w).phase
        /\ U(SetU(w, "targets", v)).back = U(w).back
        /\ U(SetU(w, "targets", v)).draining = U(w).draining
        /\ U(SetU(w, "targets", v)).program = U(w).program
    BY <1>3 DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  \* Each conjunct of `UpdateRouted` reads its fields, which the setter keeps but one.
  <1>6. UpdateRouted(U(SetU(w, "targets", v)))
    BY <1>3, <1>4, <1>5 DEF UpdateRouted
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF WorldS, RouteOK, DaemonRouted, U

LEMMA SetUStartedS ==
  ASSUME NEW w, WorldS(w), NEW v, \A s \in v : Launched(s.launch) /\ Info[s.launch].epoch = U(w).te
  PROVE  WorldS(SetU(w, "started", v))
  <1>1. WorldOK(SetU(w, "started", v))
    BY SetUW DEF WorldS, UFields, SeqUFields
  <1>2. "started" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "started", v)).started = v
        /\ \A g \in UFields \ {"started"} : U(SetU(w, "started", v))[g] = U(w)[g]
        /\ SetU(w, "started", v).out = w.out /\ SetU(w, "started", v).d.cont = w.d.cont
        /\ SetU(w, "started", v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. /\ U(SetU(w, "started", v)).nodes = U(w).nodes
        /\ U(SetU(w, "started", v)).targets = U(w).targets
        /\ U(SetU(w, "started", v)).launches = U(w).launches
        /\ U(SetU(w, "started", v)).te = U(w).te
        /\ U(SetU(w, "started", v)).form = U(w).form
        /\ U(SetU(w, "started", v)).tserving = U(w).tserving
        /\ U(SetU(w, "started", v)).phase = U(w).phase
        /\ U(SetU(w, "started", v)).back = U(w).back
        /\ U(SetU(w, "started", v)).draining = U(w).draining
        /\ U(SetU(w, "started", v)).program = U(w).program
    BY <1>3 DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  \* Each conjunct of `UpdateRouted` reads its fields, which the setter keeps but one.
  <1>6. UpdateRouted(U(SetU(w, "started", v)))
    BY <1>3, <1>4, <1>5 DEF UpdateRouted
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, <1>6 DEF WorldS, RouteOK, DaemonRouted, U

(* A target reports serving: it joins the targets that serve.               *)
LEMMA SetUTservingS ==
  ASSUME NEW w, WorldS(w), NEW v, \A j \in v : j \in DOMAIN U(w).targets /\ Launched(U(w).targets[j].launch),
         U(w).tserving \subseteq v
  PROVE  WorldS(SetU(w, "tserving", v)) /\ U(SetU(w, "tserving", v)).nodes = U(w).nodes
  <1>1. WorldOK(SetU(w, "tserving", v))
    BY SetUW DEF WorldS, UFields, SeqUFields
  <1>2. "tserving" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "tserving", v)).tserving = v
        /\ \A g \in UFields \ {"tserving"} : U(SetU(w, "tserving", v))[g] = U(w)[g]
        /\ SetU(w, "tserving", v).out = w.out /\ SetU(w, "tserving", v).d.cont = w.d.cont
        /\ SetU(w, "tserving", v).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. {"nodes", "targets", "launches", "started", "te", "form", "phase", "back", "draining", "program"} \subseteq UFields \ {"tserving"}
    BY DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

(* An update turns back: what its routes depend on holds of it no more.     *)
LEMMA SetUBackS ==
  ASSUME NEW w, WorldS(w)
  PROVE  /\ WorldS(SetU(w, "back", TRUE)) /\ U(SetU(w, "back", TRUE)).back = TRUE
         /\ \A g \in UFields \ {"back"} : U(SetU(w, "back", TRUE))[g] = U(w)[g]
  <1>1. WorldOK(SetU(w, "back", TRUE))
    BY SetUW DEF WorldS, UFields, SeqUFields
  <1>2. "back" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "back", TRUE)).back = TRUE
        /\ \A g \in UFields \ {"back"} : U(SetU(w, "back", TRUE))[g] = U(w)[g]
        /\ SetU(w, "back", TRUE).out = w.out /\ SetU(w, "back", TRUE).d.cont = w.d.cont
        /\ SetU(w, "back", TRUE).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "draining", "program"}
          \subseteq UFields \ {"back"}
    BY DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

(* The previous epoch drains only with a target serving.                    *)
LEMMA SetUDrainingS ==
  ASSUME NEW w, WorldS(w), U(w).form = "epoch" /\ ~U(w).back => U(w).tserving # {}
  PROVE  /\ WorldS(SetU(w, "draining", TRUE))
         /\ \A g \in UFields \ {"draining"} : U(SetU(w, "draining", TRUE))[g] = U(w)[g]
  <1>1. WorldOK(SetU(w, "draining", TRUE))
    BY SetUW DEF WorldS, UFields, SeqUFields
  <1>2. "draining" \in UFields
    BY DEF UFields
  <1>3. /\ U(SetU(w, "draining", TRUE)).draining = TRUE
        /\ \A g \in UFields \ {"draining"} : U(SetU(w, "draining", TRUE))[g] = U(w)[g]
        /\ SetU(w, "draining", TRUE).out = w.out /\ SetU(w, "draining", TRUE).d.cont = w.d.cont
        /\ SetU(w, "draining", TRUE).d.active = w.d.active
    BY <1>2, SetUShape DEF WorldS
  <1>4. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "back", "program"}
          \subseteq UFields \ {"draining"}
    BY DEF UFields
  <1>5. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5 DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

LEMMA SetContS ==
  ASSUME NEW w, WorldS(w), NEW c, ContOK(c),
         c.k # "spawns" \/ (w.d.active /\ c.next \in DOMAIN U(w).launches)
  PROVE  WorldS(SetCont(w, c)) /\ U(SetCont(w, c)) = U(w) /\ SetCont(w, c).d.active = w.d.active
  <1>1. WorldOK(SetCont(w, c))
    BY SetContW DEF WorldS
  <1> QED
    BY <1>1 DEF WorldS, RouteOK, DaemonRouted, SetCont, U, WorldOK, DaemonOK, DFields

LEMMA ContFieldS ==
  ASSUME NEW w, WorldS(w), NEW f \in CFields \ {"k", "pending", "finish", "next"}, NEW v
  PROVE  WorldS([w EXCEPT !.d.cont[f] = v])
  <1>1. WorldOK([w EXCEPT !.d.cont[f] = v])
    BY ContFieldW DEF WorldS
  <1> QED
    BY <1>1 DEF WorldS, RouteOK, DaemonRouted, U, WorldOK, DaemonOK, ContOK, DFields, CFields

LEMMA ContPendingS ==
  ASSUME NEW w, WorldS(w), NEW v, IsSeq(v)
  PROVE  WorldS([w EXCEPT !.d.cont.pending = v])
  <1>1. WorldOK([w EXCEPT !.d.cont.pending = v])
    BY ContPendingW DEF WorldS
  <1> QED
    BY <1>1 DEF WorldS, RouteOK, DaemonRouted, U, WorldOK, DaemonOK, ContOK, DFields, CFields

LEMMA SetRetentionS ==
  ASSUME NEW w, WorldS(w), NEW r, RetentionOK(r)
  PROVE  WorldS([w EXCEPT !.d.retention = r]) /\ U([w EXCEPT !.d.retention = r]) = U(w)
  <1>1. WorldOK([w EXCEPT !.d.retention = r])
    BY SetRetentionW DEF WorldS
  <1> QED
    BY <1>1 DEF WorldS, RouteOK, DaemonRouted, U, WorldOK, DaemonOK, DFields

(* A change of the retention's fields that keeps it typed.                  *)
LEMMA RetentionFieldsS ==
  ASSUME NEW w, WorldS(w), NEW w2, WorldOK(w2), w2.out = w.out, w2.d.u = w.d.u, w2.d.cont = w.d.cont,
         w2.d.active = w.d.active
  PROVE  WorldS(w2)
  BY DEF WorldS, RouteOK, DaemonRouted

(* The retirement record's cursor, error and ticket changed, or the        *)
(* retirement ended with the epochs awaiting retirement changed: daemon     *)
(* fields no routing fact reads.                                            *)
LEMMA RetirementFieldsS ==
  ASSUME NEW w, WorldS(w), NEW a, NEW e, NEW t, NEW x
  PROVE  /\ WorldS([w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t])
         /\ WorldS([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x])
  <1> DEFINE w1 == [w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t]
             w2 == [w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x]
  <1>1. WorldOK(w1) /\ WorldOK(w2)
    BY RetirementFieldsW DEF WorldS
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsS
  <1>3. /\ w1.out = w.out /\ w1.d.u = w.d.u /\ w1.d.cont = w.d.cont /\ w1.d.active = w.d.active
        /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.cont = w.d.cont /\ w2.d.active = w.d.active
    BY <1>2 DEF DFields
  <1> QED
    BY <1>1, <1>3, RetentionFieldsS

-----------------------------------------------------------------------------
(* What the machine sends.                                                  *)

LEMMA SendS ==
  ASSUME NEW w, WorldS(w), NEW m, OutOK(m)
  PROVE  WorldS(Send(w, m)) /\ U(Send(w, m)) = U(w)
  <1>1. WorldOK(Send(w, m))
    BY SendW DEF WorldS
  <1>2. Len(w.out) \in Nat /\ IsSeq(w.out)
    BY IsSeqLen DEF WorldS, WorldOK
  <1>3. \A i \in 1..Len(Append(w.out, m)) : OutOK(Append(w.out, m)[i])
    BY <1>2, IsSeqAppend DEF WorldS, RouteOK
  <1>4. Send(w, m).d = w.d /\ Send(w, m).out = Append(w.out, m)
    BY DEF Send, WorldS, WorldOK
  <1> QED
    BY <1>1, <1>3, <1>4 DEF WorldS, RouteOK, U

LEMMA SendPlainS ==
  ASSUME NEW w, WorldS(w), NEW m, m.k \notin {"route", "restart"}
  PROVE  WorldS(Send(w, m)) /\ U(Send(w, m)) = U(w)
  BY SendS DEF OutOK

LEMMA AskS ==
  ASSUME NEW w, WorldS(w), NEW m, m.k \notin {"route", "restart"}
  PROVE  WorldS(Ask(w, m)) /\ U(Ask(w, m)) = U(w)
  <1> DEFINE w1 == [w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}]
  <1>1. WorldS(w1) /\ U(w1) = U(w)
    <2>1. WorldOK(w1)
      BY DEF WorldS, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>1 DEF WorldS, RouteOK, DaemonRouted, U, WorldOK, DaemonOK, DFields
  <1> QED
    BY <1>1, SendPlainS DEF Ask

LEMMA AskRestartS ==
  ASSUME NEW w, WorldS(w), NEW m, m.k = "restart", m.replica \in DOMAIN Restarts
  PROVE  WorldS(Ask(w, m)) /\ U(Ask(w, m)) = U(w)
  <1> DEFINE w1 == [w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}]
  <1>1. WorldS(w1) /\ U(w1) = U(w)
    <2>1. WorldOK(w1)
      BY DEF WorldS, WorldOK, DaemonOK, DFields
    <2> QED
      BY <2>1 DEF WorldS, RouteOK, DaemonRouted, U, WorldOK, DaemonOK, DFields
  <1>2. OutOK(m)
    BY DEF OutOK
  <1> QED
    BY <1>1, <1>2, SendS DEF Ask

LEMMA CmdS ==
  ASSUME NEW w, WorldS(w), NEW node, NEW kind, kind \notin {"route", "restart"}
  PROVE  WorldS(Cmd(w, node, kind)) /\ U(Cmd(w, node, kind)) = U(w)
  BY SendPlainS DEF Cmd

LEMMA RollbackCmdS ==
  ASSUME NEW w, WorldS(w), NEW node, NEW untrusted
  PROVE  WorldS(RollbackCmd(w, node, untrusted)) /\ U(RollbackCmd(w, node, untrusted)) = U(w)
  BY SendPlainS DEF RollbackCmd

LEMMA SwitchCmdS ==
  ASSUME NEW w, WorldS(w), NEW node, NEW g
  PROVE  WorldS(SwitchCmd(w, node, g)) /\ U(SwitchCmd(w, node, g)) = U(w)
  BY SendPlainS DEF SwitchCmd

LEMMA PromoteCmdS ==
  ASSUME NEW w, WorldS(w), NEW node, NEW recompute, NEW grow
  PROVE  WorldS(PromoteCmd(w, node, recompute, grow)) /\ U(PromoteCmd(w, node, recompute, grow)) = U(w)
  BY SendPlainS DEF PromoteCmd

LEMMA DrainCmdS ==
  ASSUME NEW w, WorldS(w), NEW node, NEW epoch, NEW shrink, NEW lend
  PROVE  WorldS(DrainCmd(w, node, epoch, shrink, lend)) /\ U(DrainCmd(w, node, epoch, shrink, lend)) = U(w)
  BY SendPlainS DEF DrainCmd

LEMMA StopS ==
  ASSUME NEW w, WorldS(w), NEW l
  PROVE  WorldS(Stop(w, l)) /\ U(Stop(w, l)) = U(w)
  BY AskS DEF Stop

LEMMA RouteS ==
  ASSUME NEW w, WorldS(w), NEW e, LaunchedEpoch(e), NEW share
  PROVE  WorldS(Route(w, e, share)) /\ U(Route(w, e, share)) = U(w)
  <1>1. OutOK([k |-> "route", epoch |-> e, share |-> share])
    BY DEF OutOK
  <1> QED
    BY <1>1, SendS DEF Route

LEMMA ClaimAskS ==
  ASSUME NEW w, WorldS(w), NEW s
  PROVE  WorldS(ClaimAsk(w, s)) /\ U(ClaimAsk(w, s)) = U(w)
  BY AskS DEF ClaimAsk

LEMMA ProgramAskS ==
  ASSUME NEW w, WorldS(w), NEW launch, NEW build, NEW restore
  PROVE  WorldS(ProgramAsk(w, launch, build, restore)) /\ U(ProgramAsk(w, launch, build, restore)) = U(w)
  BY AskS DEF ProgramAsk

LEMMA SpawnAskS ==
  ASSUME NEW w, WorldS(w), NEW launch
  PROVE  WorldS(SpawnAsk(w, launch)) /\ U(SpawnAsk(w, launch)) = U(w)
  BY AskS DEF SpawnAsk

LEMMA HoldSanitizerAskS ==
  ASSUME NEW w, WorldS(w), NEW launch, NEW held
  PROVE  WorldS(HoldSanitizerAsk(w, launch, held)) /\ U(HoldSanitizerAsk(w, launch, held)) = U(w)
  BY AskS DEF HoldSanitizerAsk
-----------------------------------------------------------------------------
(* Epoch records, phases, the end of an update.                             *)

LEMMA RecordS ==
  ASSUME NEW w, WorldS(w), NEW e, NEW r
  PROVE  WorldS(Record(w, e, r)) /\ U(Record(w, e, r)) = U(w)
  <1>1. WorldOK(Record(w, e, r))
    BY RecordW DEF WorldS
  <1> QED
    BY <1>1 DEF WorldS, RouteOK, DaemonRouted, Record, U, WorldOK, DaemonOK, DFields

LEMMA SetRecS ==
  ASSUME NEW w, WorldS(w), NEW e, NEW f, NEW v
  PROVE  WorldS(SetRec(w, e, f, v)) /\ U(SetRec(w, e, f, v)) = U(w)
  BY RecordS DEF SetRec

LEMMA RecordOpsS ==
  ASSUME NEW w, WorldS(w), NEW e
  PROVE  /\ WorldS(Switched(w, e)) /\ WorldS(CommittedRec(w, e)) /\ WorldS(RolledBackRec(w, e))
         /\ WorldS(ReleasedRec(w, e))
         /\ U(Switched(w, e)) = U(w) /\ U(CommittedRec(w, e)) = U(w) /\ U(RolledBackRec(w, e)) = U(w)
         /\ U(ReleasedRec(w, e)) = U(w)
  BY RecordS, SetRecS DEF Switched, CommittedRec, RolledBackRec, ReleasedRec

LEMMA OnRecordsS ==
  ASSUME NEW w, WorldS(w), NEW es, IsSeq(es), NEW op \in {"switched", "committed", "rolled_back", "released"}
  PROVE  WorldS(OnRecords(w, es, op)) /\ U(OnRecords(w, es, op)) = U(w)
  <1> DEFINE Op(x, e) == CASE op = "switched" -> Switched(x, e)
                           [] op = "committed" -> CommittedRec(x, e)
                           [] op = "rolled_back" -> RolledBackRec(x, e)
                           [] op = "released" -> ReleasedRec(x, e)
             FoldP(x) == WorldS(x) /\ U(x) = U(w)
  <1>1. \A acc : \A i \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[i]))
    BY RecordOpsS DEF FoldP
  <1>2. FoldP(Fold(es, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF OnRecords, FoldP

LEMMA SettleS ==
  ASSUME NEW w, WorldS(w)
  PROVE  WorldS(Settle(w))
  <1>1. WorldOK(Settle(w))
    BY SettleW DEF WorldS
  <1>2. UpdateRouted(NoUpdate)
    BY IsSeqEmpty DEF UpdateRouted, NoUpdate, NoProgram
  <1> QED
    BY <1>1, <1>2 DEF WorldS, RouteOK, DaemonRouted, Settle, U, WorldOK, DaemonOK, DFields

(* An epoch update switches forward only with targets and enters its trial  *)
(* only with a target serving.                                              *)
LEMMA EnterS ==
  ASSUME NEW w, WorldS(w), NEW phase,
         U(w).form = "epoch" /\ phase = "switching" /\ ~U(w).back => U(w).targets # << >>,
         U(w).form = "epoch" /\ phase = "trial" => U(w).tserving # {}
  PROVE  /\ WorldS(Enter(w, phase)) /\ U(Enter(w, phase)).nodes = U(w).nodes
         /\ U(Enter(w, phase)).phase = phase
         /\ \A g \in UFields \ {"phase", "acked"} : U(Enter(w, phase))[g] = U(w)[g]
  <1>1. WorldOK(Enter(w, phase))
    BY EnterW DEF WorldS
  <1>2. /\ U(Enter(w, phase)).phase = phase
        /\ \A g \in UFields \ {"phase", "acked"} : U(Enter(w, phase))[g] = U(w)[g]
        /\ Enter(w, phase).out = w.out /\ Enter(w, phase).d.cont = w.d.cont
        /\ Enter(w, phase).d.active = w.d.active
    BY DEF Enter, U, WorldS, WorldOK, DaemonOK, UpdateOK, DFields, UFields
  <1>3. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "back", "draining", "program"}
          \subseteq UFields \ {"phase", "acked"}
    BY DEF UFields
  <1>4. UpdateRouted(U(w)) /\ (w.d.cont.k = "spawns" => w.d.active /\ w.d.cont.next \in DOMAIN U(w).launches)
        /\ \A i \in 1..Len(w.out) : OutOK(w.out[i])
    BY DEF WorldS, RouteOK, DaemonRouted, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF WorldS, RouteOK, DaemonRouted, UpdateRouted, U

(* A revision input changes the revisions alone.                            *)
LEMMA RevisionFrameS ==
  ASSUME NEW x, DaemonOK(x), NEW input, input.k \in RevisionInputs
  PROVE  LET y == RevisionStep(x, input)
         IN y.u = x.u /\ y.cont = x.cont /\ y.active = x.active /\ y.ended = x.ended /\ y.ticket = x.ticket
  <1> DEFINE Same(y, z) == z.u = y.u /\ z.cont = y.cont /\ z.active = y.active /\ z.ended = y.ended
                          /\ z.ticket = y.ticket
  <1>1. \A y, n, r : DaemonOK(y) => Same(y, SetRev(y, n, r)) /\ DaemonOK(SetRev(y, n, r))
    BY DEF DaemonOK, SetRev, DFields
  <1>2. \A y : DaemonOK(y) => Same(y, Prune(y))
    BY DEF DaemonOK, Prune, DFields
  <1>3. \A y, v : DaemonOK(y) => Same(y, [y EXCEPT !.cur = v]) /\ Same(y, [y EXCEPT !.revs = v])
                                 /\ DaemonOK([y EXCEPT !.cur = v])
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

(* The flags a trial begins with: they change no field the route facts     *)
(* read.                                                                    *)
LEMMA TrialFlagsS ==
  ASSUME NEW w, WorldS(w)
  PROVE  LET x == [w EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE]
         IN  WorldS(x) /\ U(x).form = U(w).form /\ U(x).tserving = U(w).tserving
  <1> DEFINE x == [w EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE]
  <1>0. WorldOK(w) /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN U(w) = UFields
    BY WorldFactsS
  <1>1. WorldOK(x)
    BY <1>0 DEF WorldOK, DaemonOK, UpdateOK, DFields, UFields
  <1>2. /\ x.out = w.out /\ x.d.cont = w.d.cont /\ x.d.active = w.d.active
        /\ U(x) = [U(w) EXCEPT !.trialBegan = TRUE, !.commitAsked = FALSE]
    BY <1>0 DEF DFields, U
  <1>3. {"nodes", "targets", "launches", "started", "te", "form", "tserving", "phase", "back", "draining",
         "program"} \subseteq UFields
    BY DEF UFields
  <1>4. /\ U(x).nodes = U(w).nodes /\ U(x).targets = U(w).targets /\ U(x).launches = U(w).launches
        /\ U(x).started = U(w).started /\ U(x).te = U(w).te /\ U(x).form = U(w).form
        /\ U(x).tserving = U(w).tserving /\ U(x).phase = U(w).phase /\ U(x).back = U(w).back
        /\ U(x).draining = U(w).draining /\ U(x).program = U(w).program
    BY <1>0, <1>2, <1>3
  <1> QED
    BY <1>1, <1>2, <1>4, FrameS
