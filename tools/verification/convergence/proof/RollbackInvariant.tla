--------------------------- MODULE RollbackInvariant ---------------------------
(***************************************************************************)
(* What the daemon's rollbacks and commits leave, through every operator   *)
(* of `Updater.tla`: the daemon side of C2's `NoNewAfterRollback` and      *)
(* `ReleasedAfterCommit`.                                                  *)
(*                                                                         *)
(* `RollD` of a daemon state with what it sent so far: a generation        *)
(* update going back counts an engine back only once the engine is safe    *)
(* (`Safe`: it ended, or runs the generation it kept and will switch to no *)
(* other); an epoch update counts a target proven only once it is dead or  *)
(* revoked (`Dead`), and its rollback ends only once every target it      *)
(* stops is (`Leaving`: all but those that keep serving a replica the      *)
(* rollback could not return), and its claims, when it keeps a target,     *)
(* have a step, so they end only on a later input (`StayOK`); a commit     *)
(* command goes out only once the commit is decided. `RollRel` adds        *)
(* what relates a world to the state `d` the input is taken in: a switch   *)
(* goes out only from a preparation, an update that stays active keeps its *)
(* identity, its targets and its serving engines, and an update that ends  *)
(* rolled back in the input ended so with what `Convergence.tla` records   *)
(* of `d` (`rolled`, `rolledGens`) safe. The engines (`eng`) and their     *)
(* commands (`cmds`) are those of the state the input is taken in.         *)
(***************************************************************************)
EXTENDS ConvergenceTypeInvariant

(* Each launch's kind: the plan's targets are of kind "target", and a       *)
(* relaunch starts a launch of kind "relaunch".                             *)
ASSUME KindAssumption ==
    /\ \A l \in DOMAIN Relaunch : Relaunch[l] \in Launches /\ Info[Relaunch[l]].kind = "relaunch"

Safe(l) ==
    \/ ~Alive(l)
    \/ /\ eng[l].gst \in {"steady", "preparing", "prepared"}
       /\ \A j \in 1..Len(cmds[l]) : cmds[l][j].k # "switch"
SafeOut(l, out) == ~Alive(l) \/ (Safe(l) /\ \A i \in 1..Len(out) : out[i].k = "switch" => out[i].to # l)
Dead(l) == ~Alive(l)
(* A generation the update recorded for an engine: none yet, or one the     *)
(* engine numbered and does not run.                                        *)
NodeGenOK(l, g) == g = 0 \/ (g \in Nat /\ g <= eng[l].numbered /\ g # eng[l].gen)
GenOK(n) == NodeGenOK(n.launch, n.gen)
GenOn(x) == x.active /\ x.u.form = "generation" /\ ~x.u.program.on
(* An update of the generation form, a program update included: a program   *)
(* update's engines prepare nothing, so their generations stay as the apply  *)
(* states them until a decline makes it a generation update.                 *)
GenForm(x) == x.active /\ x.u.form = "generation"
EpochOn(x) == x.active /\ x.u.form = "epoch"
TL(u) == {u.targets[j].launch : j \in DOMAIN u.targets}
(* The targets a rollback stops: every target but those that keep serving a *)
(* replica whose previous engine did not start again (`tstaying`).          *)
Leaving(u) == TL(u) \ u.tstaying
NL(u) == {u.nodes[i].launch : i \in DOMAIN u.nodes}
Decided(x) == x.active /\ x.u.phase = "committed"
(* The commands that name the update that sends them.                       *)
GenCmd == {"prepare", "switch", "commit", "rollback", "grow"}
CommitSent(out) == \E i \in 1..Len(out) : out[i].k = "commit"
LastEnd(x) == x.ended[Len(x.ended)]
RolledUpdate(x) == x.active /\ x.u.phase = "rolled_back"
(* The continuation of a preparation: its copies, its spawns, or the claims *)
(* of the target epoch.                                                     *)
Preparing(x) == x.cont.k \in {"spawns", "copies", "sanitizers"} \/ (x.cont.k = "claims" /\ x.cont.finish.k = "prepare")


(* The facts of one daemon state `x` with the outputs `out` sent so far     *)
(* (`RollD`), in groups that each take the fields they read as arguments:  *)
(* a change that keeps a group's arguments keeps the group by congruence,   *)
(* and a change of one field opens only the groups that read it.           *)

\* The daemon's own bookkeeping: its next ticket, its ends, nothing in flight while idle.
BaseOK(ticket, ended, active, ck, phase) ==
    /\ ticket \in Nat \ {0}
    /\ IsSeq(ended)
    /\ ~active => ck = "none" /\ phase = "committed"

\* The update's serving engines are no targets; its targets are targets or relaunches of them;
\* the launches it spawns are targets; no target is at a serving engine's launch (a relaunch
\* starts a launch no engine was started at).
KindsOK(nodes, targets, launches) ==
    /\ \A i \in DOMAIN nodes : nodes[i].launch \in Launches /\ Info[nodes[i].launch].kind # "target"
    /\ \A i \in DOMAIN nodes : {"gen", "launch"} \subseteq DOMAIN nodes[i]
    /\ \A j \in DOMAIN targets :
          targets[j].launch \in Launches /\ Info[targets[j].launch].kind \in {"target", "relaunch"}
    /\ \A i \in DOMAIN nodes : \A j \in DOMAIN targets : nodes[i].launch # targets[j].launch
    /\ \A j \in DOMAIN targets : "launch" \in DOMAIN targets[j]
    /\ IsSeq(launches)
    /\ \A j \in DOMAIN launches : launches[j].launch \in Launches /\ Info[launches[j].launch].kind = "target"

\* An update of the generation form not yet committed records, for each engine, a generation
\* the engine numbered and does not run.
GensOK(gen, phase, nodes) == gen /\ phase # "committed" => \A i \in DOMAIN nodes : GenOK(nodes[i])

\* A target is started again only by an epoch update on trial or switching, once it was proven
\* ended; the start ends before the rollback's claims begin (`ProgressRollback`) or the commit
\* (`ProgressTrial`).
DueOK(due, targets, texited, form, phase) ==
    /\ \A j \in due : j \in DOMAIN targets /\ targets[j].launch \in texited
    /\ due # {} => form = "epoch" /\ phase \in {"trial", "switching"}

\* The phases and the continuation that goes with them: `ck`, `cfk` and `cnext` are the
\* continuation's kind, the kind of what its claims finish and its next spawn. An update on trial
\* goes forward, an update going back never commits, and a recovery's starts are awaited only
\* while it prepares: never once it switches, is on trial or committed, nor going back. A
\* rollback's claims start only once its targets drain (`tdraining`), so no target is kept
\* serving a replica (`ServeOn`) while they run.
PhaseOK(epoch, form, on, phase, back, ck, cfk, cnext, launches, tdraining) ==
    /\ phase = "preparing" => ~back
    /\ back => phase # "committed"
    /\ (ck \in {"spawns", "copies", "sanitizers"} \/ (ck = "claims" /\ cfk = "prepare")) => phase \in {"preparing", "abandoned"}
    /\ phase = "trial" => ck = "none" /\ ~back
    /\ ck = "restarts" => phase \notin {"committed", "switching", "trial"} /\ ~back
    /\ on => form = "generation"
    /\ ck = "spawns" => cnext \in DOMAIN launches
    /\ ck = "claims" /\ cfk = "rollback" => epoch /\ back /\ tdraining

\* A generation update going back counts an engine back only once it is safe.
SafeOK(gen, phase, back, acked, nodes, out) ==
    /\ gen /\ phase = "switching" /\ back => \A i \in acked : i \in DOMAIN nodes /\ SafeOut(nodes[i].launch, out)
    /\ gen /\ phase = "rolled_back" => \A i \in DOMAIN nodes : SafeOut(nodes[i].launch, out)

\* An epoch update's targets counted proven ended are dead; it ends rolled back only with every
\* target it stops (`tl`, `Leaving`) proven ended, and its rollback's claims await the targets not
\* yet proven (`open`).
\* `cstopped`, `cticket` and `cawaiting` are the claims' stopped engines, ticket and awaited ends.
DeadOK(epoch, phase, texited, tl, ck, cfk, cstopped, cticket, cawaiting, due, open) ==
    /\ epoch => \A l \in texited : Dead(l)
    /\ epoch /\ phase = "rolled_back" => tl \subseteq texited
    /\ epoch /\ ck = "claims" /\ cfk = "rollback" =>
          /\ cstopped = tl
          /\ cticket # 0 => tl \subseteq texited
          /\ cticket = 0 => open \subseteq cawaiting
          /\ due = {}

\* A commit command goes out only once the commit is decided.
CommitOK(active, decision, out) == active /\ CommitSent(out) => decision

\* An update that keeps targets serving a replica (`staying`) has targets, and a rollback's claims
\* (`ck`, `cfk`) that keep one have a step (`csteps`): they keep its scopes on every host of the
\* update. The claims' first step goes out as they begin, so the input that keeps a target, which
\* may also begin them, does not also end them: they end once a later input answered their last
\* step.
StayOK(staying, targets, ck, cfk, csteps) ==
    /\ staying # {} => DOMAIN targets # {}
    /\ ck = "claims" /\ cfk = "rollback" /\ staying # {} => DOMAIN csteps # {}

RollD(x, out) ==
    /\ BaseOK(x.ticket, x.ended, x.active, x.cont.k, x.u.phase)
    /\ KindsOK(x.u.nodes, x.u.targets, x.u.launches)
    /\ GensOK(GenForm(x), x.u.phase, x.u.nodes)
    /\ DueOK(x.u.trelaunchDue, x.u.targets, x.u.texited, x.u.form, x.u.phase)
    /\ PhaseOK(EpochOn(x), x.u.form, x.u.program.on, x.u.phase, x.u.back, x.cont.k, x.cont.finish.k,
               x.cont.next, x.u.launches, x.u.tdraining)
    /\ SafeOK(GenOn(x), x.u.phase, x.u.back, x.u.acked, x.u.nodes, out)
    /\ DeadOK(EpochOn(x), x.u.phase, x.u.texited, Leaving(x.u), x.cont.k, x.cont.finish.k, x.cont.stopped,
              x.cont.ticket, x.cont.awaiting, x.u.trelaunchDue, Unproven(x.u, x.cont.stopped))
    /\ CommitOK(x.active, Decided(x), out)
    /\ StayOK(x.u.tstaying, x.u.targets, x.cont.k, x.cont.finish.k, x.cont.steps)

(* What relates a world to the state `b` the input's operators start from: *)
(* the state the input is taken in, or for an apply the state that the      *)
(* update's activation leaves. With no update active nothing ends; a       *)
(* commit sent is of an update that ends committed with this input. An     *)
(* epoch update rolled back keeps serving only the targets it kept before   *)
(* this input (`staying`), and one that ends rolled back with it ended with *)
(* every target it stops dead. As `RollD`, it takes the fields of the world *)
(* it reads as arguments.                                                   *)
RelOK(b, active, ended, phase, n, form, gen, tl, texited, staying, nodes, out) ==
    /\ active => b.active
    /\ ~b.active => ended = b.ended
    /\ b.active /\ b.u.phase = "committed" /\ active => phase = "committed"
    /\ CommitSent(out) /\ ~active => b.active /\ ended # << >> /\ ended[Len(ended)][2] = "committed"
    /\ (\E i \in 1..Len(out) : out[i].k = "switch") => b.active /\ b.u.phase = "preparing"
    /\ active /\ phase = "preparing" => b.u.phase = "preparing"
    /\ b.active /\ active =>
          /\ n = b.u.n /\ form = b.u.form /\ TL(b.u) \subseteq tl \cup texited
          /\ GenOn(b) => gen
          /\ form = "epoch" /\ phase = "rolled_back" => staying \subseteq b.u.tstaying \cup texited
          /\ b.u.form = "generation" => /\ DOMAIN nodes = DOMAIN b.u.nodes
                                        /\ \A i \in DOMAIN b.u.nodes : nodes[i].launch = b.u.nodes[i].launch
    /\ \A i \in 1..Len(out) : out[i].k = "switch" => out[i].to \in NL(b.u)
    /\ \A i \in 1..Len(out) : out[i].k \in GenCmd => b.active /\ out[i].n = b.u.n
    /\ b.active /\ ~active /\ ended # << >> /\ ended[Len(ended)] = <<b.u.n, "rolled_back">> =>
          /\ b.u.phase # "committed"
          /\ b.u.form = "epoch" => \A l \in Leaving(b.u) : Dead(l)
          /\ GenOn(b) => \A i \in DOMAIN b.u.nodes : SafeOut(b.u.nodes[i].launch, out)

RollRel(w, b) ==
    RelOK(b, w.d.active, w.d.ended, U(w).phase, U(w).n, U(w).form, GenOn(w.d), TL(U(w)), U(w).texited,
          U(w).tstaying, U(w).nodes, w.out)

WorldR(w, b) == WorldOK(w) /\ RollD(w.d, w.out) /\ RollRel(w, b)

\* The update's fields the groups read beside its engines, targets and program.
TrackedU == {"n", "form", "phase", "back", "acked", "texited", "launches", "trelaunchDue", "prevExited",
             "tdraining", "tstaying"}

------------------------------------------------------------------------(* The generation commands are named alike everywhere below.               *)
USE DEF GenCmd
(* The targets a rollback stops are read through the targets and those kept. *)
USE DEF Leaving

-----
(* A world's facts.                                                         *)

LEMMA WorldFactsR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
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
         /\ WorldOK(w) /\ RollD(w.d, w.out) /\ RollRel(w, b)
  BY WorldFacts DEF WorldR

LEMMA PreviousRecordsSeqR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  IsSeq(PreviousRecords(w))
  BY PreviousRecordsSeq DEF WorldR

LEMMA RetireStepsSeqR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW retire
  PROVE  IsSeq(RetireSteps(w, retire))
  BY RetireStepsSeq DEF WorldR

(* A finite set with an element sorts into a sequence with an element: its *)
(* last step appends to the sequence the steps before it built.            *)
LEMMA SortedNonEmpty ==
  ASSUME NEW S, IsFiniteSet(S), S # {}
  PROVE  IsSeq(Sorted(S)) /\ Len(Sorted(S)) \in Nat \ {0}
  <1> DEFINE Op(st, i) == LET m == CHOOSE x \in st.rem : \A y \in st.rem : x <= y
                          IN [seq |-> Append(st.seq, m), rem |-> st.rem \ {m}]
             base == [seq |-> << >>, rem |-> S]
             n == Cardinality(S)
  <1>1. n \in Nat /\ n # 0
    BY FS_CardinalityType, FS_EmptySet
  <1>2. \E f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
               /\ FoldRange(n, base, Op) = f[n]
    <2> HIDE DEF Op, base, n
    <2> QED
      BY ONLY <1>1, FoldRangeDef, IsaM("blast")
  <1>3. PICK f : /\ f = [i \in 0..n |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                 /\ FoldRange(n, base, Op) = f[n]
    <2> HIDE DEF Op, base, n
    <2> QED
      BY ONLY <1>2, IsaM("blast")
  \* The steps read with `Op` opaque: `f`'s recursion alone, then one step's record.
  <1> HIDE DEF Op, base, n
  \* Every step's sequence is a sequence: the base's is empty, and each step appends.
  <1> DEFINE Q(k) == k \in 0..n => IsSeq(f[k].seq)
  <1>4. Q(0)
    <2>1. f[0] = base
      BY <1>1, <1>3
    <2> QED
      BY <2>1, IsSeqEmpty DEF Q, base
  <1>5. \A k \in Nat : Q(k) => Q(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, Q(k), k + 1 \in 0..n PROVE IsSeq(f[k + 1].seq)
      BY DEF Q
    <2>1. k \in 0..n /\ k + 1 # 0
      BY <1>1
    <2>2. f[k + 1] = Op(f[k], k + 1)
      BY <1>3, <2>1
    <2>3. IsSeq(f[k].seq)
      BY <2>1 DEF Q
    <2>4. Op(f[k], k + 1).seq = Append(f[k].seq, CHOOSE x \in f[k].rem : \A y \in f[k].rem : x <= y)
      BY DEF Op
    <2> QED
      BY <2>2, <2>3, <2>4, IsSeqAppend
  <1>6. \A k \in Nat : Q(k)
    <2> HIDE DEF Q
    <2> QED
      BY ONLY <1>4, <1>5, NatInduction, IsaM("blast")
  <1>7. n - 1 \in Nat /\ n - 1 \in 0..n /\ n \in 0..n /\ n # 0
    BY <1>1
  <1>7a. IsSeq(f[n - 1].seq)
    BY <1>6, <1>7 DEF Q
  <1>7b. f[n] = Op(f[n - 1], n)
    BY <1>3, <1>7
  <1>8. Sorted(S) = Op(f[n - 1], n).seq
    BY <1>3, <1>7b DEF Sorted, Op, base, n
  <1>9. Op(f[n - 1], n).seq = Append(f[n - 1].seq, CHOOSE x \in f[n - 1].rem : \A y \in f[n - 1].rem : x <= y)
    BY DEF Op
  <1> QED
    BY <1>7a, <1>8, <1>9, IsSeqAppend, IsSeqLen

(* The engines a claim awaits depend on the update's form, engines,        *)
(* targets and what it counts proven ended; counting more proven awaits    *)
(* fewer.                                                                   *)
LEMMA UnprovenSame ==
  ASSUME NEW u, NEW v, u.form = v.form, u.nodes = v.nodes, u.targets = v.targets, u.texited = v.texited,
         u.prevExited = v.prevExited, NEW s
  PROVE  Unproven(u, s) = Unproven(v, s)
  BY DEF Unproven, Proven

LEMMA UnprovenShrink ==
  ASSUME NEW u, NEW v, v.form = u.form, v.nodes = u.nodes, v.targets = u.targets,
         u.texited \subseteq v.texited, u.prevExited \subseteq v.prevExited, NEW s
  PROVE  Unproven(v, s) \subseteq Unproven(u, s)
  BY DEF Unproven, Proven

(* Targets with the same launches, index by index, name the same launches. *)
LEMMA TLSame ==
  ASSUME NEW u, NEW v, DOMAIN u.targets = DOMAIN v.targets,
         \A j \in DOMAIN u.targets : u.targets[j].launch = v.targets[j].launch
  PROVE  TL(u) = TL(v)
  BY DEF TL

(* One field of the update replaced: the world's other parts stay.          *)
(* Worlds with the same daemon state have the same update.                   *)
LEMMA USameD ==
  ASSUME NEW x, NEW y, x.d = y.d
  PROVE  U(x) = U(y)
  BY DEF U

LEMMA SetUShapeR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in UFields, NEW v
  PROVE  /\ SetU(w, f, v).out = w.out /\ SetU(w, f, v).d.active = w.d.active
         /\ SetU(w, f, v).d.ended = w.d.ended /\ SetU(w, f, v).d.ticket = w.d.ticket
         /\ SetU(w, f, v).d.cont = w.d.cont
         /\ U(SetU(w, f, v)) = [U(w) EXCEPT ![f] = v]
         /\ U(SetU(w, f, v))[f] = v
         /\ \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
  <1>1. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN U(w) = UFields
    BY WorldFactsR
  <1> QED
    BY <1>1 DEF SetU, U, DFields

(* A change that keeps everything the facts read keeps them: the update's  *)
(* tracked fields, its engines and targets, the continuation, whether an    *)
(* update is active, the ends, the ticket and the outputs.                  *)
LEMMA FrameR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW w2, WorldOK(w2),
         w2.out = w.out, w2.d.active = w.d.active, w2.d.ended = w.d.ended, w2.d.ticket = w.d.ticket,
         w2.d.cont = w.d.cont,
         \A f \in TrackedU : U(w2)[f] = U(w)[f],
         U(w2).nodes = U(w).nodes, U(w2).targets = U(w).targets, U(w2).program.on = U(w).program.on
  PROVE  WorldR(w2, b)
  <1>1. /\ U(w2).n = U(w).n /\ U(w2).form = U(w).form /\ U(w2).phase = U(w).phase /\ U(w2).back = U(w).back
        /\ U(w2).acked = U(w).acked /\ U(w2).texited = U(w).texited /\ U(w2).launches = U(w).launches
        /\ U(w2).trelaunchDue = U(w).trelaunchDue /\ U(w2).prevExited = U(w).prevExited
        /\ U(w2).tdraining = U(w).tdraining /\ U(w2).tstaying = U(w).tstaying
    BY DEF TrackedU
  <1>2. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(U(w))
    BY <1>1 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>3. Unproven(U(w2), w2.d.cont.stopped) = Unproven(U(w), w.d.cont.stopped)
    BY <1>1, UnprovenSame
  <1>4. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>5. RollD(w2.d, w2.out)
    BY <1>1, <1>2, <1>3, <1>4 DEF RollD, U
  <1>6. RollRel(w2, b)
    BY <1>1, <1>2, <1>4 DEF RollRel, U
  <1> QED
    BY <1>5, <1>6 DEF WorldR

(* What a step's outputs add keeps the facts: a switch goes out only from   *)
(* the preparation, to an engine of the base and while no engine is counted *)
(* back; a commit only once decided; a generation command names the base's *)
(* update.                                                                  *)
LEMMA OutFrameR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW w2, WorldOK(w2), w2.d = w.d,
         IsSeq(w.out), NEW m, w2.out = Append(w.out, m),
         m.k = "switch" =>
            /\ b.active /\ b.u.phase = "preparing" /\ m.to \in NL(b.u) /\ w.d.active
            /\ ~(GenOn(w.d) /\ U(w).phase = "switching" /\ U(w).back)
            /\ ~(GenOn(w.d) /\ U(w).phase = "rolled_back"),
         m.k = "commit" => Decided(w.d),
         m.k \in GenCmd => b.active /\ m.n = b.u.n
  PROVE  WorldR(w2, b)
  <1>1. Len(w.out) \in Nat
    BY IsSeqLen
  <1>2. /\ Len(w2.out) = Len(w.out) + 1 /\ w2.out[Len(w.out) + 1] = m
        /\ \A i \in 1..Len(w.out) : w2.out[i] = w.out[i]
    BY <1>1, IsSeqAppend
  <1>3. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>4. m.k # "switch" => \A l : SafeOut(l, w.out) => SafeOut(l, w2.out)
    BY <1>1, <1>2 DEF SafeOut
  <1>5. CommitSent(w2.out) => CommitSent(w.out) \/ m.k = "commit"
    BY <1>1, <1>2 DEF CommitSent
  <1>6. SafeOK(GenOn(w.d), U(w).phase, U(w).back, U(w).acked, U(w).nodes, w2.out)
    BY <1>3, <1>4 DEF RollD, SafeOK, U
  <1>7. CommitOK(w.d.active, Decided(w.d), w2.out)
    BY <1>3, <1>5 DEF RollD, CommitOK, Decided
  <1>8. RollD(w2.d, w2.out)
    BY <1>3, <1>6, <1>7 DEF RollD, U
  <1>9. RollRel(w2, b)
    <2>0. (\E i \in 1..Len(w2.out) : w2.out[i].k = "switch") =>
            (\E i \in 1..Len(w.out) : w.out[i].k = "switch") \/ m.k = "switch"
      BY <1>1, <1>2
    <2>1. (\E i \in 1..Len(w2.out) : w2.out[i].k = "switch") => b.active /\ b.u.phase = "preparing"
      BY <1>3, <2>0 DEF RollRel, RelOK
    <2>2. \A i \in 1..Len(w2.out) : w2.out[i].k = "switch" => w2.out[i].to \in NL(b.u)
      BY <1>1, <1>2, <1>3 DEF RollRel, RelOK
    <2>3. \A i \in 1..Len(w2.out) : w2.out[i].k \in GenCmd => b.active /\ w2.out[i].n = b.u.n
      BY <1>1, <1>2, <1>3 DEF RollRel, RelOK
    <2>4. CommitSent(w2.out) /\ ~w.d.active => CommitSent(w.out)
      BY <1>5 DEF Decided
    <2>5. ~w.d.active => \A l : SafeOut(l, w.out) => SafeOut(l, w2.out)
      BY <1>4
    <2> QED
      BY <1>3, <2>1, <2>2, <2>3, <2>4, <2>5 DEF RollRel, RelOK, U
  <1> QED
    BY <1>8, <1>9 DEF WorldR

-----------------------------------------------------------------------------
(* The daemon's fields, and the changes that keep the facts.                *)

LEMMA DFieldR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}, NEW v
  PROVE  WorldR([w EXCEPT !.d[f] = v], b) /\ [w EXCEPT !.d[f] = v].d.active = w.d.active
  <1> DEFINE w2 == [w EXCEPT !.d[f] = v]
  <1>1. WorldOK(w2)
    BY DFieldW DEF WorldR, DFields
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont = w.d.cont /\ w2.d.u = w.d.u
    BY <1>2 DEF DFields
  <1> QED
    BY <1>1, <1>3, FrameR DEF U

LEMMA SetUR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in UFields \ (SeqUFields \cup TrackedU), NEW v
  PROVE  /\ WorldR(SetU(w, f, v), b) /\ SetU(w, f, v).d.active = w.d.active
         /\ U(SetU(w, f, v)).nodes = U(w).nodes /\ U(SetU(w, f, v)).targets = U(w).targets
         /\ SetU(w, f, v).d.cont = w.d.cont /\ SetU(w, f, v).out = w.out /\ U(SetU(w, f, v))[f] = v
         /\ \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
         /\ U(SetU(w, f, v)).n = U(w).n /\ U(SetU(w, f, v)).form = U(w).form
         /\ U(SetU(w, f, v)).phase = U(w).phase /\ U(SetU(w, f, v)).back = U(w).back
         /\ U(SetU(w, f, v)).acked = U(w).acked /\ U(SetU(w, f, v)).texited = U(w).texited
         /\ U(SetU(w, f, v)).trelaunchDue = U(w).trelaunchDue /\ U(SetU(w, f, v)).program = U(w).program
  <1>1. WorldOK(SetU(w, f, v))
    BY SetUW DEF WorldR, UFields, SeqUFields, TrackedU
  <1>2. /\ SetU(w, f, v).out = w.out /\ SetU(w, f, v).d.active = w.d.active
        /\ SetU(w, f, v).d.ended = w.d.ended /\ SetU(w, f, v).d.ticket = w.d.ticket
        /\ SetU(w, f, v).d.cont = w.d.cont /\ U(SetU(w, f, v))[f] = v
        /\ \A g \in UFields \ {f} : U(SetU(w, f, v))[g] = U(w)[g]
    BY SetUShapeR
  <1>3. (TrackedU \cup SeqUFields) \subseteq UFields \ {f}
    BY DEF TrackedU, SeqUFields, UFields
  <1>4. /\ \A g \in TrackedU : U(SetU(w, f, v))[g] = U(w)[g]
        /\ U(SetU(w, f, v)).nodes = U(w).nodes /\ U(SetU(w, f, v)).targets = U(w).targets
        /\ U(SetU(w, f, v)).program = U(w).program
    BY <1>2, <1>3 DEF SeqUFields
  <1>5. /\ U(SetU(w, f, v)).n = U(w).n /\ U(SetU(w, f, v)).form = U(w).form
        /\ U(SetU(w, f, v)).phase = U(w).phase /\ U(SetU(w, f, v)).back = U(w).back
        /\ U(SetU(w, f, v)).acked = U(w).acked /\ U(SetU(w, f, v)).texited = U(w).texited
        /\ U(SetU(w, f, v)).trelaunchDue = U(w).trelaunchDue
    BY <1>4 DEF TrackedU
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5, FrameR

LEMMA SetRetentionR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW r, RetentionOK(r)
  PROVE  WorldR([w EXCEPT !.d.retention = r], b) /\ [w EXCEPT !.d.retention = r].d.active = w.d.active
  <1> DEFINE w2 == [w EXCEPT !.d.retention = r]
  <1>1. WorldOK(w2)
    BY SetRetentionW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont = w.d.cont /\ w2.d.u = w.d.u
    BY <1>2 DEF DFields
  <1> QED
    BY <1>1, <1>3, FrameR DEF U

(* The continuation replaced: what the continuation's groups read of it     *)
(* holds of the new one.                                                    *)
LEMMA SetContR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c),
         c.k # "none" => w.d.active,
         c.k \in {"spawns", "copies", "sanitizers"} => U(w).phase \in {"preparing", "abandoned"},
         c.k = "claims" /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"},
         U(w).phase = "trial" => c.k = "none",
         c.k = "spawns" => c.next \in DOMAIN U(w).launches,
         c.k = "restarts" => U(w).phase \notin {"committed", "switching", "trial"} /\ ~U(w).back,
         c.k = "claims" /\ c.finish.k = "rollback" =>
            /\ EpochOn(w.d) /\ U(w).back /\ U(w).tdraining
            /\ U(w).tstaying # {} => DOMAIN c.steps # {},
         EpochOn(w.d) /\ c.k = "claims" /\ c.finish.k = "rollback" =>
            /\ c.stopped = Leaving(U(w))
            /\ c.ticket # 0 => Leaving(U(w)) \subseteq U(w).texited
            /\ c.ticket = 0 => Unproven(U(w), c.stopped) \subseteq c.awaiting
            /\ U(w).trelaunchDue = {}
  PROVE  /\ WorldR(SetCont(w, c), b) /\ U(SetCont(w, c)) = U(w) /\ SetCont(w, c).d.active = w.d.active
         /\ SetCont(w, c).d.cont = c /\ SetCont(w, c).out = w.out
  <1> DEFINE w2 == SetCont(w, c)
             u == U(w)
  <1>1. WorldOK(w2)
    BY SetContW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w2.d.cont = c /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active
        /\ w2.d.ended = w.d.ended /\ w2.d.ticket = w.d.ticket
    BY <1>2 DEF SetCont, DFields
  <1>4. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>5. BaseOK(w.d.ticket, w.d.ended, w.d.active, c.k, u.phase)
    BY <1>4 DEF RollD, BaseOK, U
  <1>6. PhaseOK(EpochOn(w.d), u.form, u.program.on, u.phase, u.back, c.k, c.finish.k, c.next, u.launches, u.tdraining)
    BY <1>4 DEF RollD, PhaseOK, U
  <1>7. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(u, c.stopped))
    BY <1>4 DEF RollD, DeadOK, U
  <1>7a. StayOK(u.tstaying, u.targets, c.k, c.finish.k, c.steps)
    BY <1>4 DEF RollD, StayOK, U
  <1>8. GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d) /\ U(w2) = u
    BY <1>3 DEF GenOn, GenForm, EpochOn, Decided, U
  <1>9. RollD(w2.d, w2.out)
    BY <1>3, <1>4, <1>5, <1>6, <1>7, <1>7a, <1>8 DEF RollD, U
  <1>10. RollRel(w2, b)
    BY <1>3, <1>4, <1>8 DEF RollRel, U
  <1> QED
    BY <1>1, <1>3, <1>8, <1>9, <1>10 DEF WorldR

(* A field of the continuation that no group reads.                          *)
LEMMA ContFieldR ==
  ASSUME NEW b, NEW w, WorldR(w, b),
         NEW f \in CFields \ {"k", "pending", "finish", "next", "stopped", "ticket", "awaiting", "steps"}, NEW v
  PROVE  WorldR([w EXCEPT !.d.cont[f] = v], b)
  <1> DEFINE w2 == [w EXCEPT !.d.cont[f] = v]
  <1>1. WorldOK(w2)
    BY ContFieldW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN w.d.cont = CFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont.k = w.d.cont.k /\ w2.d.cont.finish = w.d.cont.finish /\ w2.d.cont.next = w.d.cont.next
        /\ w2.d.cont.stopped = w.d.cont.stopped /\ w2.d.cont.ticket = w.d.cont.ticket
        /\ w2.d.cont.awaiting = w.d.cont.awaiting /\ w2.d.cont.steps = w.d.cont.steps
    BY <1>2 DEF DFields, CFields
  <1>4. GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ U(w2) = U(w)
    BY <1>3 DEF GenOn, GenForm, EpochOn, Decided, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. RollD(w2.d, w2.out)
    BY <1>3, <1>4, <1>5 DEF RollD, U
  <1>7. RollRel(w2, b)
    BY <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>6, <1>7 DEF WorldR

LEMMA AwaitingR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v,
         EpochOn(w.d) /\ w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback" /\ w.d.cont.ticket = 0 =>
            Unproven(U(w), w.d.cont.stopped) \subseteq v
  PROVE  WorldR([w EXCEPT !.d.cont.awaiting = v], b) /\ [w EXCEPT !.d.cont.awaiting = v].d.active = w.d.active
         /\ U([w EXCEPT !.d.cont.awaiting = v]) = U(w)
  <1> DEFINE w2 == [w EXCEPT !.d.cont.awaiting = v]
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY ContFieldW DEF WorldR, CFields
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN w.d.cont = CFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont.k = c.k /\ w2.d.cont.finish = c.finish /\ w2.d.cont.next = c.next
        /\ w2.d.cont.stopped = c.stopped /\ w2.d.cont.ticket = c.ticket /\ w2.d.cont.awaiting = v
        /\ w2.d.cont.steps = c.steps
    BY <1>2 DEF DFields, CFields
  <1>4. GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ U(w2) = u
    BY <1>3 DEF GenOn, GenForm, EpochOn, Decided, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, v,
               u.trelaunchDue, Unproven(u, c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  <1>7. RollD(w2.d, w2.out)
    BY <1>3, <1>4, <1>5, <1>6 DEF RollD, U
  <1>8. RollRel(w2, b)
    BY <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>7, <1>8 DEF WorldR

LEMMA ContPendingR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v)
  PROVE  WorldR([w EXCEPT !.d.cont.pending = v], b)
  <1> DEFINE w2 == [w EXCEPT !.d.cont.pending = v]
  <1>1. WorldOK(w2)
    BY ContPendingW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN w.d.cont = CFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont.k = w.d.cont.k /\ w2.d.cont.finish = w.d.cont.finish /\ w2.d.cont.next = w.d.cont.next
        /\ w2.d.cont.stopped = w.d.cont.stopped /\ w2.d.cont.ticket = w.d.cont.ticket
        /\ w2.d.cont.awaiting = w.d.cont.awaiting /\ w2.d.cont.steps = w.d.cont.steps
    BY <1>2 DEF DFields, CFields
  <1>4. GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ U(w2) = U(w)
    BY <1>3 DEF GenOn, GenForm, EpochOn, Decided, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. RollD(w2.d, w2.out)
    BY <1>3, <1>4, <1>5 DEF RollD, U
  <1>7. RollRel(w2, b)
    BY <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>6, <1>7 DEF WorldR

(* The retirement record's cursor, error and ticket changed, or the        *)
(* retirement ended with the epochs awaiting retirement changed: daemon     *)
(* fields no fact reads.                                                    *)
LEMMA RetirementFieldsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW a, NEW e, NEW t, NEW x
  PROVE  /\ WorldR([w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t], b)
         /\ WorldR([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x], b)
  <1> DEFINE w1 == [w EXCEPT !.d.retirement.cursor = a, !.d.retirement.err = e, !.d.retirement.ticket = t]
             w2 == [w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF e THEN @ ELSE @ \ x]
  <1>1. WorldOK(w1) /\ WorldOK(w2)
    BY RetirementFieldsW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w1.out = w.out /\ w1.d.u = w.d.u /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.ticket = w.d.ticket /\ w1.d.cont = w.d.cont
        /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = w.d.cont
    BY <1>2 DEF DFields
  <1>4. WorldR(w1, b)
    BY <1>1, <1>3, FrameR DEF U
  <1>5. WorldR(w2, b)
    BY <1>1, <1>3, FrameR DEF U
  <1> QED
    BY <1>4, <1>5

-----------------------------------------------------------------------------
(* What the machine sends.                                                  *)

(* Every output of a world sent with `Send`.                                *)
LEMMA SendShapeR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m
  PROVE  /\ WorldOK(Send(w, m)) /\ IsSeq(w.out)
         /\ Send(w, m).d = w.d /\ Send(w, m).out = Append(w.out, m)
  <1>1. DOMAIN w = {"d", "out"} /\ IsSeq(w.out)
    BY WorldFactsR
  <1> QED
    BY <1>1, SendW DEF Send, WorldR

(* A command other than a switch keeps every engine that was safe safe.      *)
LEMMA SafeOutSend ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m, m.k # "switch", NEW l, SafeOut(l, w.out)
  PROVE  SafeOut(l, Send(w, m).out)
  <1>1. IsSeq(w.out) /\ Send(w, m).out = Append(w.out, m)
    BY SendShapeR
  <1>2. /\ Len(Append(w.out, m)) = Len(w.out) + 1
        /\ \A i \in 1..Len(w.out) : Append(w.out, m)[i] = w.out[i]
        /\ Append(w.out, m)[Len(w.out) + 1] = m
    BY <1>1, IsSeqAppend
  <1>3. Len(w.out) \in Nat
    BY <1>1, IsSeqLen
  <1>4. CASE ~Alive(l)
    BY <1>4 DEF SafeOut
  <1>5. CASE Alive(l)
    <2>1. Safe(l) /\ \A i \in 1..Len(w.out) : w.out[i].k = "switch" => w.out[i].to # l
      BY <1>5 DEF SafeOut
    \* The outputs before `m` are those of `w`, and `m` is no switch.
    <2>2. \A i \in 1..Len(Append(w.out, m)) : Append(w.out, m)[i].k = "switch" => Append(w.out, m)[i].to # l
      <3> SUFFICES ASSUME NEW i \in 1..Len(Append(w.out, m)), Append(w.out, m)[i].k = "switch"
                   PROVE  Append(w.out, m)[i].to # l
        OBVIOUS
      <3>1. i \in 1..Len(w.out) \/ i = Len(w.out) + 1
        BY <1>2, <1>3
      <3>2. CASE i \in 1..Len(w.out)
        BY <1>2, <2>1, <3>2
      <3>3. CASE i = Len(w.out) + 1
        BY <1>2, <3>3
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <1>1, <2>1, <2>2 DEF SafeOut
  <1> QED
    BY <1>4, <1>5

LEMMA SendR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m, m.k \notin GenCmd
  PROVE  WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
  BY SendShapeR, OutFrameR

LEMMA AskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m, m.k \notin GenCmd
  PROVE  WorldR(Ask(w, m), b) /\ U(Ask(w, m)) = U(w) /\ Ask(w, m).d.active = w.d.active
         /\ Ask(w, m).d.cont = w.d.cont
  <1> DEFINE w1 == [w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}]
  <1>1. WorldOK(w1)
    BY DEF WorldR, WorldOK, DaemonOK, DFields
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w1.out = w.out /\ w1.d.u = w.d.u /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended
        /\ w1.d.cont = w.d.cont /\ w1.d.ticket = w.d.ticket + 1
    BY <1>2 DEF DFields
  <1>4. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>5. BaseOK(w.d.ticket + 1, w.d.ended, w.d.active, w.d.cont.k, U(w).phase)
    BY <1>4 DEF RollD, BaseOK, U
  <1>6. GenOn(w1.d) = GenOn(w.d) /\ GenForm(w1.d) = GenForm(w.d) /\ EpochOn(w1.d) = EpochOn(w.d) /\ Decided(w1.d) = Decided(w.d)
        /\ U(w1) = U(w)
    BY <1>3 DEF GenOn, GenForm, EpochOn, Decided, U
  <1>7. RollD(w1.d, w1.out)
    BY <1>3, <1>4, <1>5, <1>6 DEF RollD, U
  <1>8. RollRel(w1, b)
    BY <1>3, <1>4, <1>6 DEF RollRel, U
  <1>9. WorldR(w1, b)
    BY <1>1, <1>7, <1>8 DEF WorldR
  <1> QED
    BY <1>3, <1>6, <1>9, SendR DEF Ask, U

(* A command that names the update: sent while the update is active, so    *)
(* the number it names is the base's.                                       *)
LEMMA TaggedOutR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW m, m.k \in GenCmd \ {"switch", "commit"}, m.n = U(w).n
  PROVE  WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
  <1>1. b.active /\ U(w).n = b.u.n
    BY DEF WorldR, RollRel, RelOK, U
  <1> QED
    BY <1>1, SendShapeR, OutFrameR

LEMMA CmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW node, NEW kind, kind \in {"prepare", "rollback", "grow"}
  PROVE  WorldR(Cmd(w, node, kind), b) /\ Cmd(w, node, kind).d = w.d
  <1>1. [k |-> kind, to |-> node.launch, n |-> U(w).n].k \in GenCmd \ {"switch", "commit"}
    BY DEF GenCmd
  <1> QED
    BY <1>1, TaggedOutR DEF Cmd

LEMMA RollbackCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW node, NEW untrusted
  PROVE  WorldR(RollbackCmd(w, node, untrusted), b) /\ RollbackCmd(w, node, untrusted).d = w.d
  <1>1. [k |-> "rollback", to |-> node.launch, n |-> U(w).n, untrusted |-> untrusted].k \in GenCmd \ {"switch", "commit"}
    BY DEF GenCmd
  <1> QED
    BY <1>1, TaggedOutR DEF RollbackCmd

LEMMA CmdCommitR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, Decided(w.d)
  PROVE  WorldR(Cmd(w, node, "commit"), b) /\ Cmd(w, node, "commit").d = w.d
  <1> DEFINE m == [k |-> "commit", to |-> node.launch, n |-> U(w).n]
  <1>1. b.active /\ U(w).n = b.u.n
    BY DEF WorldR, RollRel, RelOK, Decided, U
  <1>2. WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
    BY <1>1, SendShapeR, OutFrameR
  <1> QED
    BY <1>2 DEF Cmd

LEMMA SwitchCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW g, w.d.active,
         b.active /\ b.u.phase = "preparing", node.launch \in NL(b.u),
         ~(GenOn(w.d) /\ U(w).phase = "switching" /\ U(w).back),
         ~(GenOn(w.d) /\ U(w).phase = "rolled_back")
  PROVE  WorldR(SwitchCmd(w, node, g), b) /\ SwitchCmd(w, node, g).d = w.d
  <1> DEFINE m == [k |-> "switch", to |-> node.launch, g |-> g, n |-> U(w).n]
  <1>1. U(w).n = b.u.n
    BY DEF WorldR, RollRel, RelOK, U
  <1>2. WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
    BY <1>1, SendShapeR, OutFrameR
  <1> QED
    BY <1>2 DEF SwitchCmd

LEMMA PromoteCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW recompute, NEW grow
  PROVE  WorldR(PromoteCmd(w, node, recompute, grow), b) /\ PromoteCmd(w, node, recompute, grow).d = w.d
  BY SendR DEF PromoteCmd, GenCmd

LEMMA DrainCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW epoch, NEW shrink, NEW lend
  PROVE  WorldR(DrainCmd(w, node, epoch, shrink, lend), b) /\ DrainCmd(w, node, epoch, shrink, lend).d = w.d
  BY SendR DEF DrainCmd, GenCmd

LEMMA StopR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW l
  PROVE  WorldR(Stop(w, l), b) /\ U(Stop(w, l)) = U(w) /\ Stop(w, l).d.active = w.d.active
         /\ Stop(w, l).d.cont = w.d.cont
  BY AskR DEF Stop, GenCmd

LEMMA RouteR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW share
  PROVE  WorldR(Route(w, e, share), b) /\ Route(w, e, share).d = w.d
  BY SendR DEF Route, GenCmd

LEMMA ClaimAskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW s
  PROVE  WorldR(ClaimAsk(w, s), b) /\ U(ClaimAsk(w, s)) = U(w) /\ ClaimAsk(w, s).d.active = w.d.active
         /\ ClaimAsk(w, s).d.cont = w.d.cont
  BY AskR DEF ClaimAsk, GenCmd

LEMMA ProgramAskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW build, NEW restore
  PROVE  WorldR(ProgramAsk(w, launch, build, restore), b) /\ U(ProgramAsk(w, launch, build, restore)) = U(w)
         /\ ProgramAsk(w, launch, build, restore).d.active = w.d.active
         /\ ProgramAsk(w, launch, build, restore).d.cont = w.d.cont
  BY AskR DEF ProgramAsk, GenCmd

LEMMA SpawnAskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch
  PROVE  WorldR(SpawnAsk(w, launch), b) /\ U(SpawnAsk(w, launch)) = U(w) /\ SpawnAsk(w, launch).d.active = w.d.active
  BY AskR DEF SpawnAsk, GenCmd

LEMMA HoldSanitizerAskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW held
  PROVE  WorldR(HoldSanitizerAsk(w, launch, held), b) /\ U(HoldSanitizerAsk(w, launch, held)) = U(w)
         /\ HoldSanitizerAsk(w, launch, held).d.active = w.d.active
         /\ HoldSanitizerAsk(w, launch, held).d.cont = w.d.cont
  BY AskR DEF HoldSanitizerAsk, GenCmd

-----------------------------------------------------------------------------
(* Epoch records, phases, the end of an update.                             *)

LEMMA RecordR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW r
  PROVE  WorldR(Record(w, e, r), b) /\ U(Record(w, e, r)) = U(w) /\ Record(w, e, r).d.active = w.d.active
         /\ Record(w, e, r).d.cont = w.d.cont /\ Record(w, e, r).out = w.out
  <1> DEFINE w2 == Record(w, e, r)
  <1>1. WorldOK(w2)
    BY RecordW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.u = w.d.u /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = w.d.cont
    BY <1>2 DEF Record, DFields
  <1> QED
    BY <1>1, <1>3, FrameR DEF U

LEMMA SetRecR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW f, NEW v
  PROVE  WorldR(SetRec(w, e, f, v), b) /\ U(SetRec(w, e, f, v)) = U(w) /\ SetRec(w, e, f, v).d.active = w.d.active
         /\ SetRec(w, e, f, v).d.cont = w.d.cont /\ SetRec(w, e, f, v).out = w.out
  BY RecordR DEF SetRec

(* The record operators are `Record` or nothing: `Record` stays opaque so   *)
(* that `RecordR` applies to each.                                          *)
LEMMA RecordOpsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e
  PROVE  /\ WorldR(Switched(w, e), b) /\ WorldR(CommittedRec(w, e), b) /\ WorldR(RolledBackRec(w, e), b)
         /\ WorldR(ReleasedRec(w, e), b)
         /\ U(Switched(w, e)) = U(w) /\ U(CommittedRec(w, e)) = U(w) /\ U(RolledBackRec(w, e)) = U(w)
         /\ U(ReleasedRec(w, e)) = U(w)
         /\ Switched(w, e).d.active = w.d.active /\ CommittedRec(w, e).d.active = w.d.active
         /\ RolledBackRec(w, e).d.active = w.d.active /\ ReleasedRec(w, e).d.active = w.d.active
         /\ Switched(w, e).d.cont = w.d.cont /\ CommittedRec(w, e).d.cont = w.d.cont
         /\ RolledBackRec(w, e).d.cont = w.d.cont /\ ReleasedRec(w, e).d.cont = w.d.cont
         /\ Switched(w, e).out = w.out /\ CommittedRec(w, e).out = w.out /\ RolledBackRec(w, e).out = w.out
         /\ ReleasedRec(w, e).out = w.out
  <1>1. /\ WorldR(Switched(w, e), b) /\ U(Switched(w, e)) = U(w) /\ Switched(w, e).d.active = w.d.active
        /\ Switched(w, e).d.cont = w.d.cont /\ Switched(w, e).out = w.out
    BY RecordR DEF Switched
  <1>2. /\ WorldR(CommittedRec(w, e), b) /\ U(CommittedRec(w, e)) = U(w)
        /\ CommittedRec(w, e).d.active = w.d.active /\ CommittedRec(w, e).d.cont = w.d.cont
        /\ CommittedRec(w, e).out = w.out
    BY RecordR DEF CommittedRec
  <1>3. /\ WorldR(RolledBackRec(w, e), b) /\ U(RolledBackRec(w, e)) = U(w)
        /\ RolledBackRec(w, e).d.active = w.d.active /\ RolledBackRec(w, e).d.cont = w.d.cont
        /\ RolledBackRec(w, e).out = w.out
    BY RecordR DEF RolledBackRec
  <1>4. /\ WorldR(ReleasedRec(w, e), b) /\ U(ReleasedRec(w, e)) = U(w)
        /\ ReleasedRec(w, e).d.active = w.d.active /\ ReleasedRec(w, e).d.cont = w.d.cont
        /\ ReleasedRec(w, e).out = w.out
    BY SetRecR DEF ReleasedRec
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

LEMMA OnRecordsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, IsSeq(es), NEW op \in {"switched", "committed", "rolled_back", "released"}
  PROVE  WorldR(OnRecords(w, es, op), b) /\ U(OnRecords(w, es, op)) = U(w)
         /\ OnRecords(w, es, op).d.active = w.d.active /\ OnRecords(w, es, op).d.cont = w.d.cont
         /\ OnRecords(w, es, op).out = w.out
  <1> DEFINE Op(x, e) == CASE op = "switched" -> Switched(x, e)
                           [] op = "committed" -> CommittedRec(x, e)
                           [] op = "rolled_back" -> RolledBackRec(x, e)
                           [] op = "released" -> ReleasedRec(x, e)
             FoldP(x) == WorldR(x, b) /\ U(x) = U(w) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont
                     /\ x.out = w.out
  <1>1. \A acc : \A i \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[i]))
    BY RecordOpsR DEF FoldP
  <1>2. FoldP(Fold(es, w, Op))
    <2>1. FoldP(w)
      BY DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <2>1, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>2 DEF OnRecords, FoldP

(* `Settle` ends an update that ended and awaits nothing; what it ends     *)
(* rolled back, it ends with its engines safe and its targets dead.         *)
LEMMA SettleR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(Settle(w), b)
  <1>1. WorldOK(Settle(w))
    BY SettleW DEF WorldR
  <1>2. CASE ~w.d.active \/ ~Ended(U(w).phase) \/ w.d.cont.k # "none"
    BY <1>2 DEF Settle
  <1>3. CASE w.d.active /\ Ended(U(w).phase) /\ w.d.cont.k = "none"
    <2> DEFINE u == U(w)
               s == Settle(w)
               kept == w.d.ended
    <2>0. /\ RollD(w.d, w.out) /\ RollRel(w, b) /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
          /\ Hazards = {}
      BY WorldFactsR, Assumptions DEF WorldR, Design
    <2>1. IsSeq(kept) /\ Len(kept) \in Nat /\ w.d.ticket \in Nat \ {0}
      BY <2>0, IsSeqLen DEF RollD, BaseOK
    <2>2. /\ s.d.active = FALSE /\ s.d.u = NoUpdate /\ s.d.ended = Append(kept, <<u.n, u.phase>>)
          /\ s.out = w.out /\ s.d.ticket = w.d.ticket /\ s.d.cont = w.d.cont
      BY <1>3, <2>0 DEF Settle, KeepEnds, U, DFields
    <2>3. IsSeq(s.d.ended) /\ s.d.ended # << >> /\ s.d.ended[Len(s.d.ended)] = <<u.n, u.phase>>
      <3>1. /\ IsSeq(Append(kept, <<u.n, u.phase>>))
            /\ Len(Append(kept, <<u.n, u.phase>>)) = Len(kept) + 1
            /\ Append(kept, <<u.n, u.phase>>)[Len(kept) + 1] = <<u.n, u.phase>>
        BY <2>1, IsSeqAppend
      <3>2. Append(kept, <<u.n, u.phase>>) # << >>
        BY <2>1, <3>1, IsSeqEmpty
      <3> QED
        BY <2>2, <3>1, <3>2
    <2>4. ~GenOn(s.d) /\ ~GenForm(s.d) /\ ~EpochOn(s.d) /\ ~Decided(s.d) /\ U(s) = NoUpdate
      BY <2>2 DEF GenOn, GenForm, EpochOn, Decided, U
    \* What no update in flight reads as.
    <2>4a. /\ NoUpdate.phase = "committed" /\ NoUpdate.nodes = << >> /\ NoUpdate.targets = << >>
           /\ NoUpdate.launches = << >> /\ NoUpdate.trelaunchDue = {} /\ NoUpdate.texited = {}
           /\ NoUpdate.back = FALSE /\ NoUpdate.form = "generation" /\ NoUpdate.program.on = FALSE
           /\ NoUpdate.tdraining = FALSE /\ NoUpdate.tstaying = {}
      BY DEF NoUpdate, NoProgram
    <2>5. RollD(s.d, s.out)
      <3>1. BaseOK(s.d.ticket, s.d.ended, s.d.active, s.d.cont.k, s.d.u.phase)
        BY <1>3, <2>1, <2>2, <2>3, <2>4a DEF BaseOK
      <3>2. KindsOK(s.d.u.nodes, s.d.u.targets, s.d.u.launches)
        BY <2>2, <2>4a, IsSeqEmpty DEF KindsOK
      <3>3. DueOK(s.d.u.trelaunchDue, s.d.u.targets, s.d.u.texited, s.d.u.form, s.d.u.phase)
        BY <2>2, <2>4a DEF DueOK
      <3>4. PhaseOK(EpochOn(s.d), s.d.u.form, s.d.u.program.on, s.d.u.phase, s.d.u.back, s.d.cont.k,
                    s.d.cont.finish.k, s.d.cont.next, s.d.u.launches, s.d.u.tdraining)
        BY <1>3, <2>2, <2>4a DEF PhaseOK
      <3>5. /\ GensOK(GenForm(s.d), s.d.u.phase, s.d.u.nodes)
            /\ SafeOK(GenOn(s.d), s.d.u.phase, s.d.u.back, s.d.u.acked, s.d.u.nodes, s.out)
            /\ DeadOK(EpochOn(s.d), s.d.u.phase, s.d.u.texited, Leaving(s.d.u), s.d.cont.k, s.d.cont.finish.k,
                      s.d.cont.stopped, s.d.cont.ticket, s.d.cont.awaiting, s.d.u.trelaunchDue,
                      Unproven(s.d.u, s.d.cont.stopped))
            /\ CommitOK(s.d.active, Decided(s.d), s.out)
        BY <2>2, <2>4 DEF GensOK, SafeOK, DeadOK, CommitOK
      <3>6. StayOK(s.d.u.tstaying, s.d.u.targets, s.d.cont.k, s.d.cont.finish.k, s.d.cont.steps)
        BY <2>2, <2>4a DEF StayOK
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4, <3>5, <3>6 DEF RollD
    <2>6. /\ b.active /\ u.n = b.u.n /\ u.form = b.u.form /\ TL(b.u) \subseteq TL(u) \cup u.texited
          /\ (GenOn(b) => GenOn(w.d)) /\ (b.u.phase = "committed" => u.phase = "committed")
          /\ (u.form = "epoch" /\ u.phase = "rolled_back" => u.tstaying \subseteq b.u.tstaying \cup u.texited)
          /\ (b.u.form = "generation" =>
                /\ DOMAIN u.nodes = DOMAIN b.u.nodes
                /\ \A i \in DOMAIN b.u.nodes : u.nodes[i].launch = b.u.nodes[i].launch)
          /\ ((\E i \in 1..Len(w.out) : w.out[i].k = "switch") => b.u.phase = "preparing")
          /\ (\A i \in 1..Len(w.out) : w.out[i].k = "switch" => w.out[i].to \in NL(b.u))
          /\ (\A i \in 1..Len(w.out) : w.out[i].k \in GenCmd => w.out[i].n = b.u.n)
      BY <1>3, <2>0 DEF RollRel, RelOK, U
    <2>7. CommitSent(w.out) => u.phase = "committed"
      BY <1>3, <2>0 DEF RollD, CommitOK, Decided, U
    <2>8. EpochOn(w.d) /\ u.phase = "rolled_back" => Leaving(u) \subseteq u.texited /\ \A l \in u.texited : Dead(l)
      BY <2>0 DEF RollD, DeadOK, U
    <2>9. GenOn(w.d) /\ u.phase = "rolled_back" => \A i \in DOMAIN u.nodes : SafeOut(u.nodes[i].launch, w.out)
      BY <2>0 DEF RollD, SafeOK, U
    <2>10. RollRel(s, b)
      <3>1. s.d.ended[Len(s.d.ended)] = <<b.u.n, "rolled_back">> => u.phase = "rolled_back"
        BY <2>3, <2>6
      \* The rolled-back update keeps serving only the targets the base kept (`RelOK`), so every
      \* other target of the base is one it stops, proven ended, or one proven ended already.
      <3>2. b.u.form = "epoch" /\ u.phase = "rolled_back" => \A l \in Leaving(b.u) : Dead(l)
        BY <1>3, <2>6, <2>8 DEF EpochOn, U
      <3>3. GenOn(b) /\ u.phase = "rolled_back" => \A i \in DOMAIN b.u.nodes : SafeOut(b.u.nodes[i].launch, w.out)
        BY <2>6, <2>9 DEF GenOn, GenForm
      <3>4. CommitSent(s.out) => s.d.ended[Len(s.d.ended)][2] = "committed"
        BY <2>2, <2>3, <2>7
      <3>5. u.phase = "rolled_back" => b.u.phase # "committed"
        BY <2>6
      <3> QED
        BY <2>2, <2>3, <2>4, <2>6, <3>1, <3>2, <3>3, <3>4, <3>5 DEF RollRel, RelOK
    <2> QED
      BY <1>1, <2>5, <2>10 DEF WorldR
  <1> QED
    BY <1>2, <1>3

(* `Enter` moves an active update's phase; its acknowledgements restart.    *)
LEMMA EnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW phase, phase # "preparing",
         U(w).phase = "committed" => phase = "committed",
         Preparing(w.d) => phase = "abandoned",
         phase = "trial" => w.d.cont.k = "none" /\ ~U(w).back,
         phase \in {"committed", "switching", "trial"} => w.d.cont.k # "restarts",
         U(w).back => phase # "committed",
         phase \notin {"trial", "switching"} => U(w).trelaunchDue = {},
         phase = "rolled_back" =>
            /\ GenOn(w.d) => \A i \in DOMAIN U(w).nodes : SafeOut(U(w).nodes[i].launch, w.out)
            /\ EpochOn(w.d) => Leaving(U(w)) \subseteq U(w).texited
            /\ EpochOn(w.d) /\ b.active => U(w).tstaying \subseteq b.u.tstaying \cup U(w).texited
  PROVE  /\ WorldR(Enter(w, phase), b) /\ Enter(w, phase).d.active = w.d.active
         /\ Enter(w, phase).d.cont = w.d.cont /\ U(Enter(w, phase)).nodes = U(w).nodes
         /\ U(Enter(w, phase)).targets = U(w).targets /\ U(Enter(w, phase)).texited = U(w).texited
         /\ U(Enter(w, phase)).back = U(w).back /\ U(Enter(w, phase)).phase = phase
         /\ U(Enter(w, phase)).form = U(w).form /\ U(Enter(w, phase)).n = U(w).n
         /\ U(Enter(w, phase)).program = U(w).program /\ U(Enter(w, phase)).acked = {}
         /\ Enter(w, phase).out = w.out
  <1> DEFINE w2 == Enter(w, phase)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY EnterW DEF WorldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>3. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended /\ w2.d.ticket = w.d.ticket
        /\ w2.d.cont = c /\ U(w2) = [u EXCEPT !.phase = phase, !.acked = {}]
    BY <1>2 DEF Enter, U, DFields
  <1>4. /\ U(w2).phase = phase /\ U(w2).acked = {}
        /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).back = u.back /\ U(w2).texited = u.texited
        /\ U(w2).launches = u.launches /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2, <1>3 DEF UFields
  <1>5. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ TL(U(w2)) = TL(u)
        /\ Decided(w2.d) = (w.d.active /\ phase = "committed")
    BY <1>3, <1>4 DEF GenOn, GenForm, EpochOn, TL, Decided, U
  <1>5u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>4, UnprovenSame
  <1>6. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>7. BaseOK(w.d.ticket, w.d.ended, w.d.active, c.k, phase)
    BY <1>6 DEF RollD, BaseOK, U
  <1>8. GensOK(GenForm(w.d), phase, u.nodes)
    BY <1>6 DEF RollD, GensOK, U
  <1>9. DueOK(u.trelaunchDue, u.targets, u.texited, u.form, phase)
    BY <1>6 DEF RollD, DueOK, U
  <1>10. PhaseOK(EpochOn(w.d), u.form, u.program.on, phase, u.back, c.k, c.finish.k, c.next, u.launches, u.tdraining)
    BY <1>6 DEF RollD, PhaseOK, Preparing, U
  <1>11. SafeOK(GenOn(w.d), phase, u.back, {}, u.nodes, w.out)
    BY DEF SafeOK
  <1>12. DeadOK(EpochOn(w.d), phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
                u.trelaunchDue, Unproven(u, c.stopped))
    BY <1>6 DEF RollD, DeadOK, U
  <1>13. CommitOK(w.d.active, w.d.active /\ phase = "committed", w.out)
    BY <1>6 DEF RollD, CommitOK, Decided, U
  <1>14. RollD(w2.d, w2.out)
    BY <1>3, <1>4, <1>5, <1>5u, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF RollD, U
  <1>15a. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>6 DEF RollRel, U
  <1>15b. RelOK(b, w.d.active, w.d.ended, phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>15a DEF RelOK, EpochOn, U
  <1>15. RollRel(w2, b)
    BY <1>3, <1>4, <1>5, <1>15b DEF RollRel, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>14, <1>15 DEF WorldR

LEMMA ContKinds ==
  /\ NoCont.k = "none"
  /\ \A p : ProgramsCont(p).k = "programs"
  /\ \A s, cu, er, f, t, st, aw : ClaimsCont(s, cu, er, f, t, st, aw).k = "claims"
  /\ \A kk, p : [NoCont EXCEPT !.k = kk, !.pending = p].k = kk
  /\ \A kk, nx, t : [NoCont EXCEPT !.k = kk, !.next = nx, !.ticket = t].k = kk
  /\ \A kk, hs, nx, t : [NoCont EXCEPT !.k = kk, !.hosts = hs, !.next = nx, !.ticket = t].k = kk
  BY DEF NoCont, ProgramsCont, ClaimsCont

-----------------------------------------------------------------------------
(* The first index of a sequence that satisfies a predicate.                *)

(* An abandon's claims go with an abandoned update, which is active (`BaseOK`) *)
(* and on no trial; they finish neither a preparation nor a rollback, so the   *)
(* continuation asks nothing more of them (`SetContR`).                        *)
LEMMA AbandonContR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f, FinishOK(f), f.k = "abandon", U(w).phase = "abandoned",
         NEW steps, NEW cursor, NEW ticket, NEW stopped, NEW awaiting
  PROVE  /\ WorldR(SetCont(w, ClaimsCont(steps, cursor, FALSE, f, ticket, stopped, awaiting)), b)
         /\ U(SetCont(w, ClaimsCont(steps, cursor, FALSE, f, ticket, stopped, awaiting))) = U(w)
  <1> DEFINE c == ClaimsCont(steps, cursor, FALSE, f, ticket, stopped, awaiting)
  <1>0. w.d.active /\ U(w).phase # "trial" /\ f.k \in FinishKinds
    BY DEF WorldR, RollD, BaseOK, U, FinishKinds
  <1>1. ContOK(c) /\ c.k = "claims" /\ c.finish = f
    BY <1>0, ClaimsContOK, ContKinds DEF ClaimsCont, NoCont
  <1> HIDE DEF c
  <1>2. WorldR(SetCont(w, c), b) /\ U(SetCont(w, c)) = U(w)
    BY <1>0, <1>1, SetContR
  <1> QED
    BY <1>2 DEF c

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

LEMMA FirstIndexNone ==
  ASSUME NEW s, NEW FoldP(_), \A i \in DOMAIN s : ~FoldP(s[i])
  PROVE  FirstIndex(s, FoldP) = 0
  BY DEF FirstIndex


(* A target is proven once it is in `texited`: no serving engine of the     *)
(* update is launched where a target is (`KindsOK`), so `Proven` reads a    *)
(* target's launch by no serving engine's index.                            *)
LEMMA ProvenTargets ==
  ASSUME NEW x, NEW out, RollD(x, out), x.u.form = "epoch", NEW s, s \subseteq TL(x.u), Unproven(x.u, s) = {}
  PROVE  s \subseteq x.u.texited
  <1> SUFFICES ASSUME NEW l \in s PROVE l \in x.u.texited
    OBVIOUS
  <1>1. PICK j \in DOMAIN x.u.targets : x.u.targets[j].launch = l
    BY DEF TL
  <1>2. \A i \in DOMAIN x.u.nodes : x.u.nodes[i].launch # l
    BY <1>1 DEF RollD, KindsOK
  <1>3. FirstIndex(x.u.nodes, LAMBDA n : n.launch = l) = 0
    BY <1>2, FirstIndexNone
  <1>4. Proven(x.u, l)
    BY <1>1 DEF Unproven
  <1> QED
    BY <1>1, <1>3, <1>4 DEF Proven

(* No target is being started again but by an epoch update on trial, or    *)
(* going back from it.                                                      *)
LEMMA DueEmptyR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).form # "epoch" \/ U(w).phase \notin {"trial", "switching"}
  PROVE  U(w).trelaunchDue = {}
  BY DEF WorldR, RollD, DueOK, U

-----------------------------------------------------------------------------
(* Changes of the update's tracked fields.                                  *)

(* Every change of the update record below keeps the typing.                *)
LEMMA SetUFieldOK ==
  ASSUME NEW w, WorldOK(w), NEW f \in UFields \ SeqUFields, NEW v
  PROVE  WorldOK(SetU(w, f, v))
  BY SetUW

LEMMA SetUAckedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v,
         GenOn(w.d) /\ U(w).phase = "switching" /\ U(w).back =>
            \A i \in v : i \in DOMAIN U(w).nodes /\ SafeOut(U(w).nodes[i].launch, w.out)
  PROVE  /\ WorldR(SetU(w, "acked", v), b) /\ SetU(w, "acked", v).d.active = w.d.active
         /\ SetU(w, "acked", v).d.cont = w.d.cont
         /\ U(SetU(w, "acked", v)) = [U(w) EXCEPT !.acked = v]
         /\ \A g \in UFields \ {"acked"} : U(SetU(w, "acked", v))[g] = U(w)[g]
         /\ SetU(w, "acked", v).out = w.out /\ U(SetU(w, "acked", v)).acked = v
         /\ U(SetU(w, "acked", v)).nodes = U(w).nodes /\ U(SetU(w, "acked", v)).phase = U(w).phase
         /\ U(SetU(w, "acked", v)).back = U(w).back /\ U(SetU(w, "acked", v)).form = U(w).form
         /\ U(SetU(w, "acked", v)).program = U(w).program
  <1> DEFINE w2 == SetU(w, "acked", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["acked"] = v] /\ U(w2).acked = v
        /\ \A g \in UFields \ {"acked"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. SafeOK(GenOn(w.d), u.phase, u.back, v, u.nodes, w.out)
    BY <1>5 DEF RollD, SafeOK, U
  <1>7. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6 DEF RollD, U
  <1>8. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>7, <1>8 DEF WorldR

LEMMA SetUTexitedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, U(w).texited \subseteq v,
         EpochOn(w.d) => \A l \in v : Dead(l)
  PROVE  /\ WorldR(SetU(w, "texited", v), b) /\ SetU(w, "texited", v).d.active = w.d.active
         /\ SetU(w, "texited", v).d.cont = w.d.cont
         /\ U(SetU(w, "texited", v)) = [U(w) EXCEPT !.texited = v]
         /\ \A g \in UFields \ {"texited"} : U(SetU(w, "texited", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "texited", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["texited"] = v] /\ U(w2).texited = v
        /\ \A g \in UFields \ {"texited"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) \subseteq Unproven(u, c.stopped)
    BY <1>2, <1>3, UnprovenShrink
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. DueOK(u.trelaunchDue, u.targets, v, u.form, u.phase)
    BY <1>5 DEF RollD, DueOK, U
  <1>7. DeadOK(EpochOn(w.d), u.phase, v, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>4u, <1>5 DEF RollD, DeadOK, U
  <1>8. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6, <1>7 DEF RollD, U
  <1>9. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>10. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), v, u.tstaying, u.nodes,
              w.out)
    BY <1>9 DEF RelOK
  <1>11. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>10 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>8, <1>11 DEF WorldR

(* The targets drain: a rollback's claims may start (`PhaseOK`).             *)
LEMMA SetUTdrainingR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  /\ WorldR(SetU(w, "tdraining", TRUE), b) /\ SetU(w, "tdraining", TRUE).d.active = w.d.active
         /\ SetU(w, "tdraining", TRUE).d.cont = w.d.cont /\ SetU(w, "tdraining", TRUE).out = w.out
         /\ U(SetU(w, "tdraining", TRUE)).tdraining
         /\ \A g \in UFields \ {"tdraining"} : U(SetU(w, "tdraining", TRUE))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "tdraining", TRUE)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c /\ U(w2).tdraining
        /\ \A g \in UFields \ {"tdraining"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. PhaseOK(EpochOn(w.d), u.form, u.program.on, u.phase, u.back, c.k, c.finish.k, c.next, u.launches, TRUE)
    BY <1>5 DEF RollD, PhaseOK, U
  <1>7. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6 DEF RollD, U
  <1>8. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>7, <1>8 DEF WorldR

(* More targets keep serving a replica, while the update, which has         *)
(* targets, switches back and its targets do not drain yet: no rollback's   *)
(* claims run (`PhaseOK`), the update is not rolled back, and the targets   *)
(* it stops are fewer.                                                      *)
LEMMA SetUTstayingR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, U(w).tstaying \subseteq v, ~U(w).tdraining,
         U(w).phase = "switching", DOMAIN U(w).targets # {}
  PROVE  /\ WorldR(SetU(w, "tstaying", v), b) /\ SetU(w, "tstaying", v).d.active = w.d.active
         /\ SetU(w, "tstaying", v).d.cont = w.d.cont /\ SetU(w, "tstaying", v).out = w.out
         /\ U(SetU(w, "tstaying", v)).tstaying = v
         /\ \A g \in UFields \ {"tstaying"} : U(SetU(w, "tstaying", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "tstaying", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c /\ U(w2).tstaying = v
        /\ \A g \in UFields \ {"tstaying"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  \* The targets do not drain, so no rollback's claims run; the update is not rolled back.
  <1>6. ~(c.k = "claims" /\ c.finish.k = "rollback")
    BY <1>5 DEF RollD, PhaseOK, U
  <1>7. DeadOK(EpochOn(w.d), u.phase, u.texited, TL(u) \ v, c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(u, c.stopped))
    BY <1>5, <1>6 DEF RollD, DeadOK, U
  <1>7a. StayOK(v, u.targets, c.k, c.finish.k, c.steps)
    BY <1>6 DEF StayOK
  <1>8. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>7, <1>7a DEF RollD, U
  <1>9. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, v, u.nodes, w.out)
    BY <1>5 DEF RollRel, RelOK, U
  <1>10. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>9 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>8, <1>10 DEF WorldR

(* More previous engines counted proven ended: the claims await fewer.     *)
LEMMA SetUPrevExitedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, U(w).prevExited \subseteq v
  PROVE  /\ WorldR(SetU(w, "prevExited", v), b) /\ SetU(w, "prevExited", v).d.active = w.d.active
         /\ SetU(w, "prevExited", v).d.cont = w.d.cont
         /\ U(SetU(w, "prevExited", v)) = [U(w) EXCEPT !.prevExited = v]
         /\ \A g \in UFields \ {"prevExited"} : U(SetU(w, "prevExited", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "prevExited", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["prevExited"] = v] /\ U(w2).prevExited = v
        /\ \A g \in UFields \ {"prevExited"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets
        /\ U(w2).program = u.program
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) \subseteq Unproven(u, c.stopped)
    BY <1>2, <1>3, UnprovenShrink
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>4u, <1>5 DEF RollD, DeadOK, U
  <1>7. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6 DEF RollD, U
  <1>8. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>7, <1>8 DEF WorldR

(* A target proven ended is started again by an epoch update on trial or     *)
(* switching forward or back, while no rollback's claims run.               *)
LEMMA SetUDueR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j \in DOMAIN U(w).targets, U(w).targets[j].launch \in U(w).texited,
         U(w).form = "epoch", U(w).phase \in {"trial", "switching"},
         ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback")
  PROVE  /\ WorldR(SetU(w, "trelaunchDue", U(w).trelaunchDue \cup {j}), b)
         /\ SetU(w, "trelaunchDue", U(w).trelaunchDue \cup {j}).d.active = w.d.active
         /\ SetU(w, "trelaunchDue", U(w).trelaunchDue \cup {j}).d.cont = w.d.cont
         /\ SetU(w, "trelaunchDue", U(w).trelaunchDue \cup {j}).out = w.out
         /\ \A g \in UFields \ {"trelaunchDue"} : U(SetU(w, "trelaunchDue", U(w).trelaunchDue \cup {j}))[g] = U(w)[g]
  <1> DEFINE u == U(w)
             v == u.trelaunchDue \cup {j}
             w2 == SetU(w, "trelaunchDue", v)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["trelaunchDue"] = v] /\ U(w2).trelaunchDue = v
        /\ \A g \in UFields \ {"trelaunchDue"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).prevExited = u.prevExited /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets
        /\ U(w2).program = u.program
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d)
        /\ Decided(w2.d) = Decided(w.d) /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. DueOK(v, u.targets, u.texited, u.form, u.phase)
    BY <1>5 DEF RollD, DueOK, U
  <1>7. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               v, Unproven(u, c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  <1>8. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6, <1>7 DEF RollD, U
  <1>9. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>8, <1>9 DEF WorldR

(* Targets stop being started again.                                         *)
LEMMA SetUDueShrinkR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, v \subseteq U(w).trelaunchDue
  PROVE  /\ WorldR(SetU(w, "trelaunchDue", v), b)
         /\ SetU(w, "trelaunchDue", v).d.active = w.d.active
         /\ SetU(w, "trelaunchDue", v).d.cont = w.d.cont
         /\ SetU(w, "trelaunchDue", v).out = w.out
         /\ \A g \in UFields \ {"trelaunchDue"} : U(SetU(w, "trelaunchDue", v))[g] = U(w)[g]
         /\ U(SetU(w, "trelaunchDue", v)) = [U(w) EXCEPT !.trelaunchDue = v]
  <1> DEFINE u == U(w)
             w2 == SetU(w, "trelaunchDue", v)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["trelaunchDue"] = v] /\ U(w2).trelaunchDue = v
        /\ \A g \in UFields \ {"trelaunchDue"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).prevExited = u.prevExited /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets
        /\ U(w2).program = u.program
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d)
        /\ Decided(w2.d) = Decided(w.d) /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. DueOK(v, u.targets, u.texited, u.form, u.phase)
    BY <1>5 DEF RollD, DueOK, U
  <1>7. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               v, Unproven(u, c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  <1>8. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6, <1>7 DEF RollD, U
  <1>9. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>8, <1>9 DEF WorldR

(* The serving engines' generations change; their launches stay.            *)
LEMMA SetUNodesR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).nodes,
         \A i \in DOMAIN v : v[i].launch = U(w).nodes[i].launch /\ {"gen", "launch"} \subseteq DOMAIN v[i],
         GenForm(w.d) /\ U(w).phase # "committed" => \A i \in DOMAIN v : GenOK(v[i]),
         ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback")
  PROVE  /\ WorldR(SetU(w, "nodes", v), b) /\ SetU(w, "nodes", v).d.active = w.d.active
         /\ SetU(w, "nodes", v).d.cont = w.d.cont
         /\ U(SetU(w, "nodes", v)) = [U(w) EXCEPT !.nodes = v]
         /\ \A g \in UFields \ {"nodes"} : U(SetU(w, "nodes", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "nodes", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUSeqW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["nodes"] = v] /\ U(w2).nodes = v
        /\ \A g \in UFields \ {"nodes"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. KindsOK(v, u.targets, u.launches)
    BY <1>5 DEF RollD, KindsOK, U
  <1>7. GensOK(GenForm(w.d), u.phase, v)
    BY DEF GensOK
  <1>8. SafeOK(GenOn(w.d), u.phase, u.back, u.acked, v, w.out)
    BY <1>5 DEF RollD, SafeOK, U
  <1>9. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  <1>10. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF RollD, U
  <1>11. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>12. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, v,
              w.out)
    BY <1>11 DEF RelOK
  <1>13. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>12 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>10, <1>13 DEF WorldR

(* A relaunch replaces a serving engine of an update that is not of the     *)
(* generation form at a launch no target is at; the claims of its rollback  *)
(* await what they awaited.                                                 *)
LEMMA SetUNodesRelaunchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).form # "generation", NEW v, IsSeq(v),
         \A i \in DOMAIN v : v[i].launch \in Launches /\ Info[v[i].launch].kind # "target"
                            /\ {"gen", "launch"} \subseteq DOMAIN v[i],
         \A i \in DOMAIN v : \A j \in DOMAIN U(w).targets : v[i].launch # U(w).targets[j].launch,
         EpochOn(w.d) /\ w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback" /\ w.d.cont.ticket = 0 =>
            Unproven([U(w) EXCEPT !.nodes = v], w.d.cont.stopped) \subseteq w.d.cont.awaiting
  PROVE  /\ WorldR(SetU(w, "nodes", v), b) /\ SetU(w, "nodes", v).d.active = w.d.active
         /\ SetU(w, "nodes", v).d.cont = w.d.cont
         /\ U(SetU(w, "nodes", v)) = [U(w) EXCEPT !.nodes = v]
         /\ \A g \in UFields \ {"nodes"} : U(SetU(w, "nodes", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "nodes", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUSeqW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["nodes"] = v] /\ U(w2).nodes = v
        /\ \A g \in UFields \ {"nodes"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).targets = u.targets /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
        /\ ~GenOn(w.d) /\ ~GenForm(w.d)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. KindsOK(v, u.targets, u.launches)
    BY <1>5 DEF RollD, KindsOK, U
  <1>7. GensOK(GenForm(w.d), u.phase, v) /\ SafeOK(GenOn(w.d), u.phase, u.back, u.acked, v, w.out)
    BY <1>4 DEF GensOK, SafeOK
  <1>8. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>2, <1>5 DEF RollD, DeadOK, U
  <1>9. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF RollD, U
  <1>10. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>11. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, v,
              w.out)
    BY <1>10 DEF RelOK
  <1>12. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>11 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>9, <1>12 DEF WorldR

LEMMA SetUTargetsSameR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).targets,
         \A j \in DOMAIN v : v[j].launch = U(w).targets[j].launch /\ "launch" \in DOMAIN v[j]
  PROVE  /\ WorldR(SetU(w, "targets", v), b) /\ SetU(w, "targets", v).d.active = w.d.active
         /\ SetU(w, "targets", v).d.cont = w.d.cont
         /\ U(SetU(w, "targets", v)) = [U(w) EXCEPT !.targets = v]
         /\ \A g \in UFields \ {"targets"} : U(SetU(w, "targets", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "targets", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUSeqW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["targets"] = v] /\ U(w2).targets = v
        /\ \A g \in UFields \ {"targets"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(U(w2)) = TL(u)
    BY <1>2, <1>3, TLSame DEF GenOn, GenForm, EpochOn, Decided, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>2, <1>3 DEF Unproven, Proven
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. KindsOK(u.nodes, v, u.launches)
    BY <1>5 DEF RollD, KindsOK, U
  <1>7. DueOK(u.trelaunchDue, v, u.texited, u.form, u.phase)
    BY <1>5 DEF RollD, DueOK, U
  <1>7a. StayOK(u.tstaying, v, c.k, c.finish.k, c.steps)
    BY <1>5 DEF RollD, StayOK, U
  <1>8. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6, <1>7, <1>7a DEF RollD, U
  <1>9. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>5 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>8, <1>9 DEF WorldR

LEMMA SetUTargetsAppendR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW t, t.launch \in Launches, Info[t.launch].kind = "target",
         "launch" \in DOMAIN t,
         w.d.cont.k # "claims", U(w).phase # "rolled_back"
  PROVE  /\ WorldR(SetU(w, "targets", Append(U(w).targets, t)), b)
         /\ SetU(w, "targets", Append(U(w).targets, t)).d.active = w.d.active
         /\ SetU(w, "targets", Append(U(w).targets, t)).d.cont = w.d.cont
         /\ \A g \in UFields \ {"targets"} : U(SetU(w, "targets", Append(U(w).targets, t)))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "targets", Append(U(w).targets, t))
             u == U(w)
             c == w.d.cont
  <1>0. /\ IsSeq(u.targets) /\ Len(u.targets) \in Nat /\ DOMAIN u.targets = 1..Len(u.targets)
        /\ IsSeq(Append(u.targets, t)) /\ DOMAIN Append(u.targets, t) = 1..(Len(u.targets) + 1)
        /\ \A i \in 1..Len(u.targets) : Append(u.targets, t)[i] = u.targets[i]
        /\ Append(u.targets, t)[Len(u.targets) + 1] = t
    BY WorldFactsR, IsSeqLen, IsSeqAppend
  \* Each index of the appended targets is an earlier target's or the new one's.
  <1>0a. \A j \in DOMAIN Append(u.targets, t) :
           (j \in DOMAIN u.targets /\ Append(u.targets, t)[j] = u.targets[j])
           \/ (j = Len(u.targets) + 1 /\ Append(u.targets, t)[j] = t)
    BY <1>0
  <1>0c. \A j \in DOMAIN u.targets : j \in DOMAIN Append(u.targets, t) /\ Append(u.targets, t)[j] = u.targets[j]
    BY <1>0
  <1>0b. TL(u) \subseteq TL([targets |-> Append(u.targets, t)])
    <2> SUFFICES ASSUME NEW x \in TL(u) PROVE x \in TL([targets |-> Append(u.targets, t)])
      OBVIOUS
    <2>1. PICK j \in DOMAIN u.targets : u.targets[j].launch = x
      BY DEF TL
    <2>2. j \in DOMAIN Append(u.targets, t) /\ Append(u.targets, t)[j].launch = x
      BY <1>0, <2>1
    <2> QED
      BY <2>2 DEF TL
  <1>1. WorldOK(w2)
    BY <1>0, SetUSeqW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["targets"] = Append(U(w).targets, t)] /\ U(w2).targets = Append(U(w).targets, t)
        /\ \A g \in UFields \ {"targets"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(u) \subseteq TL(U(w2))
    BY <1>0b, <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. KindsOK(u.nodes, Append(u.targets, t), u.launches)
    <2>1. KindsOK(u.nodes, u.targets, u.launches)
      BY <1>5 DEF RollD, U
    \* The spawned target is of kind "target", which no serving engine is.
    <2>2. \A i \in DOMAIN u.nodes : u.nodes[i].launch # t.launch
      BY <2>1 DEF KindsOK
    <2> QED
      BY <1>0, <1>0a, <2>1, <2>2 DEF KindsOK
  <1>7. DueOK(u.trelaunchDue, Append(u.targets, t), u.texited, u.form, u.phase)
    BY <1>0c, <1>5 DEF RollD, DueOK, U
  <1>8. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(U(w2)), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  \* The appended targets have one at least; no claims run.
  <1>8a. StayOK(u.tstaying, Append(u.targets, t), c.k, c.finish.k, c.steps)
    BY <1>0 DEF StayOK
  <1>9. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>8a DEF RollD, U
  <1>10. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>11. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(U(w2)), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>10, <1>4 DEF RelOK
  <1>12. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>11 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>9, <1>12 DEF WorldR

(* A target lost on trial is started again at a launch of kind "relaunch"  *)
(* in its place, one no serving engine is at; its earlier launch was proven *)
(* ended, so the targets the base names stay targets or proven ended.       *)
LEMMA SetUTargetsRelaunchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j \in DOMAIN U(w).targets, U(w).targets[j].launch \in U(w).texited,
         j \notin U(w).trelaunchDue, U(w).phase # "rolled_back",
         ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback"),
         NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).targets,
         \A k \in DOMAIN v : k # j => v[k].launch = U(w).targets[k].launch,
         v[j].launch \in Launches, Info[v[j].launch].kind = "relaunch", v[j].launch \notin NL(U(w)),
         \A k \in DOMAIN v : "launch" \in DOMAIN v[k]
  PROVE  /\ WorldR(SetU(w, "targets", v), b) /\ SetU(w, "targets", v).d.active = w.d.active
         /\ SetU(w, "targets", v).d.cont = w.d.cont
         /\ U(SetU(w, "targets", v)) = [U(w) EXCEPT !.targets = v]
         /\ \A g \in UFields \ {"targets"} : U(SetU(w, "targets", v))[g] = U(w)[g]
  <1> DEFINE w2 == SetU(w, "targets", v)
             u == U(w)
             c == w.d.cont
  \* The relaunched target's earlier launch was proven ended; the others stay.
  <1>4t. TL(u) \subseteq TL([targets |-> v]) \cup u.texited
    <2> SUFFICES ASSUME NEW x \in TL(u), x \notin u.texited PROVE x \in TL([targets |-> v])
      OBVIOUS
    <2>1. PICK k \in DOMAIN u.targets : u.targets[k].launch = x
      BY DEF TL
    <2>2. k # j /\ k \in DOMAIN v /\ v[k].launch = x
      BY <2>1
    <2> QED
      BY <2>2 DEF TL
  <1>1. WorldOK(w2)
    BY SetUSeqW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["targets"] = v] /\ U(w2).targets = v
        /\ \A g \in UFields \ {"targets"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).program = u.program
    BY <1>2 DEF UFields
  <1>4. /\ GenOn(w2.d) = GenOn(w.d) /\ GenForm(w2.d) = GenForm(w.d) /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d)
        /\ TL(u) \subseteq TL(U(w2)) \cup u.texited
    BY <1>2, <1>3, <1>4t DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. KindsOK(u.nodes, v, u.launches)
    <2>1. KindsOK(u.nodes, u.targets, u.launches)
      BY <1>5 DEF RollD, U
    \* The relaunched target is at no serving engine's launch; the others are where they were.
    <2>2. \A i \in DOMAIN u.nodes : \A k \in DOMAIN v : u.nodes[i].launch # v[k].launch
      <3> SUFFICES ASSUME NEW i \in DOMAIN u.nodes, NEW k \in DOMAIN v PROVE u.nodes[i].launch # v[k].launch
        OBVIOUS
      <3>1. CASE k = j
        BY <3>1 DEF NL
      <3>2. CASE k # j
        BY <2>1, <3>2 DEF KindsOK
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2 DEF KindsOK
  <1>7. DueOK(u.trelaunchDue, v, u.texited, u.form, u.phase)
    BY <1>5 DEF RollD, DueOK, U
  <1>8. DeadOK(EpochOn(w.d), u.phase, u.texited, Leaving(U(w2)), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
               u.trelaunchDue, Unproven(U(w2), c.stopped))
    BY <1>5 DEF RollD, DeadOK, U
  <1>8a. StayOK(u.tstaying, v, c.k, c.finish.k, c.steps)
    BY <1>5 DEF RollD, StayOK, U
  <1>9. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>8a DEF RollD, U
  <1>10. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>11. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(U(w2)), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>10, <1>4 DEF RelOK
  <1>12. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>11 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>9, <1>12 DEF WorldR

LEMMA SetUProgramR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, ProgramOK(v),
         v.on = U(w).program.on \/ (~v.on /\ U(w).phase = "preparing")
  PROVE  /\ WorldR(SetU(w, "program", v), b) /\ SetU(w, "program", v).d.active = w.d.active
         /\ SetU(w, "program", v).d.cont = w.d.cont
         /\ U(SetU(w, "program", v)) = [U(w) EXCEPT !.program = v]
         /\ \A g \in UFields \ {"program"} : U(SetU(w, "program", v))[g] = U(w)[g]
         /\ SetU(w, "program", v).out = w.out /\ U(SetU(w, "program", v)).program = v
  <1> DEFINE w2 == SetU(w, "program", v)
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w2)
    BY SetUProgramW DEF WorldR
  <1>2a. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>2. /\ w2.out = w.out /\ w2.d.active = w.d.active /\ w2.d.ended = w.d.ended
        /\ w2.d.ticket = w.d.ticket /\ w2.d.cont = c
        /\ U(w2) = [u EXCEPT !["program"] = v] /\ U(w2).program = v
        /\ \A g \in UFields \ {"program"} : U(w2)[g] = u[g]
    BY <1>2a DEF SetU, U, DFields, UFields
  <1>3. /\ U(w2).n = u.n /\ U(w2).form = u.form /\ U(w2).phase = u.phase /\ U(w2).back = u.back
        /\ U(w2).acked = u.acked /\ U(w2).texited = u.texited /\ U(w2).launches = u.launches
        /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).prevExited = u.prevExited
        /\ U(w2).tdraining = u.tdraining /\ U(w2).tstaying = u.tstaying
        /\ U(w2).nodes = u.nodes /\ U(w2).targets = u.targets
    BY <1>2 DEF UFields
  <1>4. /\ EpochOn(w2.d) = EpochOn(w.d) /\ Decided(w2.d) = Decided(w.d) /\ TL(U(w2)) = TL(u)
        /\ GenOn(w2.d) = (w.d.active /\ u.form = "generation" /\ ~v.on)
        /\ (GenOn(w.d) => GenOn(w2.d)) /\ GenForm(w2.d) = GenForm(w.d)
    BY <1>2, <1>3 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>4u. Unproven(U(w2), c.stopped) = Unproven(u, c.stopped)
    BY <1>3, UnprovenSame
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. GensOK(GenForm(w2.d), u.phase, u.nodes)
    BY <1>4, <1>5 DEF RollD, U
  <1>7. PhaseOK(EpochOn(w.d), u.form, v.on, u.phase, u.back, c.k, c.finish.k, c.next, u.launches, u.tdraining)
    BY <1>5 DEF RollD, PhaseOK, U
  <1>8. SafeOK(GenOn(w2.d), u.phase, u.back, u.acked, u.nodes, w.out)
    BY <1>4, <1>5 DEF RollD, SafeOK, GenOn, GenForm, U
  <1>9. RollD(w2.d, w2.out)
    BY <1>2, <1>3, <1>4, <1>4u, <1>5, <1>6, <1>7, <1>8 DEF RollD, U
  <1>10. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>5 DEF RollRel, U
  <1>11. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w2.d), TL(u), u.texited, u.tstaying, u.nodes,
              w.out)
    BY <1>10, <1>4 DEF RelOK
  <1>12. RollRel(w2, b)
    BY <1>2, <1>3, <1>4, <1>11 DEF RollRel, U
  <1> QED
    BY <1>1, <1>2, <1>3, <1>9, <1>12 DEF WorldR

(* A generation update goes back: failed, back, switching, nothing acked.   *)
LEMMA BackEnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase \in {"switching", "trial"}
  PROVE  LET w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
         IN /\ WorldR(w1, b) /\ w1.d.active = w.d.active /\ w1.d.cont = w.d.cont /\ w1.out = w.out
            /\ U(w1).nodes = U(w).nodes /\ U(w1).targets = U(w).targets /\ U(w1).acked = {}
            /\ U(w1).phase = "switching" /\ U(w1).back /\ U(w1).form = U(w).form
            /\ U(w1).program = U(w).program /\ U(w1).texited = U(w).texited
  <1> DEFINE w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
             u == U(w)
             c == w.d.cont
  <1>1. WorldOK(w1)
    BY SetUFieldOK, EnterW DEF WorldR, UFields, SeqUFields
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  <1>3. /\ w1.out = w.out /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended /\ w1.d.ticket = w.d.ticket
        /\ w1.d.cont = c
    BY <1>2 DEF Enter, SetU, DFields
  <1>4. /\ U(w1).phase = "switching" /\ U(w1).acked = {} /\ U(w1).back = TRUE
        /\ U(w1).n = u.n /\ U(w1).form = u.form /\ U(w1).texited = u.texited /\ U(w1).launches = u.launches
        /\ U(w1).trelaunchDue = u.trelaunchDue /\ U(w1).prevExited = u.prevExited
        /\ U(w1).tdraining = u.tdraining /\ U(w1).tstaying = u.tstaying
        /\ U(w1).nodes = u.nodes /\ U(w1).targets = u.targets /\ U(w1).program = u.program
    BY <1>2 DEF Enter, SetU, U, DFields, UFields
  <1>5. /\ GenOn(w1.d) = GenOn(w.d) /\ GenForm(w1.d) = GenForm(w.d) /\ EpochOn(w1.d) = EpochOn(w.d) /\ TL(U(w1)) = TL(u)
        /\ Decided(w1.d) = FALSE
    BY <1>3, <1>4 DEF GenOn, GenForm, EpochOn, TL, Decided, U
  <1>5u. Unproven(U(w1), c.stopped) = Unproven(u, c.stopped)
    BY <1>4, UnprovenSame
  <1>6. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>7. ~CommitSent(w.out)
    BY <1>6 DEF RollD, CommitOK, Decided, U
  <1>8. /\ BaseOK(w.d.ticket, w.d.ended, w.d.active, c.k, "switching")
        /\ GensOK(GenForm(w.d), "switching", u.nodes)
        /\ DueOK(u.trelaunchDue, u.targets, u.texited, u.form, "switching")
    BY <1>6 DEF RollD, BaseOK, GensOK, DueOK, U
  <1>9. PhaseOK(EpochOn(w.d), u.form, u.program.on, "switching", TRUE, c.k, c.finish.k, c.next, u.launches, u.tdraining)
    BY <1>6 DEF RollD, PhaseOK, U
  <1>10. /\ SafeOK(GenOn(w.d), "switching", TRUE, {}, u.nodes, w.out)
         /\ DeadOK(EpochOn(w.d), "switching", u.texited, Leaving(u), c.k, c.finish.k, c.stopped, c.ticket, c.awaiting,
                   u.trelaunchDue, Unproven(u, c.stopped))
         /\ CommitOK(w.d.active, FALSE, w.out)
    BY <1>6, <1>7 DEF RollD, SafeOK, DeadOK, CommitOK, U
  <1>11. RollD(w1.d, w1.out)
    BY <1>3, <1>4, <1>5, <1>5u, <1>6, <1>8, <1>9, <1>10 DEF RollD, U
  <1>12a. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>6 DEF RollRel, U
  <1>12b. RelOK(b, w.d.active, w.d.ended, "switching", u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>12a DEF RelOK
  <1>12. RollRel(w1, b)
    BY <1>3, <1>4, <1>5, <1>12b DEF RollRel, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>11, <1>12 DEF WorldR

-----------------------------------------------------------------------------
(* What the inputs the daemon takes state, relative to the base `b`.       *)

EvFact(e, b) ==
    /\ e.k = "exit" => Dead(e.launch) /\ ~Alive(e.launch)
    /\ e.k = "report" /\ e.r.k = "rolled_back" /\ e.r.n = b.u.n =>
          /\ Safe(e.launch)
          /\ b.active /\ b.u.phase = "preparing" => e.launch \notin NL(b.u)
    /\ e.k = "report" /\ e.r.k = "prepared" /\ e.r.n = b.u.n => NodeGenOK(e.launch, e.r.g)

DoneFactR(i, b) ==
    /\ i.effect.k \in {"stop", "revoke"} /\ i.outcome.k = "done" => Dead(i.effect.launch)
    /\ i.effect.k = "command" /\ i.effect.n \in {0, b.u.n} /\ GenOn(b) /\ b.u.phase \in {"switching", "trial"}
       /\ ~b.u.back =>
          Safe(i.effect.launch)
    /\ i.effect.k = "relaunch" =>
          /\ ~(b.active /\ b.u.form = "generation")
          \* The engine started again is at a launch no serving engine or target of the update is
          \* at (`ConvergenceSafety`'s `RelaunchedFresh`, checked in TLC).
          /\ i.outcome.k = "started" =>
                /\ i.effect.launch \in DOMAIN Relaunch /\ i.outcome.launch = Relaunch[i.effect.launch]
                /\ i.outcome.launch \notin NL(b.u) \cup TL(b.u)


(* A program update goes back: its continuation is dropped, it is failed,   *)
(* back and switching. An update neither preparing nor committed is active *)
(* (`BaseOK`), and a program update is of the generation form.              *)
LEMMA ProgramBackEnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).program.on, U(w).phase \notin {"preparing", "committed"}
  PROVE  LET w1 == Enter(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "back", TRUE), "switching")
         IN /\ WorldR(w1, b) /\ w1.d.active = w.d.active /\ w1.d.cont.k = "none" /\ U(w1).program = U(w).program
            /\ U(w1).phase = "switching" /\ U(w1).back
  <1> DEFINE w1 == Enter(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "back", TRUE), "switching")
             u == U(w)
  <1>1. WorldOK(w1)
    BY SetContW, NoContOK, SetUFieldOK, EnterW DEF WorldR, UFields, SeqUFields
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ DOMAIN u = UFields
    BY WorldFactsR
  \* The continuation dropped, then the flags: two worlds on the way.
  <1> DEFINE y == SetU(SetCont(w, NoCont), "failed", TRUE)
  <1>2b. /\ DOMAIN y = {"d", "out"} /\ DOMAIN y.d = DFields /\ DOMAIN U(y) = UFields
         /\ y.out = w.out /\ y.d.active = w.d.active /\ y.d.ended = w.d.ended /\ y.d.ticket = w.d.ticket
         /\ y.d.cont = NoCont /\ U(y) = [u EXCEPT !.failed = TRUE]
    BY <1>2 DEF SetU, SetCont, U, DFields
  <1>3. /\ w1.out = w.out /\ w1.d.active = w.d.active /\ w1.d.ended = w.d.ended /\ w1.d.ticket = w.d.ticket
        /\ w1.d.cont = NoCont
        /\ U(w1) = [U(y) EXCEPT !.back = TRUE, !.phase = "switching", !.acked = {}]
    BY <1>2b DEF Enter, SetU, U, DFields
  \* Field by field, with the two worlds opaque: the flags and the phase change no other field.
  <1>4f. /\ \A g \in UFields \ {"failed"} : U(y)[g] = u[g]
         /\ \A g \in UFields \ {"back", "phase", "acked"} : U(w1)[g] = U(y)[g]
         /\ U(w1).phase = "switching" /\ U(w1).acked = {} /\ U(w1).back = TRUE
    <2> HIDE DEF y, w1
    <2>1. \A g \in UFields \ {"failed"} : U(y)[g] = u[g]
      <3> SUFFICES ASSUME NEW g \in UFields \ {"failed"} PROVE U(y)[g] = u[g]
        OBVIOUS
      <3> QED
        BY <1>2, <1>2b
    <2>2. \A g \in UFields \ {"back", "phase", "acked"} : U(w1)[g] = U(y)[g]
      <3> SUFFICES ASSUME NEW g \in UFields \ {"back", "phase", "acked"} PROVE U(w1)[g] = U(y)[g]
        OBVIOUS
      <3> QED
        BY <1>2b, <1>3
    <2>3. U(w1).phase = "switching" /\ U(w1).acked = {} /\ U(w1).back = TRUE
      BY <1>2b, <1>3 DEF UFields
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>4a. /\ U(y).n = u.n /\ U(y).form = u.form /\ U(y).texited = u.texited /\ U(y).launches = u.launches
         /\ U(y).trelaunchDue = u.trelaunchDue /\ U(y).prevExited = u.prevExited
         /\ U(y).tdraining = u.tdraining /\ U(y).tstaying = u.tstaying
         /\ U(y).nodes = u.nodes /\ U(y).targets = u.targets /\ U(y).program = u.program
    <2> HIDE DEF y, w1
    <2> QED
      BY <1>4f DEF UFields
  <1>4. /\ U(w1).phase = "switching" /\ U(w1).acked = {} /\ U(w1).back = TRUE
        /\ U(w1).n = u.n /\ U(w1).form = u.form /\ U(w1).texited = u.texited /\ U(w1).launches = u.launches
        /\ U(w1).trelaunchDue = u.trelaunchDue /\ U(w1).prevExited = u.prevExited
        /\ U(w1).tdraining = u.tdraining /\ U(w1).tstaying = u.tstaying
        /\ U(w1).nodes = u.nodes /\ U(w1).targets = u.targets /\ U(w1).program = u.program
    <2> HIDE DEF y, w1
    <2> QED
      BY <1>4a, <1>4f DEF UFields
  <1>5. RollD(w.d, w.out) /\ RollRel(w, b)
    BY DEF WorldR
  <1>6. w.d.active /\ u.form = "generation" /\ u.trelaunchDue = {} /\ ~CommitSent(w.out)
    BY <1>5 DEF RollD, BaseOK, PhaseOK, DueOK, CommitOK, Decided, U
  <1>7. /\ ~GenOn(w1.d) /\ ~EpochOn(w1.d) /\ ~Decided(w1.d) /\ w1.d.active /\ TL(U(w1)) = TL(u)
        /\ ~GenOn(w.d) /\ ~EpochOn(w.d) /\ GenForm(w1.d) = GenForm(w.d)
    BY <1>3, <1>4, <1>6 DEF GenOn, GenForm, EpochOn, Decided, TL, U
  <1>8. NoCont.k = "none"
    BY DEF NoCont
  <1>9. /\ BaseOK(w.d.ticket, w.d.ended, w.d.active, NoCont.k, "switching")
        /\ KindsOK(u.nodes, u.targets, u.launches)
        /\ GensOK(GenForm(w1.d), "switching", u.nodes)
        /\ DueOK(u.trelaunchDue, u.targets, u.texited, u.form, "switching")
        /\ PhaseOK(EpochOn(w1.d), u.form, u.program.on, "switching", TRUE, NoCont.k, NoCont.finish.k, NoCont.next,
                   u.launches, u.tdraining)
        /\ SafeOK(GenOn(w1.d), "switching", TRUE, {}, u.nodes, w.out)
        /\ DeadOK(EpochOn(w1.d), "switching", u.texited, Leaving(u), NoCont.k, NoCont.finish.k, NoCont.stopped,
                  NoCont.ticket, NoCont.awaiting, u.trelaunchDue, Unproven(U(w1), NoCont.stopped))
        /\ CommitOK(w.d.active, Decided(w1.d), w.out)
        /\ StayOK(u.tstaying, u.targets, NoCont.k, NoCont.finish.k, NoCont.steps)
    BY <1>5, <1>6, <1>7, <1>8 DEF RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, StayOK, U
  <1>10. RollD(w1.d, w1.out)
    BY <1>3, <1>4, <1>7, <1>9 DEF RollD, U
  <1>11a. RelOK(b, w.d.active, w.d.ended, u.phase, u.n, u.form, GenOn(w.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>5 DEF RollRel, U
  <1>11b. RelOK(b, w.d.active, w.d.ended, "switching", u.n, u.form, GenOn(w1.d), TL(u), u.texited, u.tstaying, u.nodes, w.out)
    BY <1>6, <1>7, <1>11a DEF RelOK
  <1>11. RollRel(w1, b)
    BY <1>3, <1>4, <1>7, <1>11b DEF RollRel, U
  <1> QED
    BY <1>1, <1>3, <1>4, <1>8, <1>10, <1>11 DEF WorldR

-----------------------------------------------------------------------------
(* What an input brings: an applied update's engines and targets, and the   *)
(* facts of the events and ends the environment gives.                      *)

ApplyFactR(i) ==
    /\ \A j \in DOMAIN i.nodes :
          {"gen", "launch"} \subseteq DOMAIN i.nodes[j] /\ i.nodes[j].gen = 0 /\ i.nodes[j].launch \in Launches /\ Info[i.nodes[j].launch].kind # "target"
    /\ IsSeq(i.launches)
    /\ \A j \in DOMAIN i.launches : i.launches[j].launch \in Launches /\ Info[i.launches[j].launch].kind = "target"

(* The state an input's operators start from: for an apply taken while no  *)
(* update and no retirement is in flight, the update it activates.          *)
ActBase(x, input) ==
    IF input.k = "apply" /\ ~x.active /\ ~x.retirement.on
    THEN [x EXCEPT !.active = TRUE, !.u = NewUpdate(input, x)]
    ELSE x

InputFactR(x, input) ==
    /\ input.k = "apply" => ApplyFactR(input) /\ (~x.active => x.cont.k = "none")
    /\ input.k = "advance" => \A j \in 1..Len(input.events) : EvFact(input.events[j], x)
    /\ input.k = "done" => DoneFactR(input, x)


(* The state an input is taken in, with nothing sent yet.                   *)
LEMMA BaseR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>)
  PROVE  WorldR([d |-> x, out |-> << >>], x)
  <1> DEFINE w == [d |-> x, out |-> << >>]
  <1>1. WorldOK(w) /\ w.d = x /\ w.out = << >> /\ Len(w.out) = 0
    BY IsSeqEmpty DEF WorldOK
  <1>2. ~CommitSent(w.out) /\ ~\E i \in 1..Len(w.out) : w.out[i].k = "switch"
    BY <1>1 DEF CommitSent
  <1>3. RollRel(w, x)
    BY <1>1, <1>2 DEF RollRel, RelOK, U, TL
  <1> QED
    BY <1>1, <1>3 DEF WorldR

(* An update activated in a state with none active, no retirement in       *)
(* flight and nothing ended.                                                *)
LEMMA ActivateR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), ~x.active, ~x.retirement.on, x.cont.k = "none",
         NEW input, input.k = "apply", ApplyOK(input), ApplyFactR(input),
         NEW w1, WorldOK(w1), w1.out = << >>, w1.d.active, w1.d.u = NewUpdate(input, x), w1.d.ended = x.ended,
         w1.d.ticket = x.ticket, w1.d.cont = x.cont
  PROVE  WorldR(w1, ActBase(x, input)) /\ U(w1).phase = "preparing"
  <1> DEFINE u == NewUpdate(input, x)
             b == ActBase(x, input)
  <1>1. /\ u.nodes = input.nodes /\ u.targets = << >> /\ u.launches = input.launches /\ u.phase = "preparing"
        /\ ~u.back /\ u.texited = {} /\ u.acked = {} /\ u.trelaunchDue = {} /\ u.n = input.n
        /\ (u.program.on => u.form = "generation") /\ u.tstaying = {}
    BY NoProgramOK DEF NewUpdate, NoUpdate, NoProgram
  <1>2. b = [x EXCEPT !.active = TRUE, !.u = u] /\ b.active /\ b.u = u
    BY DEF ActBase, DaemonOK, DFields
  <1>3. /\ Len(w1.out) = 0 /\ ~CommitSent(w1.out) /\ ~\E i \in 1..Len(w1.out) : w1.out[i].k = "switch"
        /\ x.ticket \in Nat \ {0} /\ IsSeq(x.ended) /\ TL(u) = {}
    BY <1>1, IsSeqEmpty DEF RollD, BaseOK, CommitSent, TL
  <1>4. \A j \in DOMAIN input.nodes : GenOK(input.nodes[j])
    BY DEF ApplyFactR, GenOK, NodeGenOK
  <1>5. RollD(w1.d, w1.out)
    <2>1. BaseOK(w1.d.ticket, w1.d.ended, w1.d.active, w1.d.cont.k, w1.d.u.phase)
      BY <1>1, <1>3 DEF BaseOK
    <2>2. KindsOK(w1.d.u.nodes, w1.d.u.targets, w1.d.u.launches)
      BY <1>1 DEF KindsOK, ApplyFactR
    <2>3. GensOK(GenForm(w1.d), w1.d.u.phase, w1.d.u.nodes)
      BY <1>1, <1>4 DEF GensOK
    <2>4. DueOK(w1.d.u.trelaunchDue, w1.d.u.targets, w1.d.u.texited, w1.d.u.form, w1.d.u.phase)
      BY <1>1 DEF DueOK
    <2>5. PhaseOK(EpochOn(w1.d), w1.d.u.form, w1.d.u.program.on, w1.d.u.phase, w1.d.u.back, w1.d.cont.k,
                  w1.d.cont.finish.k, w1.d.cont.next, w1.d.u.launches, w1.d.u.tdraining)
      BY <1>1 DEF PhaseOK
    <2>6. /\ SafeOK(GenOn(w1.d), w1.d.u.phase, w1.d.u.back, w1.d.u.acked, w1.d.u.nodes, w1.out)
          /\ DeadOK(EpochOn(w1.d), w1.d.u.phase, w1.d.u.texited, Leaving(w1.d.u), w1.d.cont.k, w1.d.cont.finish.k,
                    w1.d.cont.stopped, w1.d.cont.ticket, w1.d.cont.awaiting, w1.d.u.trelaunchDue,
                    Unproven(w1.d.u, w1.d.cont.stopped))
          /\ CommitOK(w1.d.active, Decided(w1.d), w1.out)
      BY <1>1, <1>3 DEF SafeOK, DeadOK, CommitOK
    <2>7. StayOK(w1.d.u.tstaying, w1.d.u.targets, w1.d.cont.k, w1.d.cont.finish.k, w1.d.cont.steps)
      BY <1>1 DEF StayOK
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF RollD
  <1>6. GenOn(b) = GenOn(w1.d) /\ GenForm(b) = GenForm(w1.d) /\ TL(b.u) = TL(U(w1))
    BY <1>2 DEF GenOn, GenForm, U
  <1>7. RollRel(w1, b)
    BY <1>1, <1>2, <1>3, <1>6 DEF RollRel, RelOK, U
  <1> QED
    BY <1>1, <1>5, <1>7 DEF WorldR, U

(* A revision input changes the revisions alone.                            *)
LEMMA RevisionFrameR ==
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

LEMMA PrepareCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW node
  PROVE  WorldR(PrepareCmd(w, node), b) /\ PrepareCmd(w, node).d = w.d
  <1>1. [k |-> "prepare", to |-> node.launch, n |-> U(w).n, g |-> U(w).n + 1].k \in GenCmd \ {"switch", "commit"}
        /\ [k |-> "prepare", to |-> node.launch, n |-> U(w).n, g |-> U(w).n + 1].n = U(w).n
    BY DEF GenCmd
  <1> QED
    BY <1>1, TaggedOutR DEF PrepareCmd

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

(* A grow is a command of the update in flight, so only an active update    *)
(* sends one.                                                              *)

LEMMA GrowOnR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW hosts, NEW engines, IsSeq(engines)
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

LEMMA ReleaseHeldSanitizersR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  /\ WorldR(ReleaseHeldSanitizers(w), b)
         /\ ReleaseHeldSanitizers(w).d.active = w.d.active
         /\ ReleaseHeldSanitizers(w).d.cont = w.d.cont
         /\ \A g \in UFields \ {"sanHeld"} : U(ReleaseHeldSanitizers(w))[g] = U(w)[g]
  <1> DEFINE u == U(w)
             w0 == SetU(w, "sanHeld", {})
             Op(x, i) == IF i \in u.sanHeld /\ i \notin u.prevExited
                         THEN HoldSanitizerAsk(x, u.nodes[i].launch, FALSE)
                         ELSE x
             FoldP(x) == WorldR(x, b) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont /\ U(x) = U(w0)
  <1>0. "sanHeld" \in UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. FoldP(w0) /\ \A g \in UFields \ {"sanHeld"} : U(w0)[g] = u[g]
    BY <1>0, SetUR DEF FoldP
  <1>2. Len(u.nodes) \in Nat
    BY WorldFactsR, IsSeqLen
  <1>3. \A acc : \A i \in 1..Len(u.nodes) : FoldP(acc) => FoldP(Op(acc, i))
    BY HoldSanitizerAskR DEF FoldP
  <1>4. FoldP(FoldRange(Len(u.nodes), w0, Op))
    <2> HIDE DEF Op, FoldP, w0, u
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldRangeInv, IsaM("blast")
  <1> QED
    BY <1>1, <1>4 DEF ReleaseHeldSanitizers, FoldP

(* The storage held for engines not proven ended, a daemon field no fact    *)
(* reads: holding more keeps the update, the continuation, the ticket, the *)
(* outputs and whether an update is active.                                 *)

LEMMA HoldR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW pairs, NEW epochs
  PROVE  /\ WorldR(Hold(w, pairs, epochs), b)
         /\ U(Hold(w, pairs, epochs)) = U(w) /\ Hold(w, pairs, epochs).d.active = w.d.active
         /\ Hold(w, pairs, epochs).d.cont = w.d.cont /\ Ticket(Hold(w, pairs, epochs)) = Ticket(w)
         /\ Hold(w, pairs, epochs).out = w.out
  <1> DEFINE x == [w EXCEPT !.d["held"] = w.d.held \cup {p \in pairs : p[1] \in epochs}]
  <1>0. "held" \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
    BY DEF DFields
  <1>1. WorldR(x, b) /\ x.d.active = w.d.active
    BY <1>0, DFieldR
  <1>2. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR
  <1>3. x.d.u = w.d.u /\ x.d.cont = w.d.cont /\ x.d.ticket = w.d.ticket /\ x.out = w.out
    BY <1>2 DEF DFields
  <1> QED
    BY <1>1, <1>3 DEF Hold, U, Ticket

LEMMA AbandonEndR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW f, NEW stopped, NEW err, NEW reply
  PROVE  WorldR(AbandonEnd(w, f, stopped, err, reply), b)
  <1>1. IsSeq(U(w).nodes)
    BY WorldFactsR
  <1>0. "retire" \in UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>2. WorldR(SetU(w, "retire", U(w).retire \cup {f.epoch}), b)
    BY <1>0, SetUR
  <1>3. WorldR(Hold(w, UnprovenPairs(U(w), stopped), {f.epoch}), b)
    BY HoldR
  <1> QED
    BY <1>1, <1>2, <1>3, GrowOnR, ReleaseHeldSanitizersR, SettleR DEF AbandonEnd

LEMMA BeginAbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k = "abandon", NEW stopped,
         U(w).phase = "abandoned"
  PROVE  WorldR(BeginWith(w, steps, f, stopped, AbandonEnd), b)
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  \* The claims begin from the world that holds the storage of the engines not proven ended, which
  \* keeps the update, so its phase, and whether it is active.
  <1>1. \A pairs, epochs : /\ WorldR(Hold(w, pairs, epochs), b) /\ Hold(w, pairs, epochs).d.active
                           /\ U(Hold(w, pairs, epochs)).phase = "abandoned"
    BY <1>0, HoldR
  <1>2. \A x : WorldR(x, b) /\ U(x).phase = "abandoned" =>
                \A k, s : WorldR(ClaimAsk(SetCont(x, ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})), s), b)
    BY AbandonContR, ClaimAskR
  <1>3. \A x : WorldR(x, b) /\ x.d.active => WorldR(AbandonEnd(x, f, stopped, FALSE, FALSE), b)
    BY AbandonEndR
  <1> QED
    BY <1>1, <1>2, <1>3 DEF BeginWith

LEMMA StartAbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW steps, NEW f, FinishOK(f), f.k = "abandon", NEW stopped,
         U(w).phase = "abandoned"
  PROVE  WorldR(StartWith(w, steps, f, stopped, AbandonEnd), b)
  <1>1. \A a : WorldR(SetCont(w, ClaimsCont(steps, 1, FALSE, f, 0, stopped, a)), b)
    BY AbandonContR
  <1>2. WorldR(BeginWith(w, steps, f, stopped, AbandonEnd), b)
    BY BeginAbandonR
  <1> QED
    BY <1>1, <1>2 DEF StartWith

(* Only an abandoned update's claims are abandon claims: a preparation's      *)
(* continuation ends only while it prepares or once it was abandoned.         *)

LEMMA AbandonClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "abandoned"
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

LEMMA AbandonR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(Abandon(w), b)
  <1> DEFINE u == U(w)
             w0 == SetU(w, "failed", TRUE)
             Op(x, n) == RollbackCmd(x, n, FALSE)
             FoldP(x) == WorldR(x, b) /\ x.d = w0.d
  <1>0. w.d.active /\ u.trelaunchDue = {}
    BY DueEmptyR DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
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
      BY <1>1, RollbackCmdR DEF FoldP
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
    <2>2. WorldR(w2, b) /\ U(w2).phase = "abandoned"
      BY <1>0, <1>1, <2>1, EnterR
    <2> QED
      BY <1>5, <2>2, AbandonClaimsR DEF Abandon
  <1> QED
    BY <1>4, <1>5

(* A change of the retention: the record replaced whole (`SetRetentionR`). *)

LEMMA PrepareClaimedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW f, FinishOK(f)
  PROVE  WorldR(PrepareClaimed(w, f), b)
  <1>0. {"claimed", "retire"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. WorldR(SetU(SetU(w, "claimed", TRUE), "retire", {}), b) /\ SetU(SetU(w, "claimed", TRUE), "retire", {}).d.active
    BY <1>0, SetUR
  <1>2. IsSeq(f.engines)
    BY DEF FinishOK
  <1> QED
    BY <1>1, <1>2, GrowOnR DEF PrepareClaimed

LEMMA ClaimsEndR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped, NEW err,
         NEW reply,
         f.k = "rollback" => EpochOn(w.d) /\ Leaving(U(w)) \subseteq U(w).texited /\ ~Preparing(w.d)
                            /\ U(w).trelaunchDue = {} /\ U(w).back
                            /\ U(w).tstaying \subseteq b.u.tstaying \cup U(w).texited,
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(ClaimsEnd(w, f, stopped, err, reply), b)
  <1>1. IsSeq(f.engines) /\ IsSeq(U(w).nodes)
    BY WorldFactsR DEF FinishOK
  <1>2. CASE f.k = "prepare"
    BY <1>2, AbandonClaimsR, AbandonR, PrepareClaimedR DEF ClaimsEnd, Ended
  <1>3. CASE f.k = "abandon"
    BY <1>3, AbandonEndR DEF ClaimsEnd
  <1>4. CASE f.k = "commit"
    BY <1>1, <1>4, GrowOnR, SettleR DEF ClaimsEnd
  <1>5. CASE f.k = "rollback"
    <2> DEFINE w1 == GrowOn(w, f.growHosts, U(w).nodes)
               w2 == ReleaseHeldSanitizers(w1)
    <2>1. WorldR(w1, b) /\ w1.d = w.d
      BY <1>1, GrowOnR
    <2>1a. /\ WorldR(w2, b) /\ w2.d.active = w1.d.active /\ w2.d.cont = w1.d.cont
           /\ \A g \in UFields \ {"sanHeld"} : U(w2)[g] = U(w1)[g]
      BY <2>1, ReleaseHeldSanitizersR
    <2>1b. /\ U(w2).phase = U(w).phase /\ U(w2).form = U(w).form /\ U(w2).program = U(w).program
           /\ U(w2).targets = U(w).targets /\ U(w2).texited = U(w).texited
           /\ U(w2).trelaunchDue = U(w).trelaunchDue /\ U(w2).tstaying = U(w).tstaying
           /\ U(w2).back = U(w).back
      BY <2>1, <2>1a DEF U, UFields
    <2>2. WorldR(Enter(w2, "rolled_back"), b)
      \* An update going back never commits (`PhaseOK`).
      <3>0. U(w).phase # "committed"
        BY <1>5 DEF WorldR, RollD, PhaseOK, U
      <3>1. /\ ~Preparing(w2.d) /\ ~GenOn(w2.d) /\ Leaving(U(w2)) \subseteq U(w2).texited /\ U(w2).trelaunchDue = {}
            /\ U(w2).tstaying \subseteq b.u.tstaying \cup U(w2).texited
            /\ U(w2).phase # "committed"
        BY <1>5, <2>1, <2>1a, <2>1b, <3>0 DEF U, EpochOn, GenOn, GenForm, Preparing, TL
      <3> QED
        BY <2>1a, <3>1, EnterR
    <2> QED
      BY <1>5, <2>2, SettleR DEF ClaimsEnd
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF FinishKinds

LEMMA BeginClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase # "trial", NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped,
         f.k = "rollback" => /\ EpochOn(w.d) /\ stopped = Leaving(U(w)) /\ Unproven(U(w), stopped) = {}
                            /\ ~Preparing(w.d) /\ U(w).trelaunchDue = {} /\ U(w).back /\ U(w).tdraining
                            /\ (U(w).tstaying # {} => DOMAIN steps # {}),
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(BeginClaims(w, steps, f, stopped), b)
  \* Every target proven ended is one in `texited`: no target is launched where a serving engine
  \* is (`ProvenTargets`).
  <1>1. f.k = "rollback" => Leaving(U(w)) \subseteq U(w).texited
    BY ProvenTargets DEF WorldR, EpochOn, U
  <1>2. Ticket(w) # 0
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, Ticket, U
  \* The claims begin from the world that holds the storage of the engines not proven ended, which
  \* keeps the update, the continuation, the ticket and whether an update is active.
  <1>h. \A pairs, epochs : /\ WorldR(Hold(w, pairs, epochs), b) /\ U(Hold(w, pairs, epochs)) = U(w)
                           /\ Hold(w, pairs, epochs).d.active = w.d.active
                           /\ Hold(w, pairs, epochs).d.cont = w.d.cont
                           /\ Ticket(Hold(w, pairs, epochs)) = Ticket(w)
    BY HoldR
  \* Steps go out as claims of the steps as they are kept, on the same hosts: a rollback that
  \* keeps a target has a claim in flight.
  <1>3. \A x : WorldR(x, b) /\ U(x) = U(w) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont
                /\ Ticket(x) = Ticket(w) =>
                   \A k, s : DOMAIN k = DOMAIN steps =>
                             WorldR(ClaimAsk(SetCont(x, ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})), s), b)
    <2> SUFFICES ASSUME NEW x, WorldR(x, b), U(x) = U(w), x.d.active = w.d.active, x.d.cont = w.d.cont,
                        Ticket(x) = Ticket(w), NEW k, NEW s, DOMAIN k = DOMAIN steps
                 PROVE  WorldR(ClaimAsk(SetCont(x, ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})), s), b)
      OBVIOUS
    <2> DEFINE c == ClaimsCont(k, 1, FALSE, f, Ticket(x), stopped, {})
    <2>1. /\ ContOK(c) /\ c.k = "claims" /\ c.finish = f /\ c.ticket = Ticket(x) /\ c.stopped = stopped
          /\ c.awaiting = {} /\ c.steps = k
      BY ClaimsContOK DEF ClaimsCont, NoCont
    <2>2. EpochOn(x.d) = EpochOn(w.d) /\ x.d.active
      BY DEF EpochOn, U
    <2>3. WorldR(SetCont(x, c), b)
      <3> HIDE DEF c
      <3> QED
        BY <1>1, <1>2, <2>1, <2>2, SetContR
    <2> HIDE DEF c
    <2> QED
      BY <2>3, ClaimAskR DEF c
  \* No step: the claims end at once, and a rollback then keeps no target.
  <1>4. \A x : WorldR(x, b) /\ U(x) = U(w) /\ x.d.active = w.d.active /\ x.d.cont = w.d.cont =>
                (DOMAIN steps = {} => WorldR(ClaimsEnd(x, f, stopped, FALSE, FALSE), b))
    <2> SUFFICES ASSUME NEW x, WorldR(x, b), U(x) = U(w), x.d.active = w.d.active, x.d.cont = w.d.cont,
                        DOMAIN steps = {}
                 PROVE  WorldR(ClaimsEnd(x, f, stopped, FALSE, FALSE), b)
      OBVIOUS
    <2>1. f.k = "rollback" => U(w).tstaying = {}
      OBVIOUS
    <2>2. EpochOn(x.d) = EpochOn(w.d) /\ Preparing(x.d) = Preparing(w.d) /\ x.d.active
      BY DEF EpochOn, Preparing, U
    <2> QED
      BY <1>1, <2>1, <2>2, ClaimsEndR
  <1> QED
    BY <1>h, <1>3, <1>4, IsSeqEmpty DEF BeginClaims, BeginWith

LEMMA StartClaimsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase # "trial", NEW steps, NEW f, FinishOK(f), f.k \in FinishKinds, NEW stopped,
         f.k = "rollback" => EpochOn(w.d) /\ stopped = Leaving(U(w)) /\ ~Preparing(w.d) /\ U(w).trelaunchDue = {}
                            /\ U(w).back /\ U(w).tdraining /\ (U(w).tstaying # {} => DOMAIN steps # {}),
         f.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(StartClaims(w, steps, f, stopped), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>1. WorldR(BeginWith(w, steps, f, stopped, ClaimsEnd), b) \/ Unproven(U(w), stopped) # {}
    BY BeginClaimsR DEF BeginClaims
  \* With engines still awaited the claims wait for them, every one of them awaited.
  <1> DEFINE c == ClaimsCont(steps, 1, FALSE, f, 0, stopped, Unproven(U(w), stopped))
  <1>2. /\ ContOK(c) /\ c.k = "claims" /\ c.finish = f /\ c.ticket = 0 /\ c.stopped = stopped
        /\ c.awaiting = Unproven(U(w), stopped) /\ c.steps = steps
    BY ClaimsContOK DEF ClaimsCont, NoCont
  <1>3. WorldR(SetCont(w, c), b)
    <2> HIDE DEF c
    <2> QED
      BY <1>2, SetContR
  <1> HIDE DEF c
  <1> QED
    BY <1>0, <1>1, <1>3 DEF StartClaims, StartWith, c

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
               /\ EpochOn(w.d) /\ c.stopped = Leaving(U(w)) /\ Unproven(U(w), c.stopped) \subseteq c.awaiting
               /\ U(w).trelaunchDue = {} /\ U(w).back /\ U(w).tdraining
          /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
      BY <1>b DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, Preparing, U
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
            /\ SetCont(w1, NoCont).d.active = w.d.active /\ SetCont(w1, NoCont).d.cont = NoCont
        BY <1>0, SetContR, ContKinds, NoContOK
      <3>2. c.finish.k = "rollback" => Unproven(U(w), c.stopped) = {}
        BY <2>2
      <3>3. ~Preparing(SetCont(w1, NoCont).d)
        BY <3>1, ContKinds DEF Preparing
      \* Claims go with an active update (`BaseOK`) not on trial (`PhaseOK`).
      <3>4. w.d.active /\ U(w).phase # "trial"
        BY <1>b DEF WorldR, RollD, BaseOK, PhaseOK, U
      \* A rollback's claims that keep a target have a step (`StayOK`), so they do not end as
      \* they begin: their first claim goes out.
      <3>5. c.finish.k = "rollback" => (U(w).tstaying # {} => DOMAIN c.steps # {})
        BY <1>b DEF WorldR, RollD, StayOK, U
      <3> QED
        BY <2>1, <2>3, <3>1, <3>2, <3>3, <3>4, <3>5, BeginClaimsR DEF EpochOn, U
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
        /\ U(SetU(w1, "acked", u.acked \cup {i})).nodes = u.nodes
        /\ U(SetU(w1, "acked", u.acked \cup {i})).phase = u.phase
        /\ U(SetU(w1, "acked", u.acked \cup {i})).back = u.back
        /\ U(SetU(w1, "acked", u.acked \cup {i})).form = u.form
        /\ U(SetU(w1, "acked", u.acked \cup {i})).program = u.program
    BY <1>1, <1>2, SetUAckedR
  <1> HIDE DEF w1
  <1> QED
    BY <1>3 DEF PreviousServes, w1

LEMMA PromotePreviousR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i
  PROVE  WorldR(PromotePrevious(w, i), b)
  BY PromoteCmdR DEF PromotePrevious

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
    BY DEF WorldR, RollRel, RelOK, LastEnd, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
  \* A preparation's continuation is over: the switch enters from no copy, spawn or claim.
  <1>1a. ~Preparing(w.d)
    BY DEF Preparing
  <1>1. /\ WorldR(w0, b) /\ w0.d.active /\ U(w0).nodes = U(w).nodes /\ U(w0).phase = "switching" /\ ~U(w0).back
        /\ U(w0).form = U(w).form /\ U(w0).targets = U(w).targets
    BY <1>0, <1>1a, EnterR
  <1>2. WorldR(w1, b) /\ w1.d.active /\ U(w1).nodes = U(w).nodes /\ U(w1).phase = "switching" /\ ~U(w1).back
        /\ U(w1).form = U(w).form /\ U(w1).targets = U(w).targets
    <2>1. "switchBegan" \in UFields \ (SeqUFields \cup TrackedU) /\ "switchBegan" \in UFields
      BY DEF UFields, SeqUFields, TrackedU
    <2>2. \A g \in UFields \ {"switchBegan"} : U(w1)[g] = U(w0)[g]
      BY <1>1, <2>1, SetUShapeR
    <2>3. {"phase", "back", "form", "nodes", "targets"} \subseteq UFields \ {"switchBegan"}
      BY DEF UFields
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, SetUR
  <1>3. U(w).form = "generation" => \A i \in 1..Len(U(w).nodes) : U(w).nodes[i].launch \in NL(b.u)
    <2> SUFFICES ASSUME U(w).form = "generation" PROVE \A i \in 1..Len(U(w).nodes) : U(w).nodes[i].launch \in NL(b.u)
      OBVIOUS
    <2>1. b.u.form = "generation" /\ DOMAIN U(w).nodes = DOMAIN b.u.nodes
          /\ \A i \in DOMAIN b.u.nodes : U(w).nodes[i].launch = b.u.nodes[i].launch
      BY <1>0 DEF WorldR, RollRel, RelOK, LastEnd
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
  \* An update on trial goes forward (`PhaseOK`).
  <1>0. ~u.back
    BY DEF WorldR, RollD, PhaseOK, U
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
    <2>1a. ~Preparing(w0.d)
      BY <2>1 DEF Preparing
    <2>2. WorldR(w1, b) /\ w1.d.active /\ U(w1).phase = "committed"
      BY <1>0, <2>1, <2>1a, EnterR
    <2>3. Decided(w1.d)
      BY <2>2 DEF Decided, U
    <2>4. WorldR(Settle(CommitEach(w1, u.nodes)), b)
      <3> HIDE DEF w0, w1
      <3> QED
        BY <1>1, <2>2, <2>3, CommitEachR, SettleR
    <2> QED
      BY <2>4
  <1> DEFINE retired == {e \in PreviousEpochs(u) : BystandersOf(u, e) = << >>}
             ws == SetRec(w, u.te, "status", "serving")
             w0 == OnRecords(ws, Sorted(retired \ {u.te}), "released")
             w1 == Enter(w0, "committed")
             w2 == StopAll(PublishHosts(w1, hosts, u.te), u.nodes)
             f == [NoFinish EXCEPT !.k = "commit", !.growHosts = NodeHosts(u.nodes), !.engines = u.targets]
  <1>5. WorldR(w2, b) /\ w2.d.active /\ U(w2).phase = "committed"
    <2>0a. IsFiniteSet(retired \ {u.te})
      BY <1>1, PreviousEpochsFinite, FS_Subset
    <2>0b. IsSeq(Sorted(retired \ {u.te}))
      BY <2>0a, SortedSeq
    <2>1a. WorldR(ws, b) /\ U(ws) = u /\ ws.d.active /\ ws.d.cont = w.d.cont
      BY SetRecR
    <2>1. WorldR(w0, b) /\ U(w0) = u /\ w0.d.active /\ w0.d.cont = w.d.cont
      BY <2>0b, <2>1a, OnRecordsR
    <2>1b. ~Preparing(w0.d)
      BY <2>1 DEF Preparing
    <2>2. WorldR(w1, b) /\ w1.d.active /\ U(w1).phase = "committed"
      BY <1>0, <2>1, <2>1b, EnterR
    <2> QED
      BY <1>1, <1>2, <2>2, PublishHostsR, StopAllR
  <1>6. FinishOK(f) /\ f.k = "commit"
    BY <1>1, NoFinishOK DEF FinishOK, FFields, NoFinish
  <1>7. \A steps, stopped : WorldR(StartClaims(w2, steps, f, stopped), b)
    BY <1>5, <1>6, StartClaimsR DEF FinishKinds
  <1> HIDE DEF w2, f
  <1> QED
    BY <1>4, <1>7 DEF Committed, w2, f, w1, w0, ws, retired, hosts, u

LEMMA DrainNodesR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(DrainNodes(w), b) /\ DrainNodes(w).d = w.d
  <1> DEFINE Op(x, i) == IF i \in U(x).drained THEN x
                         ELSE DrainCmd(x, U(x).nodes[i], U(x).nodes[i].epoch,
                                       DrainsAcross(U(x), U(x).nodes[i]), ~U(x).recompute)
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
  <1> DEFINE Op(x, j) == IF j \in U(x).tleft \/ U(x).targets[j].launch \in U(x).tstaying THEN x
                         ELSE DrainCmd(x, U(x).targets[j], U(x).te,
                                       GrowsAcross(U(x), U(x).targets[j]), ~U(x).recompute /\ ~U(x).untrusted)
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

LEMMA ProgressTrialR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "trial", w.d.cont.k = "none"
  PROVE  WorldR(ProgressTrial(w), b)
  <1> DEFINE u == U(w)
             w1 == IF ~u.draining /\ ~Part(u) THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
             u1 == U(w1)
             drained == u1.draining /\ u1.drained = DOMAIN u1.nodes
             w2 == SetU(w1, "commitAsked", FALSE)
  <1>a. {"draining", "commitAsked"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. WorldR(w1, b) /\ w1.d.active /\ w1.d.cont.k = "none" /\ u1.phase = "trial"
        /\ u1.trelaunchDue = u.trelaunchDue
    <2>1. /\ WorldR(SetU(w, "draining", TRUE), b) /\ SetU(w, "draining", TRUE).d.active
          /\ SetU(w, "draining", TRUE).d.cont = w.d.cont /\ U(SetU(w, "draining", TRUE)).phase = u.phase
          /\ U(SetU(w, "draining", TRUE)).trelaunchDue = u.trelaunchDue
      BY <1>a, SetUR
    <2>2. /\ WorldR(DrainNodes(SetU(w, "draining", TRUE)), b)
          /\ DrainNodes(SetU(w, "draining", TRUE)).d = SetU(w, "draining", TRUE).d
          /\ U(DrainNodes(SetU(w, "draining", TRUE))) = U(SetU(w, "draining", TRUE))
      BY <2>1, DrainNodesR, USameD
    <2> QED
      BY <2>1, <2>2
  <1>2. WorldR(w2, b) /\ w2.d.active /\ w2.d.cont.k = "none" /\ U(w2).phase = "trial"
        /\ U(w2).trelaunchDue = u1.trelaunchDue
    BY <1>a, <1>1, SetUR
  <1>3. u1.trelaunchDue = {} => WorldR(Committed(w2), b)
    BY <1>2, CommittedR
  <1> HIDE DEF w1, u1, drained, w2
  <1> QED
    BY <1>1, <1>3 DEF ProgressTrial, w1, u1, drained, w2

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
    BY <1>a, SetUR
  <1>3. WorldR(w2, b) /\ w2.d = w1.d /\ U(w2) = U(w1)
    BY <1>2, RouteR, USameD
  <1>4. WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
    BY <1>a, <1>2, <1>3, SetUR
  <1>5. WorldR(SetU(w, "commitAsked", TRUE), b) /\ SetU(w, "commitAsked", TRUE).d.active
        /\ SetU(w, "commitAsked", TRUE).d.cont.k = "none" /\ U(SetU(w, "commitAsked", TRUE)).phase = "trial"
    BY <1>a, SetUR
  <1>6. WorldR(ProgressTrial(w3), b) /\ WorldR(ProgressTrial(SetU(w, "commitAsked", TRUE)), b)
    BY <1>4, <1>5, ProgressTrialR
  <1> HIDE DEF w1, w2, w3
  <1> QED
    BY <1>0, <1>1, <1>6 DEF CommitTrial, w1, w2, w3

LEMMA ProgressRollbackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "switching", U(w).back
  PROVE  WorldR(ProgressRollback(w), b)
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE u == U(w)
  \* A preparation's continuation goes only with a preparing or abandoned update.
  <1>1. ~Preparing(w.d)
    BY DEF WorldR, RollD, PhaseOK, Preparing, U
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
      BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
    <2>2. WorldR(w0, b) /\ U(w0) = u /\ w0.d.active = w.d.active /\ w0.d.cont = w.d.cont /\ w0.out = w.out
      BY <1>2, OnRecordsR
    <2>3. ~EpochOn(w0.d) /\ (GenOn(w0.d) <=> GenOn(w.d))
      BY <2>2 DEF EpochOn, GenOn, GenForm, U
    <2>3a. U(w0).trelaunchDue = {} /\ ~Preparing(w0.d)
      BY <1>1, <2>2, DueEmptyR DEF Preparing, U
    <2>4. WorldR(Enter(w0, "rolled_back"), b)
      BY <1>1, <2>1, <2>2, <2>3, <2>3a, EnterR
    <2> HIDE DEF w0
    <2> QED
      BY <2>4, SettleR DEF w0
  \* An epoch update: its targets drain, but those that keep serving a replica; once each target
  \* left or serves on, the ones that left are stopped and the claims start.
  <1>4. u.form = "epoch" => WorldR(ProgressRollback(w), b)
    <2> SUFFICES ASSUME u.form = "epoch", u.acked = DOMAIN u.nodes
                 PROVE  WorldR(ProgressRollback(w), b)
      BY <1>0 DEF ProgressRollback
    <2> DEFINE w1 == IF ~u.tdraining THEN DrainTargets(SetU(w, "tdraining", TRUE)) ELSE w
    <2>0. "retire" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>1. /\ WorldR(w1, b) /\ U(w1).targets = u.targets /\ w1.d.active /\ U(w1).form = "epoch"
          /\ w1.d.cont = w.d.cont /\ U(w1).back /\ U(w1).trelaunchDue = u.trelaunchDue /\ U(w1).phase = "switching"
          /\ U(w1).tdraining /\ U(w1).tstaying = u.tstaying /\ U(w1).texited = u.texited
      <3>1. /\ WorldR(SetU(w, "tdraining", TRUE), b) /\ U(SetU(w, "tdraining", TRUE)).tdraining
            /\ SetU(w, "tdraining", TRUE).d.active /\ SetU(w, "tdraining", TRUE).d.cont = w.d.cont
            /\ \A g \in UFields \ {"tdraining"} : U(SetU(w, "tdraining", TRUE))[g] = u[g]
        BY SetUTdrainingR
      <3>2. {"targets", "form", "back", "trelaunchDue", "phase", "tstaying", "texited"} \subseteq UFields \ {"tdraining"}
        BY DEF UFields
      <3>3. /\ WorldR(DrainTargets(SetU(w, "tdraining", TRUE)), b)
            /\ DrainTargets(SetU(w, "tdraining", TRUE)).d = SetU(w, "tdraining", TRUE).d
            /\ U(DrainTargets(SetU(w, "tdraining", TRUE))) = U(SetU(w, "tdraining", TRUE))
        BY <3>1, DrainTargetsR, USameD
      \* A rollback's targets drained before (`tdraining`) stay so.
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> DEFINE leaving == Filter(u.targets, LAMBDA t : t.launch \notin u.tstaying)
               staying == Filter(u.targets, LAMBDA t : t.launch \in u.tstaying)
               toStop == Filter(leaving, LAMBDA t : t.launch \notin u.texited)
               retire == IF u.tstaying = {} THEN U(w1).retire \cup {u.te} ELSE U(w1).retire
               w2 == StopAll(SetU(w1, "retire", {}), toStop)
               kept == IF u.tstaying = {} THEN << >>
                       ELSE ClaimSteps(Sorted(Hosts(u)), u.te, staying, {}, leaving, Cardinality(PreviousEpochs(u)))
               steps == RetireSteps(w2, retire) \o kept
               f == [NoFinish EXCEPT !.k = "rollback", !.growHosts = NodeHosts(leaving)]
               stopped == {u.targets[j].launch : j \in DOMAIN u.targets} \ u.tstaying
    <2>2a. IsSeq(leaving)
      <3> HIDE DEF u
      <3> QED
        BY ONLY <1>2, FilterSeq, IsaM("blast")
    <2>2b. IsSeq(toStop)
      <3> HIDE DEF leaving, u
      <3> QED
        BY ONLY <2>2a, FilterSeq, IsaM("blast")
    <2>2. /\ WorldR(w2, b) /\ U(w2).targets = u.targets /\ w2.d.active /\ U(w2).form = "epoch"
          /\ w2.d.cont = w.d.cont /\ U(w2).back /\ U(w2).trelaunchDue = u.trelaunchDue /\ U(w2).phase = "switching"
          /\ U(w2).tdraining /\ U(w2).tstaying = u.tstaying /\ U(w2).texited = u.texited
      <3>1. /\ WorldR(SetU(w1, "retire", {}), b) /\ SetU(w1, "retire", {}).d.active = w1.d.active
            /\ SetU(w1, "retire", {}).d.cont = w1.d.cont
            /\ \A g \in UFields \ {"retire"} : U(SetU(w1, "retire", {}))[g] = U(w1)[g]
        BY <2>0, <2>1, SetUR
      <3>2. {"targets", "form", "back", "trelaunchDue", "phase", "tdraining", "tstaying", "texited"}
              \subseteq UFields \ {"retire"}
        BY DEF UFields
      <3> HIDE DEF w1
      <3> QED
        BY <2>1, <2>2b, <3>1, <3>2, StopAllR
    <2>3. FinishOK(f) /\ f.k = "rollback"
      BY NoFinishOK DEF FinishOK, FFields, NoFinish
    \* The claims with a target serving on keep its scopes on every host of the update, of which
    \* there is one at least (`StayOK`: an update that keeps a target has targets), so they have
    \* a step.
    <2>4. U(w2).tstaying # {} => DOMAIN steps # {}
      <3> SUFFICES ASSUME u.tstaying # {} PROVE DOMAIN steps # {}
        BY <2>2
      <3> DEFINE hs == Sorted(Hosts(u))
      <3>1. DOMAIN u.targets # {} /\ IsSeq(u.nodes)
        BY WorldFactsR DEF WorldR, RollD, StayOK, U
      <3>2. IsFiniteSet(Hosts(u)) /\ Hosts(u) # {}
        BY <1>2, <3>1, HostsFinite DEF Hosts, NodeHosts
      <3>3. IsSeq(hs) /\ Len(hs) \in Nat \ {0}
        BY <3>2, SortedNonEmpty
      <3>4. kept = ClaimSteps(hs, u.te, staying, {}, leaving, Cardinality(PreviousEpochs(u)))
        OBVIOUS
      <3>5. IsSeq(kept) /\ Len(kept) = Len(hs)
        <4>1. ClaimSteps(hs, u.te, staying, {}, leaving, Cardinality(PreviousEpochs(u)))
                = [j \in 1..Len(hs) |-> ClaimSteps(hs, u.te, staying, {}, leaving, Cardinality(PreviousEpochs(u)))[j]]
          BY DEF ClaimSteps
        <4> HIDE DEF hs, kept, staying, leaving
        <4> QED
          BY <3>3, <3>4, <4>1, IsSeqFn
      <3>6. IsSeq(RetireSteps(w2, retire))
        BY <2>2, RetireStepsSeqR
      <3>7. IsSeq(steps) /\ Len(steps) = Len(RetireSteps(w2, retire)) + Len(kept)
        <4> HIDE DEF kept, w2, retire
        <4> QED
          BY <3>5, <3>6, IsSeqConcat
      <3> HIDE DEF steps, kept, w2, retire, hs
      <3> QED
        BY <3>3, <3>5, <3>6, <3>7, IsSeqLen
    <2>5. TargetsGone(U(w1)) = DOMAIN u.targets /\ U(w1).trelaunchDue = {} => WorldR(StartClaims(w2, steps, f, stopped), b)
      <3> SUFFICES ASSUME TargetsGone(U(w1)) = DOMAIN u.targets, U(w1).trelaunchDue = {}
                   PROVE  WorldR(StartClaims(w2, steps, f, stopped), b)
        OBVIOUS
      <3>1. /\ EpochOn(w2.d) /\ stopped = Leaving(U(w2)) /\ ~Preparing(w2.d) /\ U(w2).trelaunchDue = {}
            /\ U(w2).back /\ U(w2).tdraining /\ U(w2).phase # "trial"
        BY <1>1, <2>1, <2>2 DEF EpochOn, TL, U, Preparing
      <3> HIDE DEF w1, w2, f, steps, stopped
      <3> QED
        BY <2>2, <2>3, <2>4, <3>1, StartClaimsR DEF FinishKinds
    \* Targets that neither left nor serve on, or one being started again: the rollback waits.
    <2>6. ~(TargetsGone(U(w1)) = DOMAIN u.targets /\ U(w1).trelaunchDue = {}) => WorldR(w1, b)
      BY <2>1
    <2> HIDE DEF w1, w2, f, steps, stopped, leaving, staying, toStop, retire, kept
    <2> QED
      BY <1>0, <2>5, <2>6 DEF ProgressRollback, w1, w2, f, steps, stopped, leaving, staying, toStop, retire, kept
  <1> QED
    BY <1>0, <1>3, <1>4 DEF ProgressRollback

(* `RollBack`: the failed engine is safe when it counts.                    *)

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
  <1>5. TrackedU \cup {"nodes", "targets"} \subseteq UFields \ {"program"}
    BY DEF UFields, TrackedU
  <1> QED
    BY <1>4, <1>5, SetUProgramR DEF MarkSwapped

LEMMA StartProgramR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(StartProgram(w), b)
  <1> DEFINE c == ProgramsCont(<< Pending(Ticket(w), 1, FALSE, 0) >>)
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. ContOK(c) /\ c.k = "programs"
    <2>1. \A x : ContOK(ProgramsCont(<< x >>))
      BY ProgramsContOK, IsSeqOne
    <2> QED
      BY <2>1, ContKinds
  <1>2. WorldR(SetCont(w, c), b)
    <2> HIDE DEF c
    <2> QED
      BY <1>0, <1>1, SetContR
  <1> HIDE DEF c
  <1> QED
    BY <1>2, ProgramAskR DEF StartProgram, c

LEMMA SwitchProgramRecordsR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  /\ WorldR(SwitchProgramRecords(w), b) /\ SwitchProgramRecords(w).d.active = w.d.active
         /\ SwitchProgramRecords(w).d.cont = w.d.cont
         /\ U(SwitchProgramRecords(w)).program.on = U(w).program.on
         /\ \A f \in TrackedU \cup {"nodes", "targets"} : U(SwitchProgramRecords(w))[f] = U(w)[f]
  <1> DEFINE w1 == OnRecords(w, PreviousRecords(w), "switched")
  <1>1. WorldR(w1, b) /\ U(w1) = U(w) /\ w1.d.active = w.d.active /\ w1.d.cont = w.d.cont
    BY PreviousRecordsSeqR, OnRecordsR
  <1>0. /\ "switchBegan" \in UFields \ (SeqUFields \cup TrackedU)
        /\ TrackedU \cup {"nodes", "targets"} \subseteq UFields \ {"switchBegan", "program"}
    BY DEF UFields, SeqUFields, TrackedU
  <1>2. WorldR(SetU(w1, "switchBegan", TRUE), b) /\ U(SetU(w1, "switchBegan", TRUE)).program = U(w).program
        /\ SetU(w1, "switchBegan", TRUE).d.active = w.d.active /\ SetU(w1, "switchBegan", TRUE).d.cont = w.d.cont
        /\ \A g \in UFields \ {"switchBegan"} : U(SetU(w1, "switchBegan", TRUE))[g] = U(w)[g]
    BY <1>0, <1>1, SetUR
  <1>3. ProgramOK([U(w1).program EXCEPT !.switched = TRUE]) /\ [U(w1).program EXCEPT !.switched = TRUE].on = U(w).program.on
    BY <1>1, WorldFactsR DEF ProgramOK, PFields
  <1> HIDE DEF w1
  <1> QED
    BY <1>0, <1>1, <1>2, <1>3, SetUProgramR DEF SwitchProgramRecords, w1

LEMMA CommitProgramR ==
  ASSUME NEW b, NEW w, WorldR(w, b), ~Preparing(w.d), U(w).phase # "trial", U(w).program.on,
         w.d.cont.k # "restarts", ~U(w).back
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
  \* A program update is of the generation form: no target is started again.
  <1>4. U(w).trelaunchDue = {}
    <2>1. U(w).form = "generation"
      BY DEF WorldR, RollD, PhaseOK, U
    <2> QED
      BY <2>1, DueEmptyR
  <1>5. ~Preparing(Fold(U(w1).program.standbys, w1, Op).d)
    BY <1>3 DEF FoldP, Preparing
  <1>6. WorldR(Enter(Fold(U(w1).program.standbys, w1, Op), "committed"), b)
    <2> HIDE DEF Op, w1
    <2>1. WorldR(Fold(U(w1).program.standbys, w1, Op), b)
          /\ U(Fold(U(w1).program.standbys, w1, Op)) = U(w)
          /\ Fold(U(w1).program.standbys, w1, Op).d.cont = w.d.cont
      BY <1>3 DEF FoldP
    <2> QED
      BY <1>4, <1>5, <2>1, EnterR
  <1> HIDE DEF w1, FoldP
  <1> QED
    BY <1>6, SettleR DEF CommitProgram, w1

(* A program update rolls back from switching back.                         *)

LEMMA ProgramRolledBackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), ~Preparing(w.d), U(w).program.on, U(w).phase = "switching"
  PROVE  WorldR(ProgramRolledBack(w), b)
  <1> DEFINE w1 == IF U(w).program.switched THEN OnRecords(w, PreviousRecords(w), "rolled_back") ELSE w
  <1>1. WorldR(w1, b) /\ U(w1) = U(w) /\ w1.d.cont = w.d.cont /\ w1.d.active = w.d.active
    BY PreviousRecordsSeqR, OnRecordsR
  \* A program update is of the generation form: no target is started again.
  <1>2. U(w).form = "generation" /\ U(w).trelaunchDue = {}
    <2>1. U(w).form = "generation"
      BY DEF WorldR, RollD, PhaseOK, U
    <2> QED
      BY <2>1, DueEmptyR
  <1>3. ~GenOn(w1.d)
    BY <1>1 DEF GenOn, GenForm, U
  <1>4. ~EpochOn(w1.d) /\ U(w1).phase = "switching"
    BY <1>1, <1>2 DEF EpochOn, U
  <1>5. ~Preparing(w1.d)
    BY <1>1 DEF Preparing
  <1> HIDE DEF w1
  <1>6. WorldR(Enter(w1, "rolled_back"), b)
    BY <1>1, <1>2, <1>3, <1>4, <1>5, EnterR
  <1> QED
    BY <1>6, SettleR DEF ProgramRolledBack, w1

LEMMA ProgramRollBackR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW rest, IsSeq(rest), U(w).program.on,
         U(w).phase \notin {"preparing", "committed"}
  PROVE  WorldR(ProgramRollBack(w, rest), b)
  <1> DEFINE u == U(w)
             w1 == Enter(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "back", TRUE), "switching")
             Op(s, i) == [w |-> ProgramAsk(s.w, u.program.replicas[i].launch, FALSE, TRUE),
                          p |-> Append(s.p, Pending(Ticket(s.w), i, TRUE, 0))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.cont.k = "none" /\ U(s.w).program.on
                     /\ U(s.w).phase = "switching" /\ U(s.w).back /\ s.w.d.active
             st == Fold(u.program.swapped, [w |-> w1, p |-> rest], Op)
  \* An update neither preparing nor committed is active (`BaseOK`).
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. WorldR(w1, b) /\ w1.d.cont.k = "none" /\ U(w1).program = u.program /\ U(w1).phase = "switching" /\ U(w1).back
        /\ w1.d.active
    BY <1>0, ProgramBackEnterR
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
  <1>6a. ~Preparing(st.w.d)
    BY <1>5 DEF FoldP, Preparing
  <1>7. WorldR(ProgramRolledBack(st.w), b)
    BY <1>5, <1>6a, ProgramRolledBackR DEF FoldP
  <1> HIDE DEF st, w1, Op, FoldP
  <1> QED
    BY <1>6, <1>7 DEF ProgramRollBack, st, w1, Op

(* A program update starts preparing, active (`BaseOK`), with the first      *)
(* replica's build its continuation.                                         *)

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
                     /\ U(s.w).phase = "switching" /\ s.w.d.active /\ ~U(s.w).back
             st == Fold(others, [w |-> Enter(w1, "switching"), p |-> rest], Op)
  \* A preparing update is active (`BaseOK`).
  <1>a. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>0. WorldR(w0, b) /\ U(w0) = U(w) /\ w0.d.cont.k = "none" /\ w0.d.active
    BY <1>a, SetContR, ContKinds, NoContOK DEF SetCont
  \* A preparing update goes forward (`PhaseOK`).
  <1>b. ~U(w).back
    BY DEF WorldR, RollD, PhaseOK, U
  \* The replica marked swapped, then the records switched: neither changes a tracked field.
  <1>1a. LET y == MarkSwapped(w0, i, TRUE)
         IN /\ WorldR(y, b) /\ y.d.cont.k = "none" /\ U(y).program.on /\ U(y).phase = "preparing"
            /\ y.d.active /\ ~U(y).back
    <2>1. "phase" \in TrackedU /\ "back" \in TrackedU
      BY DEF TrackedU
    <2> QED
      BY <1>0, <1>b, <2>1, MarkSwappedR
  <1>1. WorldR(w1, b) /\ w1.d.cont.k = "none" /\ U(w1).program.on /\ U(w1).phase = "preparing" /\ w1.d.active
        /\ ~U(w1).back
    <2>1. "phase" \in TrackedU /\ "back" \in TrackedU
      BY DEF TrackedU
    <2> QED
      BY <1>1a, <2>1, SwitchProgramRecordsR
  <1>2. IsSeq(replicas)
    BY <1>1, WorldFactsR
  <1>3. IsSeq(others)
    <2>1. Len(replicas) - 1 \in Int
      BY <1>2, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>3a. ~Preparing(w1.d)
    BY <1>1 DEF Preparing
  <1>4. FoldP([w |-> Enter(w1, "switching"), p |-> rest])
    <2>1. WorldR(Enter(w1, "switching"), b) /\ Enter(w1, "switching").d.cont = w1.d.cont
          /\ U(Enter(w1, "switching")).program = U(w1).program /\ U(Enter(w1, "switching")).phase = "switching"
          /\ Enter(w1, "switching").d.active = w1.d.active /\ U(Enter(w1, "switching")).back = U(w1).back
      BY <1>1, <1>3a, EnterR
    <2> QED
      BY <1>1, <2>1 DEF FoldP
  <1>5. \A acc : \A j \in 1..Len(others) : FoldP(acc) => FoldP(Op(acc, others[j]))
    BY ProgramAskR, IsSeqAppend DEF FoldP, U
  <1>6. FoldP(st)
    <2> HIDE DEF Op, FoldP, w1, others, replicas
    <2> QED
      BY ONLY <1>3, <1>4, <1>5, FoldInv, IsaM("blast")
  <1>6a. ~Preparing(st.w.d)
    BY <1>6 DEF FoldP, Preparing
  <1>7. WorldR(CommitProgram(w1), b) /\ WorldR(CommitProgram(st.w), b)
    BY <1>1, <1>3a, <1>6, <1>6a, CommitProgramR DEF FoldP
  <1>8. st.p # << >> => WorldR(SetCont(st.w, ProgramsCont(st.p)), b)
    BY <1>6, SetContR, ContKinds, ProgramsContOK DEF FoldP
  <1> HIDE DEF st, w1, Op, others, replicas, w0
  <1> QED
    BY <1>7, <1>8 DEF ProgramBuilt, st, w1, Op, others, replicas, w0

LEMMA SourcesCopiedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(SourcesCopied(w), b)
  <1>1. IsSeq(U(w).nodes) /\ w.d.active
    BY WorldFactsR DEF WorldR, RollD, BaseOK, U
  <1> QED
    BY <1>1, StartProgramR, PrepareEachR DEF SourcesCopied

LEMMA PrepareGenerationR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(PrepareGeneration(w), b)
  \* A preparing update is active (`BaseOK`).
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>2. \A hs : WorldR(SetCont(w, [NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2, !.ticket = Ticket(w)]), b)
    <2> SUFFICES ASSUME NEW hs
                 PROVE  WorldR(SetCont(w, [NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2,
                                                   !.ticket = Ticket(w)]), b)
      OBVIOUS
    <2>1. ContOK([NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2, !.ticket = Ticket(w)])
          /\ [NoCont EXCEPT !.k = "copies", !.hosts = hs, !.next = 2, !.ticket = Ticket(w)].k = "copies"
      BY StepContOK DEF NoCont
    <2> QED
      BY <1>0, <2>1, SetContR
  <1>3. WorldR(SourcesCopied(w), b)
    BY SourcesCopiedR
  <1> QED
    BY <1>2, <1>3, AskR DEF PrepareGeneration

LEMMA ProgramDeclinedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(ProgramDeclined(w), b)
  <1> DEFINE w0 == SetCont(w, NoCont)
             w1 == SetU(w0, "program", NoProgram)
  <1>1. WorldR(w0, b) /\ U(w0) = U(w)
    BY SetContR, ContKinds, NoContOK
  <1>2a. ProgramOK(NoProgram) /\ ~NoProgram.on /\ "phase" \in UFields \ {"program"}
    BY NoProgramOK DEF NoProgram, UFields
  <1>2. WorldR(w1, b) /\ U(w1).phase = "preparing"
    BY <1>1, <1>2a, SetUProgramR
  <1>3. IsSeq(U(w1).nodes) /\ w1.d.active
    BY <1>2, WorldFactsR DEF WorldR, RollD, BaseOK, U
  <1>4. ProgramDeclined(w) = PrepareEach(w1, U(w1).nodes)
    BY DEF ProgramDeclined
  <1> HIDE DEF w0, w1
  <1> QED
    BY <1>2, <1>3, <1>4, PrepareEachR

(* A program the first replica did not build abandons the preparing update, *)
(* with the program effects still in flight its continuation.               *)

LEMMA ProgramUnbuiltR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW rest, IsSeq(rest), U(w).phase = "preparing"
  PROVE  WorldR(ProgramUnbuilt(w, rest), b)
  <1> DEFINE c == IF rest # << >> THEN ProgramsCont(rest) ELSE NoCont
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. ContOK(c) /\ c.k \in {"programs", "none"}
    BY ContKinds, NoContOK, ProgramsContOK
  <1>2. WorldR(SetCont(w, c), b) /\ U(SetCont(w, c)) = U(w)
    BY <1>0, <1>1, SetContR
  <1> HIDE DEF c
  <1> QED
    BY <1>2, AbandonR DEF ProgramUnbuilt, c

LEMMA FailsOnR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW r
  PROVE  /\ WorldR(FailsOn(w, r), b) /\ WorldR(AbandonsOn(w, r), b)
         /\ FailsOn(w, r).d.active = w.d.active /\ AbandonsOn(w, r).d.active = w.d.active
         /\ FailsOn(w, r).d.cont = w.d.cont /\ AbandonsOn(w, r).d.cont = w.d.cont
         /\ FailsOn(w, r).out = w.out /\ AbandonsOn(w, r).out = w.out
         /\ \A g \in UFields \ {"incorrect", "untrusted"} : U(FailsOn(w, r))[g] = U(w)[g]
         /\ \A g \in UFields \ {"incorrect", "untrusted"} : U(AbandonsOn(w, r))[g] = U(w)[g]
  <1>1. {"incorrect", "untrusted"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>2. /\ WorldR(SetU(w, "incorrect", r.k = "incorrect"), b)
        /\ SetU(w, "incorrect", r.k = "incorrect").d.active = w.d.active
        /\ SetU(w, "incorrect", r.k = "incorrect").d.cont = w.d.cont
        /\ SetU(w, "incorrect", r.k = "incorrect").out = w.out
        /\ \A g \in UFields \ {"incorrect"} : U(SetU(w, "incorrect", r.k = "incorrect"))[g] = U(w)[g]
    BY <1>1, SetUR
  <1> QED
    BY <1>1, <1>2, SetUR DEF FailsOn, AbandonsOn

LEMMA FailsUntrustedR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  /\ WorldR(FailsUntrusted(w), b) /\ WorldR(AbandonsUntrusted(w), b)
         /\ FailsUntrusted(w).d.active = w.d.active /\ AbandonsUntrusted(w).d.active = w.d.active
         /\ FailsUntrusted(w).d.cont = w.d.cont /\ AbandonsUntrusted(w).d.cont = w.d.cont
         /\ FailsUntrusted(w).out = w.out /\ AbandonsUntrusted(w).out = w.out
         /\ \A g \in UFields \ {"untrusted"} : U(FailsUntrusted(w))[g] = U(w)[g]
         /\ \A g \in UFields \ {"untrusted"} : U(AbandonsUntrusted(w))[g] = U(w)[g]
  <1>1. "untrusted" \in UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1> QED
    BY <1>1, SetUR DEF FailsUntrusted, AbandonsUntrusted

LEMMA ProgramInstalledR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW rest, IsSeq(rest), NEW ok, U(w).program.on,
         U(w).phase = "switching", ~U(w).back
  PROVE  WorldR(ProgramInstalled(w, i, rest, ok), b)
  \* An update switching is active (`BaseOK`).
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. WorldR(MarkSwapped(w, i, TRUE), b) /\ U(MarkSwapped(w, i, TRUE)).program.on
        /\ U(MarkSwapped(w, i, TRUE)).phase = "switching" /\ MarkSwapped(w, i, TRUE).d.active
        /\ ~U(MarkSwapped(w, i, TRUE)).back
    BY <1>0, MarkSwappedR DEF TrackedU
  <1>2. WorldR(SetCont(MarkSwapped(w, i, TRUE), NoCont), b)
        /\ SetCont(MarkSwapped(w, i, TRUE), NoCont).d.cont.k = "none"
        /\ U(SetCont(MarkSwapped(w, i, TRUE), NoCont)) = U(MarkSwapped(w, i, TRUE))
    BY <1>1, SetContR, ContKinds, NoContOK
  <1>2a. ~Preparing(SetCont(MarkSwapped(w, i, TRUE), NoCont).d)
    BY <1>2 DEF Preparing
  <1>3. WorldR(CommitProgram(SetCont(MarkSwapped(w, i, TRUE), NoCont)), b)
    BY <1>1, <1>2, <1>2a, CommitProgramR
  <1>4. rest # << >> => WorldR(SetCont(MarkSwapped(w, i, TRUE), ProgramsCont(rest)), b)
    BY <1>1, ContKinds, ProgramsContOK, SetContR
  <1>5. WorldR(ProgramRollBack(FailsUntrusted(w), rest), b) /\ WorldR(ProgramRollBack(MarkSwapped(w, i, TRUE), rest), b)
    <2>1. {"phase", "form", "program", "back"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    <2> QED
      BY <1>0, <1>1, <2>1, FailsUntrustedR, ProgramRollBackR DEF U
  <1> QED
    BY <1>3, <1>4, <1>5 DEF ProgramInstalled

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
  \* An update going back or abandoned is active (`BaseOK`).
  <1>0. u.phase \in {"switching", "abandoned"} => w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. WorldR(st.w, b) /\ IsSeq(st.p) /\ U(st.w).program.on /\ U(st.w).phase = u.phase
        /\ st.w.d.active = w.d.active
    <2>0. "phase" \in TrackedU \cup {"nodes", "targets"}
      BY DEF TrackedU
    <2>1. CASE ~restore /\ ok
      <3> DEFINE w1 == MarkSwapped(w, i, TRUE)
      <3>1. WorldR(w1, b) /\ w1.d.active = w.d.active /\ U(w1).program.on /\ U(w1).phase = u.phase
        BY <2>0, MarkSwappedR DEF U
      <3>2. WorldR(ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE), b)
            /\ U(ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE)) = U(w1)
            /\ ProgramAsk(w1, u.program.replicas[i].launch, FALSE, TRUE).d.active = w1.d.active
        BY <3>1, ProgramAskR
      <3> QED
        BY <2>1, <3>1, <3>2, IsSeqAppend DEF st
    <2>2. CASE restore
      <3>1. WorldR(MarkSwapped(w, i, FALSE), b) /\ MarkSwapped(w, i, FALSE).d.active = w.d.active
            /\ U(MarkSwapped(w, i, FALSE)).program.on /\ U(MarkSwapped(w, i, FALSE)).phase = u.phase
        BY <2>0, MarkSwappedR DEF U
      <3> QED
        BY <2>2, <3>1 DEF st
    <2>3. CASE ~(~restore /\ ok) /\ ~restore
      BY <2>3 DEF st, U
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. WorldR(SetCont(st.w, NoCont), b) /\ SetCont(st.w, NoCont).d.cont.k = "none"
        /\ U(SetCont(st.w, NoCont)).program.on /\ U(SetCont(st.w, NoCont)).phase = u.phase
    BY <1>1, SetContR, ContKinds, NoContOK DEF SetCont, U
  <1>2a. ~Preparing(SetCont(st.w, NoCont).d)
    BY <1>2 DEF Preparing
  <1> HIDE DEF st
  <1> QED
    BY <1>0, <1>1, <1>2, <1>2a, SetContR, ContKinds, ProgramsContOK, SettleR, ProgramRolledBackR
    DEF ProgramRestoreDone, st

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
  <1>3. u.program.on /\ u.phase = "switching" /\ ~u.back =>
          WorldR(ProgramInstalled(w, (c.pending[at]).index, rest, outcome.k = "done"), b)
    BY <1>1, ProgramInstalledR
  <1>4. u.program.on =>
          WorldR(ProgramRestoreDone(w, (c.pending[at]).index, (c.pending[at]).restore, rest, outcome.k = "done"), b)
    BY <1>1, ProgramRestoreDoneR
  <1>5. u.phase = "preparing" => WorldR(ProgramUnbuilt(w, rest), b)
    BY <1>1, ProgramUnbuiltR
  <1> HIDE DEF rest
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF ProgramDone, rest, U

(* A recovery settles once no start is awaited: its epoch serves, or no     *)
(* replica started and it is abandoned. It settles from preparing, active.  *)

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
    <2>0. U(w).phase \in {"switching", "trial"}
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
                            ELSE RollbackCmd(x, u.nodes[i], u.untrusted)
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
            BY <1>c, <2>1, <2>2, <4>1 DEF GP, GenOn, GenForm, U
          <5>2. /\ WorldR(SetU(acc, "acked", U(acc).acked \cup {i}), b)
                /\ SetU(acc, "acked", U(acc).acked \cup {i}).d.active = acc.d.active
                /\ SetU(acc, "acked", U(acc).acked \cup {i}).d.cont = acc.d.cont
                /\ SetU(acc, "acked", U(acc).acked \cup {i}).out = acc.out
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).acked = U(acc).acked \cup {i}
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).nodes = U(acc).nodes
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).phase = U(acc).phase
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).back = U(acc).back
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).form = U(acc).form
                /\ U(SetU(acc, "acked", U(acc).acked \cup {i})).program = U(acc).program
            BY <5>1, SetUAckedR DEF GP
          <5> QED
            BY <4>1, <5>2 DEF GP
        <4>2. CASE i # failed
          <5>1. WorldR(RollbackCmd(acc, u.nodes[i], u.untrusted), b) /\ RollbackCmd(acc, u.nodes[i], u.untrusted).d = acc.d
            BY RollbackCmdR DEF GP
          <5>2. \A l : SafeOut(l, acc.out) => SafeOut(l, RollbackCmd(acc, u.nodes[i], u.untrusted).out)
            <6>1. WorldR(acc, b)
              BY DEF GP
            <6> QED
              BY <6>1, SafeOutSend DEF RollbackCmd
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
    \* The epoch branch's worlds, named as `RollBack` names them.
    <2> DEFINE w2 == SetRec(w1, u.te, "status", "released")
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
               Keep(x) == /\ WorldR(x, b) /\ x.d.active /\ U(x).phase = "switching" /\ U(x).back
                          /\ U(x).form = "epoch"
               SP(st) == /\ DOMAIN st = {"w", "relaunch", "promote", "still"}
                         /\ Keep(st.w) /\ IsSeq(st.relaunch) /\ IsSeq(st.promote) /\ IsSeq(st.still)
               p0 == [w |-> w3, relaunch |-> << >>, promote |-> << >>, still |-> << >>]
               p == FoldRange(Len(u.nodes), p0, EOp)
               ROp(x, i) == Ask(x, [k |-> "relaunch", ticket |-> Ticket(x), launch |-> u.nodes[i].launch])
               POp(x, i) == PromotePrevious(x, i)
               SOp(x, i) == PreviousServes(x, i)
               CAsk(x, s) == ClaimAsk(x, s)
               w4 == Fold(p.relaunch, p.w, ROp)
               w5 == Fold(p.promote, w4, POp)
               w6 == Fold(p.still, w5, SOp)
               w7 == IF "RetireEarly" \in Hazards THEN Fold(RetireSteps(w6, {u.te}), w6, CAsk) ELSE w6
    <2>4. u.form = "epoch" => WorldR(ProgressRollback(w7), b)
      <3> HAVE u.form = "epoch"
      <3>0. {"tleft", "relaunchDue"} \subseteq UFields \ (SeqUFields \cup TrackedU)
        BY DEF UFields, SeqUFields, TrackedU
      <3>1. Keep(w3)
        <4>1. Keep(w2) /\ U(w2) = u
          BY <2>1, SetRecR DEF Keep
        <4>2. \A v : Keep(SetU(w2, "tleft", v))
          BY <3>0, <4>1, SetUR DEF Keep
        <4>3. \A v, l : Keep(Stop(SetU(w2, "tleft", v), l))
          BY <4>2, StopR DEF Keep
        <4> HIDE DEF w2
        <4> QED
          BY <4>1, <4>3 DEF w3
      <3>2. SP(p0)
        BY <3>1, IsSeqEmpty DEF SP
      <3>3. \A st : \A i \in 1..Len(u.nodes) : SP(st) => SP(EOp(st, i))
        <4> SUFFICES ASSUME NEW st, NEW i \in 1..Len(u.nodes), SP(st) PROVE SP(EOp(st, i))
          OBVIOUS
        <4>1. \A v : Keep(SetU(st.w, "relaunchDue", v))
          <5> SUFFICES ASSUME NEW v PROVE Keep(SetU(st.w, "relaunchDue", v))
            OBVIOUS
          <5>1. Keep(st.w)
            BY DEF SP
          <5> QED
            BY <3>0, <5>1, SetUR DEF Keep
        <4>2. IsSeq(st.relaunch) /\ IsSeq(st.promote) /\ IsSeq(st.still)
              /\ DOMAIN st = {"w", "relaunch", "promote", "still"} /\ Keep(st.w)
          BY DEF SP
        <4>3. IsSeq(Append(st.relaunch, i)) /\ IsSeq(Append(st.promote, i)) /\ IsSeq(Append(st.still, i))
          BY <4>2, IsSeqAppend
        <4> HIDE DEF Keep
        <4> QED
          BY <4>1, <4>2, <4>3 DEF SP, EOp
      <3>4. SP(p)
        <4> HIDE DEF SP, EOp, p0, w3, w2, Keep
        <4> QED
          BY ONLY <2>2, <3>2, <3>3, FoldRangeInv, IsaM("blast")
      <3>5. Keep(Fold(p.relaunch, p.w, ROp))
        <4> HIDE DEF p, SP, EOp, p0, w3, w2
        <4>1. \A acc : \A i \in 1..Len(p.relaunch) : Keep(acc) => Keep(ROp(acc, p.relaunch[i]))
          BY AskR DEF Keep
        <4>2. Keep(p.w) /\ IsSeq(p.relaunch)
          BY <3>4 DEF SP
        <4> HIDE DEF ROp, Keep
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
          BY PreviousServesR DEF Keep, GenOn, GenForm, U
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
        BY <1>0, <3>8 DEF w7, w6, w5, w4
    \* `RollBack` past its guards, with every world it names opaque.
    <2> HIDE DEF w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk, SP, Keep, GP
    <2>7. RollBack(w, failed) = IF u.form # "epoch" THEN ProgressRollback(FoldRange(Len(u.nodes), w1, GOp))
                                ELSE ProgressRollback(w7)
      <3>1. /\ ~(~w.d.active \/ (U(w).phase = "switching" /\ U(w).back))
            /\ ~(U(w).program.on /\ U(w).phase = "switching" /\ U(w).form # "epoch")
        BY <1>c
      <3> QED
        BY <3>1 DEF RollBack, w1, u, w7, w6, w5, w4, p, p0, w3, w2, GOp, EOp, ROp, POp, SOp, CAsk
    <2> HIDE DEF w1, u
    <2> QED
      BY <2>3, <2>4, <2>7
  <1> QED
    BY <1>a, <1>b, <1>c

LEMMA ProgressSwitchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, U(w).phase = "switching", ~U(w).back, w.d.cont.k = "none"
  PROVE  WorldR(ProgressSwitch(w), b)
  <1> DEFINE u == U(w)
             w1 == IF u.form = "epoch" /\ ~u.draining /\ u.tserving = DOMAIN u.targets /\ ~Part(u)
                   THEN DrainNodes(SetU(w, "draining", TRUE)) ELSE w
  <1>1. WorldR(w1, b) /\ w1.d.active /\ w1.d.cont = w.d.cont /\ U(w1).phase = "switching" /\ ~U(w1).back
        /\ U(w1).nodes = u.nodes /\ U(w1).form = u.form
    <2>0. "draining" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>1. /\ WorldR(SetU(w, "draining", TRUE), b) /\ SetU(w, "draining", TRUE).d.active
          /\ SetU(w, "draining", TRUE).d.cont = w.d.cont /\ U(SetU(w, "draining", TRUE)).phase = u.phase
          /\ U(SetU(w, "draining", TRUE)).back = u.back /\ U(SetU(w, "draining", TRUE)).nodes = u.nodes
          /\ U(SetU(w, "draining", TRUE)).form = u.form
      BY <2>0, SetUR
    <2>2. /\ WorldR(DrainNodes(SetU(w, "draining", TRUE)), b)
          /\ DrainNodes(SetU(w, "draining", TRUE)).d = SetU(w, "draining", TRUE).d
          /\ U(DrainNodes(SetU(w, "draining", TRUE))) = U(SetU(w, "draining", TRUE))
      BY <2>1, DrainNodesR, USameD
    <2> QED
      BY <2>1, <2>2
  <1>2. IsSeq(PreviousRecords(w1))
    BY <1>1, PreviousRecordsSeqR
  <1>3. \A w2 :
          WorldR(w2, b) /\ w2.d.active /\ w2.d.cont.k = "none" /\ U(w2).phase = "switching" /\ ~U(w2).back =>
            LET w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial")
            IN /\ WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
               /\ U(w3).nodes = U(w2).nodes
    <2> SUFFICES ASSUME NEW w2, WorldR(w2, b), w2.d.active, w2.d.cont.k = "none",
                        U(w2).phase = "switching", ~U(w2).back
                 PROVE  LET w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial")
                        IN /\ WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
                           /\ U(w3).nodes = U(w2).nodes
      OBVIOUS
    <2> DEFINE x == [w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE]
    \* The trial's flags, one setter at a time: none is a field the facts read.
    <2> DEFINE y1 == SetU(w2, "trialBegan", TRUE)
               y2 == SetU(y1, "commitAsked", FALSE)
    <2>0. {"trialBegan", "commitAsked"} \subseteq UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>1. x = y2
      <3>1. DOMAIN w2 = {"d", "out"} /\ DOMAIN w2.d = DFields /\ DOMAIN U(w2) = UFields
        BY WorldFactsR
      <3> QED
        BY <3>1 DEF SetU, U, DFields, UFields
    <2>2. /\ WorldR(y1, b) /\ y1.d.active /\ y1.d.cont = w2.d.cont /\ U(y1).phase = "switching" /\ ~U(y1).back
          /\ U(y1).nodes = U(w2).nodes
      BY <2>0, SetUR
    <2>3. /\ WorldR(y2, b) /\ y2.d.active /\ y2.d.cont = w2.d.cont /\ U(y2).phase = "switching" /\ ~U(y2).back
          /\ U(y2).nodes = U(w2).nodes
      <3> HIDE DEF y1
      <3> QED
        BY <2>0, <2>2, SetUR
    <2>5. ~Preparing(y2.d)
      BY <2>3 DEF Preparing
    <2> HIDE DEF y1, y2
    <2>6. /\ WorldR(Enter(y2, "trial"), b) /\ Enter(y2, "trial").d.active /\ Enter(y2, "trial").d.cont = w2.d.cont
          /\ U(Enter(y2, "trial")).phase = "trial" /\ U(Enter(y2, "trial")).nodes = U(w2).nodes
      BY <2>3, <2>5, EnterR
    <2> QED
      BY <2>1, <2>6
  <1>4. \A w3 : WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial" =>
                  WorldR(CommitTrial(w3), b)
    <2> SUFFICES ASSUME NEW w3, WorldR(w3, b), w3.d.active, w3.d.cont.k = "none", U(w3).phase = "trial"
                 PROVE  WorldR(CommitTrial(w3), b)
      OBVIOUS
    <2> QED
      BY CommitTrialR
  <1>5. WorldR(OnRecords(w1, PreviousRecords(w1), "switched"), b) /\ WorldR(SetRec(w1, u.te, "status", "trial"), b)
        /\ OnRecords(w1, PreviousRecords(w1), "switched").d.active /\ SetRec(w1, u.te, "status", "trial").d.active
        /\ OnRecords(w1, PreviousRecords(w1), "switched").d.cont.k = "none"
        /\ SetRec(w1, u.te, "status", "trial").d.cont.k = "none"
        /\ U(OnRecords(w1, PreviousRecords(w1), "switched")) = U(w1) /\ U(SetRec(w1, u.te, "status", "trial")) = U(w1)
    BY <1>1, <1>2, OnRecordsR, SetRecR
  \* The switch done: the records (or the target's record) switched, the trial entered, then a
  \* commit asked meanwhile taken, as `ProgressSwitch` states.
  <1> DEFINE u1 == U(w1)
             commit == u1.commitAsked
             w2 == IF u.form # "epoch" THEN OnRecords(w1, PreviousRecords(w1), "switched")
                   ELSE SetRec(w1, u.te, "status", "trial")
             w3 == Enter([w2 EXCEPT !.d.u.trialBegan = TRUE, !.d.u.commitAsked = FALSE], "trial")
  <1>6. WorldR(w2, b) /\ w2.d.active /\ w2.d.cont.k = "none" /\ U(w2).phase = "switching" /\ ~U(w2).back
    <2>1. CASE u.form # "epoch"
      BY <1>1, <1>5, <2>1
    <2>2. CASE u.form = "epoch"
      BY <1>1, <1>5, <2>2
    <2> QED
      BY <2>1, <2>2
  <1> HIDE DEF w1
  <1>7. WorldR(w3, b) /\ w3.d.active /\ w3.d.cont.k = "none" /\ U(w3).phase = "trial"
    <2> HIDE DEF w2
    <2> QED
      BY <1>3, <1>6
  <1>8. WorldR(IF commit THEN CommitTrial(w3) ELSE w3, b)
    <2> HIDE DEF w2, w3
    <2> QED
      BY <1>4, <1>7
  <1> HIDE DEF u1, commit, w2, w3
  <1> QED
    BY <1>1, <1>8 DEF ProgressSwitch, w1, u1, commit, w2, w3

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

(* Whether the update failed on a wrong value or untrusted failure is read  *)
(* by no group: the update fails or is abandoned with every other field     *)
(* kept.                                                                    *)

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
  \* Past that case, a report of the update's own commands names the update.
  <1>c. r.k = "rolled_back" /\ ~(r.k \in UpdateReports /\ r.n # u.n) => r.n = u.n
    BY DEF UpdateReports
  <1>1. IsSeq(u.nodes)
    BY WorldFactsR
  <1>2. u.phase = "preparing" /\ r.k = "prepared" /\ r.n = u.n =>
          WorldR(SetU(SetU(w, "nodes", v), "acked", u.acked \cup {i}), b)
    <2> SUFFICES ASSUME u.phase = "preparing", r.k = "prepared", r.n = u.n
                 PROVE  WorldR(SetU(SetU(w, "nodes", v), "acked", u.acked \cup {i}), b)
      OBVIOUS
    <2>1. /\ IsSeq(v) /\ DOMAIN v = DOMAIN u.nodes
          /\ \A k \in DOMAIN v : v[k].launch = u.nodes[k].launch /\ {"gen", "launch"} \subseteq DOMAIN v[k]
          /\ (GenForm(w.d) /\ u.phase # "committed" => \A k \in DOMAIN v : GenOK(v[k]))
      <3>1. IsSeq(v) /\ DOMAIN v = DOMAIN u.nodes /\ \A k \in DOMAIN v : v[k].launch = u.nodes[k].launch
        BY <1>1, IsSeqDomain DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
      <3>2. GenForm(w.d) /\ u.phase # "committed" => \A k \in DOMAIN u.nodes : GenOK(u.nodes[k])
        BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
      <3>3. \A k \in DOMAIN v : v[k] = IF k = i THEN [u.nodes[k] EXCEPT !.gen = r.g] ELSE u.nodes[k]
        BY <3>1
      <3>4. i \in DOMAIN u.nodes => "gen" \in DOMAIN u.nodes[i] /\ "launch" \in DOMAIN u.nodes[i]
        BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
      <3>5. i \in DOMAIN u.nodes => GenOK(v[i])
        BY <3>3, <3>4 DEF GenOK
      <3>6. \A k \in DOMAIN v : {"gen", "launch"} \subseteq DOMAIN v[k]
        BY <3>1, <3>3 DEF WorldR, RollD, KindsOK, U
      <3> QED
        BY <3>1, <3>2, <3>3, <3>5, <3>6
    \* A preparation goes on with no rollback's claims: those go with an update going back.
    <2>1a. ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback")
      BY DEF WorldR, RollD, PhaseOK, U
    <2>1b. "phase" \in UFields \ {"nodes"}
      BY DEF UFields
    <2>2. WorldR(SetU(w, "nodes", v), b) /\ U(SetU(w, "nodes", v)).phase = "preparing"
      BY <2>1, <2>1a, <2>1b, SetUNodesR
    <2> QED
      BY <2>2, SetUAckedR
  <1>3. u.phase = "switching" /\ ~u.back => WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    BY SetUAckedR
  \* An engine that reports its rollback is safe, as every one counted back before it.
  <1>4. u.phase = "switching" /\ u.back /\ r.k = "rolled_back" /\ r.n = u.n =>
          WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    <2> SUFFICES ASSUME u.phase = "switching", u.back, r.k = "rolled_back", r.n = u.n
                 PROVE  WorldR(SetU(w, "acked", u.acked \cup {i}), b)
      OBVIOUS
    <2>1. GenOn(w.d) => \A k \in u.acked : k \in DOMAIN u.nodes /\ SafeOut(u.nodes[k].launch, w.out)
      BY DEF WorldR, RollD, SafeOK, U
    <2> QED
      BY <2>1, SetUAckedR
  <1>5. u.phase \in {"switching", "trial"} /\ r.k = "rolled_back" /\ r.n = u.n => WorldR(RollBack(FailsUntrusted(w), i), b)
    <2>1. {"phase", "form", "program", "nodes", "back"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsUntrustedR, RollBackR DEF GenOn, GenForm, U
  \* A fault rolls back or abandons the update, which records whether it is a wrong value.
  <1>6. u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsOn(w, r), 0), b)
    <2>1. {"phase", "form", "program"} \subseteq UFields \ {"incorrect", "untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsOnR, RollBackR DEF U
  <1>7. u.phase = "preparing" => WorldR(Abandon(AbandonsOn(w, r)), b)
    <2>1. "phase" \in UFields \ {"incorrect", "untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsOnR, AbandonR DEF U
  \* Past that case, a report of a preparation or rollback names the update.
  <1>8. CASE ~(u.program.on \/ (r.k \in UpdateReports /\ r.n # u.n))
    <2>1. r.k \in {"prepared", "rolled_back"} => r.n = u.n
      BY <1>8 DEF UpdateReports
    <2>2. ~u.program.on
      BY <1>8
    <2> QED
      BY <1>0, <2>1, <2>2, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF GenerationReport
  <1> QED
    BY <1>a, <1>8

LEMMA TargetReportR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j, NEW r, U(w).form = "epoch"
  PROVE  WorldR(TargetReport(w, j, r), b)
  <1> DEFINE u == U(w)
             t == u.targets[j]
             v == [u.targets EXCEPT ![j].gen = r.g, ![j].shares = r.shares]
  <1>1. IsSeq(u.targets) /\ IsSeq(u.nodes)
    BY WorldFactsR
  <1>2. IsSeq(v) /\ DOMAIN v = DOMAIN u.targets /\ \A k \in DOMAIN v : v[k].launch = u.targets[k].launch
    <2>1. DOMAIN v = DOMAIN u.targets /\ v = [k \in DOMAIN u.targets |-> v[k]]
      OBVIOUS
    <2>2. IsSeq(v)
      BY <1>1, <2>1, IsSeqDomain
    \* Only target `j`'s generation and shares change.
    <2>3. \A k \in DOMAIN v : v[k] = IF k = j THEN [[u.targets[k] EXCEPT !.gen = r.g] EXCEPT !.shares = r.shares]
                                   ELSE u.targets[k]
      BY <2>1
    <2>3a. \A k \in DOMAIN u.targets : "launch" \in DOMAIN u.targets[k]
      BY DEF WorldR, RollD, KindsOK, U
    <2>4. \A k \in DOMAIN v : v[k].launch = u.targets[k].launch
      BY <2>1, <2>3, <2>3a
    <2> QED
      BY <2>1, <2>2, <2>4
  \* Changing a target's generation and shares keeps its record's fields.
  <1>2a. \A k \in DOMAIN v : "launch" \in DOMAIN v[k]
    BY <1>2 DEF WorldR, RollD, KindsOK, U
  <1>3. WorldR(SetU(SetRec(SetU(w, "targets", v), u.te, "gen", r.g), "parked", u.parked \cup {j}), b)
    <2>1. WorldR(SetU(w, "targets", v), b)
      BY <1>2, <1>2a, SetUTargetsSameR
    <2> QED
      BY <2>1, SetRecR, SetUR DEF UFields, SeqUFields, TrackedU
  \* A target's shrink is taken while the update goes back, so it is active (`BaseOK`).
  <1>5. u.phase = "switching" => WorldR(GrowOn(w, {r.host}, u.nodes), b)
    <2>1. u.phase = "switching" => w.d.active
      BY DEF WorldR, RollD, BaseOK, U
    <2> QED
      BY <1>1, <2>1, GrowOnR
  <1>6. WorldR(SetU(IF u.tserving = {} THEN Route(w, u.te, u.share) ELSE w, "tserving", u.tserving \cup {j}), b)
    BY RouteR, SetUR DEF UFields, SeqUFields, TrackedU, U
  <1>7. /\ WorldR(SetU(w, "tleft", u.tleft \cup {j}), b)
        /\ WorldR(Stop(SetU(w, "tleft", u.tleft \cup {j}), t.launch), b)
    BY SetUR, StopR DEF UFields, SeqUFields, TrackedU
  <1>8. ~GenOn(w.d) \/ u.form # "epoch"
    BY DEF GenOn, GenForm, U
  \* A serving report with another generation rolls back without setting `incorrect`.
  <1>8a. u.form = "epoch" /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(w, j), b)
    BY <1>8, RollBackR DEF U
  <1>9. u.form = "epoch" /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsOn(w, r), j), b)
    <2>1. {"phase", "form", "program"} \subseteq UFields \ {"incorrect", "untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsOnR, RollBackR DEF GenOn, GenForm, U
  <1>10. u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w)), b)
    <2>1. "phase" \in UFields \ {"untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsUntrustedR, AbandonR DEF U
  <1> HIDE DEF t, v
  <1> QED
    BY <1>3, <1>5, <1>6, <1>7, <1>8a, <1>9, <1>10, AbandonR DEF TargetReport, t, v

LEMMA PreviousReportR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW i, NEW r, U(w).form = "epoch"
  PROVE  WorldR(PreviousReport(w, i, r), b)
  <1> DEFINE u == U(w)
  <1>1. IsSeq(u.targets)
    BY WorldFactsR
  <1>3. WorldR(SetU(w, "drained", u.drained \cup {i}), b) /\ ~GenOn(SetU(w, "drained", u.drained \cup {i}).d)
    <2>1. "drained" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>2. WorldR(SetU(w, "drained", u.drained \cup {i}), b) /\ U(SetU(w, "drained", u.drained \cup {i})).form = u.form
      BY <2>1, SetUR
    <2> QED
      BY <2>2 DEF GenOn, U
  <1>4. ~GenOn(w.d)
    BY DEF GenOn, GenForm, U
  \* A previous engine's shrink is taken while the update switches or is on trial, so it is active.
  <1>5. u.phase \in {"switching", "trial"} =>
          WorldR(GrowOn(w, {r.host}, u.targets), b)
    <2>1. u.phase \in {"switching", "trial"} => w.d.active
      BY DEF WorldR, RollD, BaseOK, U
    <2> QED
      BY <1>1, <2>1, GrowOnR
  \* A fault of a previous engine whose regions a target maps ends the update as a target's does.
  <1>6a. {"phase", "form", "program"} \subseteq UFields \ {"incorrect", "untrusted"}
    BY DEF UFields
  <1>6. u.phase = "preparing" => WorldR(Abandon(AbandonsOn(w, r)), b)
    BY <1>6a, FailsOnR, AbandonR DEF U
  <1>7. u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsOn(w, r), 0), b)
    BY <1>6a, FailsOnR, RollBackR DEF U
  <1>7b. u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w), 0), b)
    BY <1>6a, FailsUntrustedR, RollBackR DEF U
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7, <1>7b, PreviousServesR DEF PreviousReport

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
    BY <1>3, <1>4, <1>5 DEF ReportArrived, at

LEMMA HelloR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW host, NEW launch, NEW build
  PROVE  WorldR(Hello(w, host, launch, build), b)
  BY SetUR, AbandonR DEF Hello, UFields, SeqUFields, TrackedU

LEMMA ProveExitR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, Dead(launch)
  PROVE  WorldR(ProveExit(w, launch), b)
  <1> DEFINE u == U(w)
             t == IF u.form = "epoch" THEN FirstIndex(u.targets, LAMBDA x : x.launch = launch) ELSE 0
             w1 == SetU(w, "texited", u.texited \cup {launch})
  <1>0. EpochOn(w.d) => \A l \in u.texited : Dead(l)
    BY DEF WorldR, RollD, DeadOK, U
  <1>1. WorldR(w1, b) /\ w1.d.active = w.d.active
    BY <1>0, SetUTexitedR
  <1>1a. u.phase = "switching" => WorldR(GrowOn(w1, {u.targets[t].host}, u.nodes), b)
    <2>1. IsSeq(u.nodes)
      BY WorldFactsR
    <2>2. u.phase = "switching" => w1.d.active
      BY <1>1 DEF WorldR, RollD, BaseOK, U
    <2> QED
      BY <1>1, <2>1, <2>2, GrowOnR
  <1>2. WorldR(SetU(w, "prevExited", u.prevExited \cup {FirstIndex(u.nodes, LAMBDA x : x.launch = launch)}), b)
    BY SetUPrevExitedR
  <1> HIDE DEF t, w1
  <1> QED
    BY <1>1, <1>1a, <1>2 DEF ProveExit, t, w1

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
    <2>2. WorldR(w0, b) /\ w0.d.active = w.d.active /\ w0.d.cont = w.d.cont
      BY SetUDueR
    <2>2a. "tlost" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>3. WorldR(w1, b)
      BY <2>2, <2>2a, SetUR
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
  <1>1. u.program.on /\ u.phase = "switching" /\ ~u.back /\ u.form # "epoch" =>
          WorldR(ProgramRollBack(FailsUntrusted(w), IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>), b)
    <2>1. {"phase", "program"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    <2>2. WorldR(FailsUntrusted(w), b) /\ U(FailsUntrusted(w)).program = u.program
          /\ U(FailsUntrusted(w)).phase = u.phase
      BY <2>1, FailsUntrustedR DEF U
    <2>3. IsSeq(IF w.d.cont.k = "programs" THEN w.d.cont.pending ELSE << >>)
      BY WorldFactsR, IsSeqEmpty
    <2> QED
      BY <2>2, <2>3, ProgramRollBackR
  \* An engine that exited is safe, so it is counted back with those counted before it.
  <1>2. i # 0 /\ ~at.target => WorldR(SetU(w, "acked", u.acked \cup {i}), b)
    <2> SUFFICES ASSUME i # 0, ~at.target PROVE WorldR(SetU(w, "acked", u.acked \cup {i}), b)
      OBVIOUS
    <2>1. GenOn(w.d) /\ u.phase = "switching" /\ u.back =>
            \A k \in u.acked : k \in DOMAIN u.nodes /\ SafeOut(u.nodes[k].launch, w.out)
      BY DEF WorldR, RollD, SafeOK, U
    <2>2. i \in DOMAIN u.nodes /\ SafeOut(u.nodes[i].launch, w.out)
      BY <1>a DEF SafeOut
    <2> QED
      BY <2>1, <2>2, SetUAckedR
  <1>3. i # 0 /\ ~at.target /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w), i), b)
    <2>1. {"phase", "nodes"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    <2>2. WorldR(FailsUntrusted(w), b) /\ FailsUntrusted(w).out = w.out
          /\ U(FailsUntrusted(w)).phase = u.phase /\ U(FailsUntrusted(w)).nodes = u.nodes
      BY <2>1, FailsUntrustedR DEF U
    <2>3. i # 0 /\ ~at.target =>
            i \in DOMAIN U(FailsUntrusted(w)).nodes /\ SafeOut(U(FailsUntrusted(w)).nodes[i].launch, FailsUntrusted(w).out)
      BY <1>a, <2>2 DEF SafeOut
    <2> QED
      BY <2>2, <2>3, RollBackR
  <1>3a. u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w)), b)
    <2>1. "phase" \in UFields \ {"untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsUntrustedR, AbandonR DEF U
  <1>4. i # 0 /\ at.target =>
          LET w1 == SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch})
          IN /\ WorldR(w1, b)
             /\ (u.phase = "switching" => WorldR(GrowOn(w1, {u.targets[i].host}, u.nodes), b))
             /\ (u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w1), i), b))
             /\ (u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w1)), b))
             /\ (u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) => WorldR(RelaunchTarget(w1, i, launch), b))
    <2> SUFFICES ASSUME i # 0, at.target
                 PROVE  LET w1 == SetU(SetU(w, "tleft", u.tleft \cup {i}), "texited", u.texited \cup {launch})
                        IN /\ WorldR(w1, b)
                           /\ (u.phase = "switching" => WorldR(GrowOn(w1, {u.targets[i].host}, u.nodes), b))
                           /\ (u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w1), i), b))
                           /\ (u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w1)), b))
                           /\ (u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) => WorldR(RelaunchTarget(w1, i, launch), b))
      OBVIOUS
    <2> DEFINE w0 == SetU(w, "tleft", u.tleft \cup {i})
               w1 == SetU(w0, "texited", u.texited \cup {launch})
    <2>0. "tleft" \in UFields \ (SeqUFields \cup TrackedU) /\ {"form", "phase", "targets"} \subseteq UFields \ {"texited"}
          /\ {"form", "phase", "program", "targets", "texited"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields, SeqUFields, TrackedU
    <2>1. WorldR(w0, b) /\ U(w0).texited = u.texited /\ w0.d.active = w.d.active /\ U(w0).phase = u.phase
          /\ U(w0).form = u.form /\ U(w0).targets = u.targets /\ w0.d.cont = w.d.cont
      BY <2>0, SetUR
    \* The target exited: it is dead, as every target counted proven ended before it.
    <2>2. /\ WorldR(w1, b) /\ w1.d.active = w.d.active /\ U(w1).phase = u.phase /\ U(w1).form = "epoch"
          /\ U(w1).targets = u.targets /\ launch \in U(w1).texited /\ w1.d.cont = w.d.cont
      <3>1. EpochOn(w.d) => \A l \in u.texited : Dead(l)
        BY DEF WorldR, RollD, DeadOK, U
      <3>2. EpochOn(w0.d) = EpochOn(w.d)
        BY <2>1 DEF EpochOn, U
      <3>3. EpochOn(w0.d) => \A l \in U(w0).texited \cup {launch} : Dead(l)
        BY <2>1, <3>1, <3>2
      <3>4. U(w0).texited \subseteq u.texited \cup {launch}
        BY <2>1
      <3>5. /\ WorldR(w1, b) /\ w1.d.active = w0.d.active /\ w1.d.cont = w0.d.cont
            /\ U(w1) = [U(w0) EXCEPT !.texited = u.texited \cup {launch}]
            /\ \A g \in UFields \ {"texited"} : U(w1)[g] = U(w0)[g]
        BY <2>1, <3>3, <3>4, SetUTexitedR
      <3>6. DOMAIN U(w0) = UFields /\ "texited" \in UFields
        BY <2>1, WorldFactsR DEF UFields
      <3>7. U(w1).texited = u.texited \cup {launch}
        BY <3>5, <3>6
      <3> QED
        BY <1>b, <2>0, <2>1, <3>5, <3>7
    <2>3. ~GenOn(FailsUntrusted(w1).d)
      BY <2>0, <2>2, FailsUntrustedR DEF GenOn, GenForm, U
    <2>4. U(w1).targets = u.targets /\ launch \in U(w1).texited
      BY <2>2
    <2>5. u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w1)), b)
      <3>1. WorldR(AbandonsUntrusted(w1), b) /\ U(AbandonsUntrusted(w1)).phase = u.phase
        BY <2>0, <2>2, FailsUntrustedR
      <3> QED
        BY <3>1, AbandonR
    \* No rollback's claims run while the update goes forward or is on trial.
    <2>6. u.phase = "trial" \/ (u.phase = "switching" /\ ~u.back) =>
            ~(w1.d.cont.k = "claims" /\ w1.d.cont.finish.k = "rollback")
      <3>1. w1.d.cont = w.d.cont
        BY DEF SetU, WorldR, WorldOK, DaemonOK, DFields
      <3> QED
        BY <3>1 DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
    <2>7. u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w1), i), b)
      BY <1>c, <2>0, <2>2, <2>3, FailsUntrustedR, RollBackR DEF U
    <2>8. u.phase = "switching" => WorldR(GrowOn(w1, {u.targets[i].host}, u.nodes), b)
      <3>1. u.phase = "switching" => w1.d.active
        BY <2>2 DEF WorldR, RollD, BaseOK, U
      <3> QED
        BY <1>0, <2>2, <3>1, GrowOnR
    <2> QED
      BY <1>c, <2>2, <2>4, <2>5, <2>6, <2>7, <2>8, RelaunchTargetR
  <1>5. LET w1 == SetU(w, "prevExited", u.prevExited \cup {i})
            w3 == SetU(w1, "drained", u.drained \ {i})
        IN /\ WorldR(w1, b) /\ WorldR(SetU(w1, "drained", u.drained \cup {i}), b) /\ WorldR(w3, b)
           /\ WorldR(Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                         [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch]), b)
           /\ \A w2 \in {w1, SetU(w1, "drained", u.drained \cup {i}), w3,
                         Ask(SetU(w3, "relaunchDue", u.relaunchDue \cup {i}),
                             [k |-> "relaunch", ticket |-> Ticket(w3), launch |-> launch])} :
                 u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w2)), b)
    <2> DEFINE y1 == SetU(w, "prevExited", u.prevExited \cup {i})
    \* The exited engine is counted proven ended (`prevExited`), then its drain and restart.
    \* Each world on the way keeps the update's phase, which `AbandonR` reads.
    <2>2. "drained" \in UFields \ (SeqUFields \cup TrackedU) /\ "relaunchDue" \in UFields \ (SeqUFields \cup TrackedU)
          /\ "phase" \in UFields \ {"prevExited"} /\ "phase" \in UFields \ {"untrusted"}
      BY DEF UFields, SeqUFields, TrackedU
    <2>1. WorldR(y1, b) /\ U(y1).phase = u.phase
      BY <2>2, SetUPrevExitedR
    <2>3. \A v : WorldR(SetU(y1, "drained", v), b) /\ U(SetU(y1, "drained", v)).phase = u.phase
      BY <2>1, <2>2, SetUR
    <2>4. \A v, v2 : WorldR(SetU(SetU(y1, "drained", v), "relaunchDue", v2), b)
                     /\ U(SetU(SetU(y1, "drained", v), "relaunchDue", v2)).phase = u.phase
      BY <2>2, <2>3, SetUR
    <2>5. \A v, v2, m : m.k = "relaunch" =>
             /\ WorldR(Ask(SetU(SetU(y1, "drained", v), "relaunchDue", v2), m), b)
             /\ U(Ask(SetU(SetU(y1, "drained", v), "relaunchDue", v2), m)).phase = u.phase
      BY <2>4, AskR DEF GenCmd
    <2>6. \A x : WorldR(x, b) /\ U(x).phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(x)), b)
      <3> SUFFICES ASSUME NEW x, WorldR(x, b), U(x).phase = "preparing"
                   PROVE  WorldR(Abandon(AbandonsUntrusted(x)), b)
        OBVIOUS
      <3>1. WorldR(AbandonsUntrusted(x), b) /\ U(AbandonsUntrusted(x)).phase = "preparing"
        BY <2>2, FailsUntrustedR
      <3> QED
        BY <3>1, AbandonR
    <2> QED
      BY <2>1, <2>3, <2>4, <2>5, <2>6
  <1> HIDE DEF at, i
  \* `Exit`'s branches one by one: no update's engine, a program update's, a generation update's,
  \* a target, a previous epoch's engine.
  <1>6. CASE i = 0
    BY <1>6 DEF Exit, at, i
  <1>7. CASE i # 0 /\ u.form # "epoch" /\ u.program.on
    BY <1>1, <1>3a, <1>7 DEF Exit, at, i
  <1>8. CASE i # 0 /\ u.form # "epoch" /\ ~u.program.on
    <2>1. ~at.target
      BY <1>b, <1>8
    <2> QED
      BY <1>2, <1>3, <1>3a, <1>8, <2>1 DEF Exit, at, i
  <1>9. CASE i # 0 /\ u.form = "epoch" /\ at.target
    BY <1>4, <1>9 DEF Exit, at, i
  <1>10. CASE i # 0 /\ u.form = "epoch" /\ ~at.target
    <2> DEFINE e1 == SetU(w, "prevExited", u.prevExited \cup {i})
               e3 == SetU(e1, "drained", u.drained \ {i})
               e2 == IF u.phase \in {"switching", "trial"} /\ ~u.back THEN SetU(e1, "drained", u.drained \cup {i})
                     ELSE IF u.phase = "switching" /\ u.back
                     THEN IF i \notin u.acked /\ i \notin u.relaunchDue
                          THEN Ask(SetU(e3, "relaunchDue", u.relaunchDue \cup {i}),
                                   [k |-> "relaunch", ticket |-> Ticket(e3), launch |-> launch])
                          ELSE e3
                     ELSE e1
    <2>1. e2 \in {e1, SetU(e1, "drained", u.drained \cup {i}), e3,
                  Ask(SetU(e3, "relaunchDue", u.relaunchDue \cup {i}),
                      [k |-> "relaunch", ticket |-> Ticket(e3), launch |-> launch])}
      OBVIOUS
    <2>2. WorldR(e2, b) /\ (u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(e2)), b))
      <3> HIDE DEF e1, e2, e3
      <3> QED
        BY <1>5, <2>1 DEF e1, e3
    <2> HIDE DEF e1, e2, e3
    <2> QED
      BY <1>10, <2>2 DEF Exit, at, i, e1, e2, e3
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10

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
  \* An update on trial goes forward (`PhaseOK`).
  <1>c. u.phase = "trial" => ~u.back
    BY DEF WorldR, RollD, PhaseOK, U
  <1>1. i # 0 /\ ~at.target /\ u.form # "epoch" /\ u.phase \in {"switching", "trial"} /\ ~(u.phase = "switching" /\ u.back)
          /\ n \in {0, u.n} => WorldR(RollBack(FailsUntrusted(w), i), b)
    <2> SUFFICES ASSUME i # 0, ~at.target, u.form # "epoch", u.phase \in {"switching", "trial"},
                        ~(u.phase = "switching" /\ u.back), n \in {0, u.n}
                 PROVE  WorldR(RollBack(FailsUntrusted(w), i), b)
      OBVIOUS
    \* The engine the command did not reach is safe when the update counts it.
    <2>1. ~u.back
      BY <1>c
    <2>2. GenOn(w.d) => i \in DOMAIN u.nodes /\ SafeOut(u.nodes[i].launch, w.out)
      BY <1>a, <2>1 DEF SafeOut
    <2>3. {"phase", "form", "program", "nodes", "back"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    \* Marking the update untrusted keeps what the rollback's premises read.
    <2> DEFINE x == FailsUntrusted(w)
    <2>4. /\ WorldR(x, b) /\ x.d.active = w.d.active /\ x.out = w.out
          /\ U(x).phase = u.phase /\ U(x).form = u.form /\ U(x).program = u.program /\ U(x).nodes = u.nodes
      BY <2>3, FailsUntrustedR
    <2>5. GenOn(x.d) = GenOn(w.d) /\ (x.d.active => U(x).phase \in {"switching", "trial"})
      BY <2>4 DEF GenOn, U
    <2>6. GenOn(x.d) => i \in DOMAIN U(x).nodes /\ SafeOut(U(x).nodes[i].launch, x.out)
      BY <2>2, <2>4, <2>5
    <2> QED
      BY <2>4, <2>5, <2>6, RollBackR
  \* A target the command did not reach is of an epoch update, which counts no engine back.
  <1>2. i # 0 /\ at.target /\ u.phase \in {"switching", "trial"} => WorldR(RollBack(FailsUntrusted(w), i), b)
    <2> SUFFICES ASSUME at.target, u.phase \in {"switching", "trial"}
                 PROVE  WorldR(RollBack(FailsUntrusted(w), i), b)
      OBVIOUS
    <2> DEFINE x == FailsUntrusted(w)
    <2>1. {"phase", "form"} \subseteq UFields \ {"untrusted"}
      BY DEF UFields
    <2>2. WorldR(x, b) /\ U(x).phase = u.phase /\ U(x).form = u.form
      BY <2>1, FailsUntrustedR
    <2>3. u.form = "epoch"
      BY <1>b
    <2>4. ~GenOn(x.d) /\ (x.d.active => U(x).phase \in {"switching", "trial"})
      BY <2>2, <2>3 DEF GenOn, U
    <2> QED
      BY <2>2, <2>4, RollBackR
  <1>2a. u.phase = "preparing" => WorldR(Abandon(AbandonsUntrusted(w)), b)
    <2>1. "phase" \in UFields \ {"untrusted"}
      BY DEF UFields
    <2> QED
      BY <2>1, FailsUntrustedR, AbandonR DEF U
  <1>3. WorldR(Stop(w, launch), b)
    BY StopR
  <1>4. \A v : WorldR(Stop(SetU(w, "tleft", v), launch), b) /\ WorldR(Stop(SetU(w, "drained", v), launch), b)
    BY SetUR, StopR DEF UFields, SeqUFields, TrackedU
  <1>5. u.form = "epoch" => \A v : WorldR(Stop(SetU(w, "acked", v), launch), b)
    BY SetUAckedR, StopR DEF GenOn, GenForm, U
  <1> HIDE DEF at, i
  <1> QED
    BY <1>1, <1>2, <1>2a, <1>3, <1>4, <1>5 DEF Undelivered, at, i

LEMMA ProveHeldR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW l
  PROVE  WorldR(ProveHeld(w, l), b)
  <1> DEFINE gone == {p \in w.d.held : p[2] = l}
             left == w.d.held \ gone
             freed == {p[1] : p \in gone} \ {p[1] : p \in left}
             w1 == [w EXCEPT !.d["held"] = left]
  <1>0. /\ {"held", "retire"} \subseteq DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
        /\ DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
    BY WorldFactsR DEF DFields
  <1>1. WorldR(w1, b)
    BY <1>0, DFieldR
  <1>2. WorldR([w1 EXCEPT !.d["retire"] = w.d.retire \cup freed], b)
    BY <1>0, <1>1, DFieldR
  <1>3. ProveHeld(w, l) = [w1 EXCEPT !.d["retire"] = w.d.retire \cup freed]
    BY <1>0 DEF ProveHeld
  <1> QED
    BY <1>2, <1>3

LEMMA ProveHeldAllR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, IsSeq(es)
  PROVE  WorldR(ProveHeldAll(w, es), b)
  <1> DEFINE Op(x, e) == IF e.k = "exit" /\ ~("DropIdleExits" \in Hazards /\ ~x.d.active) THEN ProveHeld(x, e.launch) ELSE x
             FoldP(x) == WorldR(x, b)
  <1>1. FoldP(w)
    BY DEF FoldP
  <1>2. \A acc : \A i \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[i]))
    BY ProveHeldR DEF FoldP
  <1>3. FoldP(Fold(es, w, Op))
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(es), FoldInv, IsaM("blast")
  <1> QED
    BY <1>3 DEF ProveHeldAll, FoldP

\* With nothing in flight the retirement begins with its first claim: the retirement record, a
\* field no fold reads, replaced whole.

LEMMA RetireQueuedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW input
  PROVE  WorldR(RetireQueued(w, input), b)
  <1>0. "retirement" \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
    BY DEF DFields
  <1>1. \A r : WorldR([w EXCEPT !.d["retirement"] = r], b)
    BY <1>0, DFieldR
  <1>2. \A r, s : WorldR(ClaimAsk([w EXCEPT !.d["retirement"] = r], s), b)
    BY <1>1, ClaimAskR
  <1> QED
    BY <1>2 DEF RetireQueued

\* The retirement record's cursor, error and ticket changed, or the retirement ended with the epochs
\* awaiting retirement changed: fields no fold reads.

LEMMA RetirementClaimedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ok
  PROVE  WorldR(RetirementClaimed(w, ok), b)
  <1> DEFINE r == w.d.retirement
             batch == r.steps[r.cursor].batch
             after == {j \in (r.cursor + 1)..Len(r.steps) : ok \/ r.steps[j].batch # batch}
             cursor == IF after = {} THEN Len(r.steps) + 1 ELSE CHOOSE j \in after : \A x \in after : j <= x
             err == r.err \/ ~ok
  <1>1. WorldR(ClaimAsk([w EXCEPT !.d.retirement.cursor = cursor, !.d.retirement.err = err,
                                   !.d.retirement.ticket = Ticket(w)], r.steps[cursor]), b)
    BY RetirementFieldsR, ClaimAskR
  <1>2. WorldR([w EXCEPT !.d.retirement = NoRetirement, !.d.retire = IF err THEN @ ELSE @ \ r.retiring], b)
    BY RetirementFieldsR
  <1> QED
    BY <1>1, <1>2 DEF RetirementClaimed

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
        BY DEF WorldR, RollRel, RelOK, LastEnd
      <3> QED
        BY <2>1, <3>1 DEF EvFact
    <2>3. acc.d.active => b.active /\ U(acc).n = b.u.n
      BY DEF WorldR, RollRel, RelOK, LastEnd
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, ProveExitR, HelloR, ReportArrivedR, ExitR DEF EventKinds, EvFact
  \* The fold's invariant as a predicate of one argument, opaque to the instantiation of `FoldInv`.
  <1> DEFINE FoldP(x) == WorldR(x, b)
  <1>3. WorldR(Fold(es, w, Op), b)
    <2>1. FoldP(w) /\ \A acc : \A j \in 1..Len(es) : FoldP(acc) => FoldP(Op(acc, es[j]))
      BY <1>2 DEF FoldP
    <2> HIDE DEF Op, FoldP
    <2>2. FoldP(Fold(es, w, Op))
      BY ONLY <1>1, <2>1, FoldInv, IsaM("blast")
    <2> QED
      BY <2>2 DEF FoldP
  <1> QED
    BY <1>3 DEF Events

LEMMA AdvanceUpdaterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, EventsOK(es), \A j \in 1..Len(es) : EvFact(es[j], b)
  PROVE  WorldR(AdvanceUpdater(w, es), b)
  <1>1. WorldR(ProveHeldAll(w, es), b)
    BY ProveHeldAllR DEF EventsOK
  <1> QED
    BY <1>1, EventsR, ResolveStopsR, ProgressR, SettleR DEF AdvanceUpdater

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
  \* A preparing or abandoned update is active (`BaseOK`).
  <1>3. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1> HIDE DEF f
  <1> QED
    BY <1>2, <1>3, StartClaimsR DEF ClaimPrepared, f, FinishKinds

LEMMA StartSpawnTargetsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(StartSpawnTargets(w), b)
  <1> DEFINE u == U(w)
             c == [NoCont EXCEPT !.k = "spawns", !.next = 1, !.ticket = Ticket(w)]
  <1>1. u.launches # << >> => 1 \in DOMAIN u.launches
    <2>1. IsSeq(u.launches)
      BY DEF WorldR, RollD, KindsOK, U
    <2>2. PICK S : u.launches \in Seq(S)
      BY <2>1 DEF IsSeq
    <2>3. u.launches # << >> => Len(u.launches) \in Nat \ {0}
      BY <2>2, EmptySeq
    <2> QED
      BY <2>1, <2>3, IsSeqLen
  \* A preparing update is active (`BaseOK`).
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>2. u.launches # << >> => WorldR(SetCont(w, c), b)
    <2>1. ContOK(c) /\ c.k = "spawns" /\ c.next = 1
      BY StepContOK DEF NoCont
    <2> QED
      BY <1>0, <1>1, <2>1, SetContR
  <1> HIDE DEF c
  <1> QED
    BY <1>2, SpawnAskR, AbandonR DEF StartSpawnTargets, c

LEMMA PrepareEpochR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase = "preparing"
  PROVE  WorldR(PrepareEpoch(w), b)
  <1> DEFINE u == U(w)
             heads == HeadIndices(u.nodes)
             Op(s, idx) == [w |-> HoldSanitizerAsk(s.w, u.nodes[idx].launch, TRUE),
                            p |-> Append(s.p, Pending(Ticket(s.w), idx, FALSE, 0))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.active /\ U(s.w).phase = "preparing"
             st == Fold(heads, [w |-> w, p |-> << >>], Op)
  \* A preparing update is active (`BaseOK`).
  <1>0. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. IsSeq(heads)
    BY WorldFactsR, HeadIndicesSeq
  <1>2. FoldP([w |-> w, p |-> << >>])
    BY <1>0, IsSeqEmpty DEF FoldP
  <1>3. \A acc : \A j \in 1..Len(heads) : FoldP(acc) => FoldP(Op(acc, heads[j]))
    BY HoldSanitizerAskR, IsSeqAppend DEF FoldP
  <1>4. FoldP(st)
    <2> HIDE DEF Op, FoldP, heads, u
    <2> QED
      BY ONLY <1>1, <1>2, <1>3, FoldInv, IsaM("blast")
  <1>5. WorldR(SetCont(st.w, [NoCont EXCEPT !.k = "sanitizers", !.pending = st.p]), b)
    <2> DEFINE c == [NoCont EXCEPT !.k = "sanitizers", !.pending = st.p]
    <2>1. ContOK(c) /\ c.k = "sanitizers"
      BY <1>4, PendingContOK, ContKinds DEF FoldP
    <2>2. WorldR(SetCont(st.w, c), b)
      <3> HIDE DEF c
      <3> QED
        BY <1>4, <2>1, SetContR DEF FoldP
    <2> QED
      BY <2>2 DEF c
  <1> HIDE DEF st, heads, Op, FoldP
  <1> QED
    BY <1>5, AbandonR, StartSpawnTargetsR DEF PrepareEpoch, st, heads, Op

LEMMA SanitizerHeldDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW outcome
  PROVE  WorldR(SanitizerHeldDone(w, ticket, outcome), b)
  <1> DEFINE c == w.d.cont
             at == FirstIndex(c.pending, LAMBDA p : p.ticket = ticket)
             u == U(w)
             entry == c.pending[at]
             rest == [j \in 1..(Len(c.pending) - 1) |-> IF j < at THEN c.pending[j] ELSE c.pending[j + 1]]
             ok == outcome.k = "done"
             w1 == IF ok THEN SetU(w, "sanHeld", u.sanHeld \cup {entry.index}) ELSE w
  <1>0. c.k = "sanitizers" => u.phase \in {"preparing", "abandoned"}
    BY DEF WorldR, RollD, PhaseOK, U
  <1>1. IsSeq(rest)
    <2>1. Len(c.pending) - 1 \in Int
      BY WorldFactsR, IsSeqLen
    <2> QED
      BY <2>1, IsSeqFn
  <1>2. WorldR(w1, b) /\ w1.d.active = w.d.active /\ U(w1).phase = u.phase
    <2>1. "sanHeld" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2> QED
      BY <2>1, SetUR
  <1>3. c.k = "sanitizers" /\ w.d.active =>
          /\ WorldR(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest]), b)
          /\ U(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest])).phase = u.phase
    <2> SUFFICES ASSUME c.k = "sanitizers", w.d.active
                 PROVE  /\ WorldR(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest]), b)
                        /\ U(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest])).phase = u.phase
      OBVIOUS
    <2> DEFINE c2 == [NoCont EXCEPT !.k = "sanitizers", !.pending = rest]
    <2>1. ContOK(c2) /\ c2.k = "sanitizers"
      BY <1>1, PendingContOK, ContKinds
    <2>2. WorldR(SetCont(w1, c2), b) /\ U(SetCont(w1, c2)).phase = u.phase
      <3> HIDE DEF c2
      <3> QED
        BY <1>0, <1>2, <2>1, SetContR
    <2> QED
      BY <2>2 DEF c2
  <1>4. WorldR(SetCont(w1, NoCont), b) /\ U(SetCont(w1, NoCont)).phase = u.phase
    BY <1>2, SetContR, ContKinds, NoContOK
  <1>5. c.k = "sanitizers" /\ w.d.active /\ ~Ended(u.phase) =>
          /\ WorldR(Abandon(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest])), b)
          /\ WorldR(Abandon(SetCont(w1, NoCont)), b)
          /\ WorldR(StartSpawnTargets(SetCont(w1, NoCont)), b)
    <2> SUFFICES ASSUME c.k = "sanitizers", w.d.active, ~Ended(u.phase)
                 PROVE  /\ WorldR(Abandon(SetCont(w1, [NoCont EXCEPT !.k = "sanitizers", !.pending = rest])), b)
                        /\ WorldR(Abandon(SetCont(w1, NoCont)), b)
                        /\ WorldR(StartSpawnTargets(SetCont(w1, NoCont)), b)
      OBVIOUS
    <2>1. u.phase = "preparing"
      BY <1>0 DEF Ended
    <2> QED
      BY <1>3, <1>4, <2>1, AbandonR, StartSpawnTargetsR
  <1>6. c.k = "sanitizers" /\ w.d.active /\ Ended(u.phase) =>
          WorldR(AbandonClaims(SetCont(w1, NoCont)), b)
    <2> SUFFICES ASSUME c.k = "sanitizers", w.d.active, Ended(u.phase)
                 PROVE  WorldR(AbandonClaims(SetCont(w1, NoCont)), b)
      OBVIOUS
    <2>1. u.phase = "abandoned"
      BY <1>0 DEF Ended
    <2> QED
      BY <1>4, <2>1, AbandonClaimsR
  <1> HIDE DEF w1, rest, entry, ok
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6 DEF SanitizerHeldDone, w1, rest, entry, ok

LEMMA RecoverySettleR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, w.d.cont.k = "none", U(w).form = "recovery",
         U(w).phase \notin {"trial", "committed"}, ~U(w).back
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
             FoldP(s) == /\ WorldR(s.w, b) /\ IsSeq(s.p) /\ s.w.d.cont = w.d.cont /\ s.w.d.active
                         /\ U(s.w).phase = u.phase /\ U(s.w).trelaunchDue = {} /\ ~U(s.w).back
             st == Fold(u.rhosts, [w |-> Route(w2, u.te, Whole), p |-> << >>], Op)
  \* A recovery is not of the epoch form: it starts no target again.
  <1>a. u.trelaunchDue = {}
    BY DueEmptyR
  <1>b. "failed" \in UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>1. WorldR(w2, b) /\ w2.d.cont = w.d.cont /\ U(w2).phase = u.phase /\ w2.d.active /\ U(w2).trelaunchDue = {}
        /\ ~U(w2).back
    <2>1. WorldR(w1, b) /\ w1.d.cont = w.d.cont /\ U(w1).phase = u.phase /\ w1.d.active
          /\ U(w1).trelaunchDue = {} /\ ~U(w1).back
      BY <1>a, <1>b, SetUR
    <2> QED
      BY <2>1, RecordR
  <1>2. IsSeq(u.rhosts)
    BY WorldFactsR
  <1>3. FoldP([w |-> Route(w2, u.te, Whole), p |-> << >>])
    <2>1. WorldR(Route(w2, u.te, Whole), b) /\ Route(w2, u.te, Whole).d = w2.d /\ U(Route(w2, u.te, Whole)) = U(w2)
      BY <1>1, RouteR, USameD
    <2> QED
      BY <1>1, <2>1, IsSeqEmpty DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(u.rhosts) : FoldP(acc) => FoldP(Op(acc, u.rhosts[j]))
    BY AskR, IsSeqAppend DEF FoldP
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, w2, w1, u
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  \* No preparation's continuation, and no start awaited, on the way to settling.
  <1>5a. ~Preparing(st.w.d) /\ ~Preparing(w2.d) /\ st.w.d.cont.k = "none" /\ w2.d.cont.k = "none"
    BY <1>1, <1>5 DEF FoldP, Preparing
  <1>6. WorldR(Enter(SetCont(st.w, [NoCont EXCEPT !.k = "publications", !.pending = st.p]), "committed"), b)
    <2> DEFINE c == [NoCont EXCEPT !.k = "publications", !.pending = st.p]
    <2>0. ContOK(c) /\ c.k = "publications"
      BY <1>5, PendingContOK DEF FoldP, NoCont
    <2>1. WorldR(SetCont(st.w, c), b) /\ SetCont(st.w, c).d.cont = c /\ U(SetCont(st.w, c)) = U(st.w)
          /\ SetCont(st.w, c).d.active
      BY <1>5, <2>0, SetContR DEF FoldP
    <2>2. ~Preparing(SetCont(st.w, c).d)
      BY <2>0, <2>1 DEF Preparing
    <2> HIDE DEF c
    <2>3. WorldR(Enter(SetCont(st.w, c), "committed"), b)
      BY <1>5, <2>0, <2>1, <2>2, EnterR DEF FoldP
    <2> QED
      BY <2>3 DEF c
  <1>7. WorldR(Settle(Enter(st.w, "committed")), b) /\ WorldR(Settle(Enter(w2, "abandoned")), b)
    <2>1. WorldR(Enter(st.w, "committed"), b)
      BY <1>5, <1>5a, EnterR DEF FoldP
    <2>2. WorldR(Enter(w2, "abandoned"), b)
      BY <1>1, <1>5a, EnterR
    <2> QED
      BY <2>1, <2>2, SettleR
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>0, <1>6, <1>7 DEF RecoverySettle, st, w2, w1, Op

LEMMA StartRecoveryR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), ~x.active, ~x.retirement.on, x.cont.k = "none",
         NEW input, input.k = "apply", input.form = "recovery", ApplyOK(input), ApplyFactR(input)
  PROVE  WorldR(StartRecovery([d |-> x, out |-> << >>], input), ActBase(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
             b == ActBase(x, input)
             w1 == [w EXCEPT !.d.active = TRUE, !.d.u = NewUpdate(input, w.d), !.d.trial = FALSE]
             w2 == Record(w1, input.te, [status |-> "preparing", mods |-> input.tmods, prev |-> "none", gen |-> 0])
             Op(s, r) == [w |-> Ask(s.w, [k |-> "restart", ticket |-> Ticket(s.w), replica |-> r.replica,
                                          epoch |-> input.te]),
                          p |-> Append(s.p, Pending(Ticket(s.w), 0, FALSE, r.replica))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p) /\ U(s.w) = U(w2) /\ s.w.d.cont = w2.d.cont /\ s.w.d.active
             st == Fold(input.replicas, [w |-> w2, p |-> << >>], Op)
  <1>0. WorldOK(w1) /\ w1.out = << >> /\ w1.d.active /\ w1.d.u = NewUpdate(input, x) /\ w1.d.ended = x.ended
        /\ w1.d.ticket = x.ticket /\ w1.d.cont = x.cont
    BY NewUpdateOK, IsSeqEmpty DEF WorldOK, DaemonOK, DFields
  <1>1. WorldR(w1, b) /\ U(w1).phase = "preparing" /\ U(w1).form = "recovery" /\ ~U(w1).back
    <2>1. WorldR(w1, b) /\ U(w1).phase = "preparing"
      BY <1>0, ActivateR
    <2>2. U(w1) = NewUpdate(input, x)
      BY <1>0 DEF U
    <2>3. NewUpdate(input, x).form = "recovery" /\ ~NewUpdate(input, x).back
      BY DEF NewUpdate, NoUpdate
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. WorldR(w2, b) /\ U(w2) = U(w1) /\ w2.d.cont = w1.d.cont /\ w2.d.active
    BY <1>0, <1>1, RecordR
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
        /\ st.w.d.active /\ U(st.w).form = "recovery" /\ ~U(st.w).back
    BY <1>0, <1>1, <1>2, <1>6 DEF FoldP
  <1>8. ContOK([NoCont EXCEPT !.k = "restarts", !.pending = st.p])
    BY <1>7, PendingContOK
  <1>9. [NoCont EXCEPT !.k = "restarts", !.pending = st.p].k = "restarts"
    BY DEF NoCont
  <1> HIDE DEF st, w2, w1, Op, FoldP
  <1> QED
    BY <1>7, <1>8, <1>9, SetContR, RecoverySettleR DEF StartRecovery, st, w2, w1, Op, w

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
  <1>0. {"started", "rfailed"} \subseteq UFields \ (SeqUFields \cup TrackedU)
    BY DEF UFields, SeqUFields, TrackedU
  <1>2. WorldR(w1, b) /\ w1.d.cont = c /\ U(w1).phase = u.phase /\ U(w1).form = u.form /\ w1.d.active = w.d.active
        /\ U(w1).back = u.back
    <2> DEFINE y == SetU(w, "started", u.started \cup {[replica |-> replica, launch |-> outcome.launch]})
    <2>1. WorldR(y, b) /\ y.d.cont = c /\ U(y).phase = u.phase /\ U(y).form = u.form /\ y.d.active = w.d.active
          /\ U(y).back = u.back
      BY <1>0, SetUR
    <2>2. LET z == Send(y, [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te])
          IN WorldR(z, b) /\ z.d.cont = c /\ U(z).phase = u.phase /\ U(z).form = u.form /\ z.d.active = w.d.active
             /\ U(z).back = u.back
      <3>1. WorldR(Send(y, [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te]), b)
            /\ Send(y, [k |-> "adopt", launch |-> outcome.launch, epoch |-> u.te]).d = y.d
        BY <2>1, SendR
      <3> QED
        BY <2>1, <3>1, USameD
    <2>3. WorldR(SetU(w, "rfailed", TRUE), b) /\ SetU(w, "rfailed", TRUE).d.cont = c
          /\ U(SetU(w, "rfailed", TRUE)).phase = u.phase /\ U(SetU(w, "rfailed", TRUE)).form = u.form
          /\ SetU(w, "rfailed", TRUE).d.active = w.d.active /\ U(SetU(w, "rfailed", TRUE)).back = u.back
      BY <1>0, SetUR
    <2> HIDE DEF y
    <2> QED
      BY <2>2, <2>3 DEF y
  \* Starts are awaited by an active update (`BaseOK`) that prepares and goes forward (`PhaseOK`).
  <1>3. c.k = "restarts" => /\ c.k \notin {"spawns", "copies", "claims"} /\ w.d.active
                          /\ u.phase \notin {"trial", "committed"} /\ ~u.back
    BY DEF WorldR, RollD, BaseOK, PhaseOK, U
  <1>4. WorldR(SetCont(w1, NoCont), b) /\ SetCont(w1, NoCont).d.cont.k = "none"
        /\ U(SetCont(w1, NoCont)) = U(w1) /\ SetCont(w1, NoCont).d.active = w1.d.active
    BY <1>2, SetContR, ContKinds, NoContOK
  <1> HIDE DEF w1, rest
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, ContPendingR, RecoverySettleR DEF RecoveryRestartDone, w1, rest

LEMMA RecoveryPublishedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket
  PROVE  WorldR(RecoveryPublished(w, ticket), b)
  <1> DEFINE c == w.d.cont
             rest == Filter(c.pending, LAMBDA p : p.ticket # ticket)
  <1>1. IsSeq(rest)
    <2>1. IsSeq(c.pending)
      BY WorldFactsR
    <2> HIDE DEF c
    <2> QED
      BY ONLY <2>1, FilterSeq, IsaM("blast")
  <1> HIDE DEF rest
  <1> QED
    BY <1>1, ContPendingR, SetContR, ContKinds, NoContOK, SettleR DEF RecoveryPublished, rest

LEMMA ApplyUpdateR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), NEW input, input.k = "apply", ApplyOK(input),
         InputFactR(x, input)
  PROVE  WorldR(ApplyUpdate([d |-> x, out |-> << >>], input), ActBase(x, input))
  <1> DEFINE w == [d |-> x, out |-> << >>]
             b == ActBase(x, input)
  \* An update or a retirement in flight refuses the apply.
  <1>1. CASE x.active \/ x.retirement.on
    <2>1. b = x /\ ApplyUpdate(w, input) = w
      BY <1>1 DEF ActBase, ApplyUpdate
    <2> QED
      BY <2>1, BaseR
  <1>2. CASE ~x.active /\ ~x.retirement.on /\ input.form = "recovery"
    <2>1. ApplyUpdate(w, input) = StartRecovery(w, input)
      BY <1>2 DEF ApplyUpdate
    <2> QED
      BY <1>2, <2>1, StartRecoveryR DEF InputFactR
  <1>3. CASE ~x.active /\ ~x.retirement.on /\ input.form # "recovery"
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

LEMMA RetainedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW kept
  PROVE  WorldR(Retained(w, kept), b)
  BY SetRetentionR, NoRetentionOK, SendR DEF Retained

LEMMA RetentionProgressR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(RetentionProgress(w), b)
  <1> DEFINE r == w.d.retention
             POp(acc, h) == acc \o [e \in 1..Len(r.epochs) |-> [host |-> r.hosts[h], epoch |-> r.epochs[e]]]
             pairs == FoldRange(Len(r.hosts), << >>, POp)
             Op(s, x) == [w |-> Ask(s.w, [k |-> "keep", ticket |-> Ticket(s.w), host |-> x.host, epoch |-> x.epoch,
                                          toHost |-> FALSE]),
                          p |-> Append(s.p, Ticket(s.w))]
             FoldP(s) == WorldR(s.w, b) /\ IsSeq(s.p)
             st == Fold(pairs, [w |-> w, p |-> << >>], Op)
  <1>1. IsSeq(r.hosts) /\ IsSeq(r.epochs) /\ Len(r.hosts) \in Nat /\ Len(r.epochs) \in Nat
    BY WorldFactsR, IsSeqLen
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
  <1>3. FoldP([w |-> w, p |-> << >>])
    BY IsSeqEmpty DEF FoldP
  <1>4. \A acc : \A j \in 1..Len(pairs) : FoldP(acc) => FoldP(Op(acc, pairs[j]))
    BY AskR, IsSeqAppend DEF FoldP
  <1>5. FoldP(st)
    <2> HIDE DEF Op, FoldP, pairs, POp, r
    <2> QED
      BY ONLY <1>2, <1>3, <1>4, FoldInv, IsaM("blast")
  <1>6. WorldR(st.w, b) /\ IsSeq(st.p)
    BY <1>5 DEF FoldP
  \* The retention record replaced whole by the one with the two fields changed.
  <1>7. WorldR([st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p], b)
    <2> DEFINE x == st.w.d.retention
               r2 == [x EXCEPT !.began = TRUE, !.keeping = st.p]
    <2>1. DOMAIN st.w = {"d", "out"} /\ DOMAIN st.w.d = DFields /\ RetentionOK(x)
      BY <1>6, WorldFactsR
    <2>2. [st.w EXCEPT !.d.retention.began = TRUE, !.d.retention.keeping = st.p] = [st.w EXCEPT !.d.retention = r2]
      BY <2>1 DEF DFields, RetentionOK, RFields
    <2>3. RetentionOK(r2)
      BY <1>6, <2>1 DEF RetentionOK, RFields
    <2> HIDE DEF r2
    <2> QED
      BY <1>6, <2>2, <2>3, SetRetentionR
  <1> HIDE DEF st, pairs, POp, Op, FoldP
  <1> QED
    BY <1>6, <1>7, RetainedR DEF RetentionProgress, st, pairs, POp, Op

LEMMA RetainR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW input, IsSeq(input.engines), IsSeq(input.epochs), IsSeq(input.hosts)
  PROVE  WorldR(Retain(w, input), b)
  <1> DEFINE Op(x, l) == IF l \in input.reaped THEN x
                         ELSE [w |-> Stop(x.w, l), s |-> Append(x.s, [ticket |-> Ticket(x.w), launch |-> l])]
             FoldP(x) == WorldR(x.w, b) /\ IsSeq(x.s)
             st == Fold(input.engines, [w |-> w, s |-> << >>], Op)
  <1>1. FoldP([w |-> w, s |-> << >>])
    BY IsSeqEmpty DEF FoldP
  <1>2. \A acc : \A j \in 1..Len(input.engines) : FoldP(acc) => FoldP(Op(acc, input.engines[j]))
    BY StopR, IsSeqAppend DEF FoldP
  <1>3. FoldP(st)
    <2> HIDE DEF Op, FoldP
    <2> QED
      BY ONLY <1>1, <1>2, IsSeq(input.engines), FoldInv, IsaM("blast")
  <1>4. RetentionOK([NoRetention EXCEPT !.on = TRUE, !.epochs = input.epochs, !.hosts = input.hosts,
                                        !.stopping = st.s])
    BY <1>3, NoRetentionOK DEF FoldP, RetentionOK, RFields
  <1>5. WorldR([st.w EXCEPT !.d.retention = [NoRetention EXCEPT !.on = TRUE, !.epochs = input.epochs,
                                                                 !.hosts = input.hosts, !.stopping = st.s]], b)
    BY <1>3, <1>4, SetRetentionR DEF FoldP
  <1> HIDE DEF st, Op, FoldP
  <1> QED
    BY <1>5, SendR, RetentionProgressR DEF Retain, st, Op

LEMMA RetentionStoppedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW outcome
  PROVE  WorldR(RetentionStopped(w, ticket, outcome), b)
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.stopping)
    BY WorldFactsR
  <1>2. IsSeq(Filter(r.stopping, LAMBDA s : s.ticket # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  \* The retention record replaced whole by the one with the two fields changed.
  <1>3. WorldR([w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                          !.d.retention.unproven = @ \/ outcome.k # "done"], b)
    <2> DEFINE r2 == [r EXCEPT !.stopping = Filter(r.stopping, LAMBDA s : s.ticket # ticket),
                               !.unproven = r.unproven \/ outcome.k # "done"]
    <2>1. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ RetentionOK(r)
      BY WorldFactsR
    <2>2. [w EXCEPT !.d.retention.stopping = Filter(@, LAMBDA s : s.ticket # ticket),
                    !.d.retention.unproven = @ \/ outcome.k # "done"] = [w EXCEPT !.d.retention = r2]
      BY <2>1 DEF DFields, RetentionOK, RFields
    <2>3. RetentionOK(r2)
      BY <1>2, <2>1 DEF RetentionOK, RFields
    <2> HIDE DEF r2
    <2> QED
      BY <2>2, <2>3, SetRetentionR
  <1> QED
    BY <1>3, RetentionProgressR DEF RetentionStopped

LEMMA RetentionKeptR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW ticket, NEW outcome
  PROVE  WorldR(RetentionKept(w, ticket, outcome), b)
  <1> DEFINE r == w.d.retention
  <1>1. IsSeq(r.keeping)
    BY WorldFactsR
  <1>2. IsSeq(Filter(r.keeping, LAMBDA t : t # ticket))
    <2> HIDE DEF r
    <2> QED
      BY ONLY <1>1, FilterSeq, IsaM("blast")
  \* The retention record replaced whole by the one with the two fields changed.
  <1>3. WorldR([w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                          !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}], b)
    <2> DEFINE r2 == [r EXCEPT !.keeping = Filter(r.keeping, LAMBDA t : t # ticket),
                               !.failed = r.failed \/ outcome.k \notin {"kept", "done"}]
    <2>1. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields /\ RetentionOK(r)
      BY WorldFactsR
    <2>2. [w EXCEPT !.d.retention.keeping = Filter(@, LAMBDA t : t # ticket),
                    !.d.retention.failed = @ \/ outcome.k \notin {"kept", "done"}] = [w EXCEPT !.d.retention = r2]
      BY <2>1 DEF DFields, RetentionOK, RFields
    <2>3. RetentionOK(r2)
      BY <1>2, <2>1 DEF RetentionOK, RFields
    <2> HIDE DEF r2
    <2> QED
      BY <2>2, <2>3, SetRetentionR
  <1> QED
    BY <1>3, RetentionProgressR DEF RetentionKept

LEMMA SourceCopiedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c), c.k = "copies", NEW ok, w.d.cont.k = "none",
         U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(SourceCopied(w, c, ok), b)
  <1>1. ContOK([c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)])
        /\ [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)].k = "copies"
    BY DEF ContOK, CFields
  \* A copy goes with a preparing or abandoned update: active, with no target being started again
  \* and, the copy having ended, no continuation.
  <1>0. w.d.active /\ U(w).trelaunchDue = {} /\ ~Preparing(w.d)
    <2>1. w.d.active
      BY DEF WorldR, RollD, BaseOK, U
    <2>2. U(w).trelaunchDue = {}
      BY DueEmptyR
    <2> QED
      BY <2>1, <2>2 DEF Preparing
  <1>2. WorldR(Settle(Enter(SetU(w, "failed", TRUE), "abandoned")), b)
    <2>1. "failed" \in UFields \ (SeqUFields \cup TrackedU)
      BY DEF UFields, SeqUFields, TrackedU
    <2>2. /\ WorldR(SetU(w, "failed", TRUE), b) /\ U(SetU(w, "failed", TRUE)).phase = U(w).phase
          /\ U(SetU(w, "failed", TRUE)).trelaunchDue = {} /\ SetU(w, "failed", TRUE).d.cont = w.d.cont
      BY <1>0, <2>1, SetUR
    <2>2a. ~Preparing(SetU(w, "failed", TRUE).d)
      BY <1>0, <2>2 DEF Preparing
    <2>3. WorldR(Enter(SetU(w, "failed", TRUE), "abandoned"), b)
      BY <1>0, <2>2, <2>2a, EnterR
    <2> QED
      BY <2>3, SettleR
  <1>4. ~Ended(U(w).phase) => WorldR(SetCont(w, [c EXCEPT !.next = c.next + 1, !.ticket = Ticket(w)]), b)
    BY <1>0, <1>1, SetContR
  <1>5. ~Ended(U(w).phase) => WorldR(SourcesCopied(w), b)
    BY SourcesCopiedR DEF Ended
  <1> QED
    BY <1>0, <1>2, <1>4, <1>5, AskR, SettleR DEF SourceCopied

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
    BY IsSeqLen DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
  \* A preparing or abandoned update is active (`BaseOK`).
  <1>0a. w.d.active
    BY DEF WorldR, RollD, BaseOK, U
  <1>1. WorldR(w1, b) /\ U(w1).launches = u.launches /\ U(w1).phase = u.phase /\ w1.d.cont.k = "none"
        /\ w1.d.active
    <2>1. t.launch \in Launches /\ Info[t.launch].kind = "target" /\ w.d.cont.k # "claims" /\ u.phase # "rolled_back"
          /\ "launch" \in DOMAIN t
      BY <1>0
    <2>2. /\ WorldR(SetU(w, "targets", Append(u.targets, t)), b)
          /\ SetU(w, "targets", Append(u.targets, t)).d.cont = w.d.cont
          /\ SetU(w, "targets", Append(u.targets, t)).d.active = w.d.active
          /\ \A g \in UFields \ {"targets"} : U(SetU(w, "targets", Append(u.targets, t)))[g] = u[g]
      <3> HIDE DEF t
      <3> QED
        BY <2>1, SetUTargetsAppendR
    <2>3. {"launches", "phase"} \subseteq UFields \ {"targets"}
      BY DEF UFields
    <2> HIDE DEF t
    <2> QED
      BY <1>0a, <2>2, <2>3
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
  \* A spawn's end that finds the update ended finds it abandoned: spawns go on only while it
  \* prepares or once it was abandoned.
  <1>4. Ended(u.phase) => WorldR(AbandonClaims(Stop(w1, l.launch)), b) /\ WorldR(AbandonClaims(w1), b)
    <2> SUFFICES ASSUME Ended(u.phase)
                 PROVE  WorldR(AbandonClaims(Stop(w1, l.launch)), b) /\ WorldR(AbandonClaims(w1), b)
      OBVIOUS
    <2>1. U(w1).phase = "abandoned"
      BY <1>1 DEF Ended
    <2>2. WorldR(Stop(w1, l.launch), b) /\ U(Stop(w1, l.launch)).phase = "abandoned"
      BY <1>1, <2>1, StopR
    <2> HIDE DEF w1, l, t
    <2> QED
      BY <1>1, <2>1, <2>2, AbandonClaimsR
  \* Not ended, the update prepares: a failed spawn abandons it, the last spawn claims.
  <1>5. ~Ended(u.phase) => WorldR(Abandon(w1), b) /\ WorldR(ClaimPrepared(w1), b)
    <2>1. ~Ended(u.phase) => U(w1).phase = "preparing"
      BY <1>1 DEF Ended
    <2> HIDE DEF w1, l, t
    <2> QED
      BY <1>1, <2>1, AbandonR, ClaimPreparedR
  <1> HIDE DEF w1, l, t
  <1> QED
    BY <1>2, <1>4, <1>5 DEF Spawned, w1, l, t

LEMMA ClaimedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c), c.k = "claims", c.ticket # 0, NEW ok,
         w.d.cont.k = "none", w.d.active, U(w).phase # "trial",
         c.finish.k = "rollback" => EpochOn(w.d) /\ c.stopped = Leaving(U(w)) /\ Leaving(U(w)) \subseteq U(w).texited
                                    /\ U(w).trelaunchDue = {} /\ U(w).back /\ U(w).tdraining
                                    /\ U(w).tstaying \subseteq b.u.tstaying \cup U(w).texited
                                    /\ (U(w).tstaying # {} => DOMAIN c.steps # {}),
         c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
  PROVE  WorldR(Claimed(w, c, ok), b)
  <1>1. FinishOK(c.finish) /\ c.finish.k \in FinishKinds
    BY DEF ContOK
  <1>2. Ticket(w) # 0
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, Ticket, U
  \* The next claim: the claims go on with the same finish, stopped engines and a new ticket.
  <1>3. \A cursor, err :
          WorldR(ClaimAsk(SetCont(w, ClaimsCont(c.steps, cursor, err, c.finish, Ticket(w), c.stopped, {})),
                          c.steps[cursor]), b)
    <2> SUFFICES ASSUME NEW cursor, NEW err
                 PROVE  WorldR(ClaimAsk(SetCont(w, ClaimsCont(c.steps, cursor, err, c.finish, Ticket(w), c.stopped, {})),
                                        c.steps[cursor]), b)
      OBVIOUS
    <2> DEFINE c2 == ClaimsCont(c.steps, cursor, err, c.finish, Ticket(w), c.stopped, {})
    <2>1. /\ ContOK(c2) /\ c2.k = "claims" /\ c2.finish = c.finish /\ c2.ticket = Ticket(w)
          /\ c2.stopped = c.stopped /\ c2.steps = c.steps
      BY <1>1, ClaimsContOK DEF ClaimsCont, NoCont
    <2>2. WorldR(SetCont(w, c2), b)
      <3> HIDE DEF c2
      <3> QED
        BY <1>2, <2>1, SetContR
    <2> HIDE DEF c2
    <2> QED
      BY <2>2, ClaimAskR DEF c2
  \* The last claim answered: the claims end.
  <1>4. ~Preparing(w.d)
    BY DEF Preparing
  <1>5. \A err : WorldR(ClaimsEnd(w, c.finish, c.stopped, err, TRUE), b)
    BY <1>1, <1>4, ClaimsEndR
  \* `Claimed`'s next cursor and error, named as it names them.
  <1> DEFINE batch == c.steps[c.cursor].batch
             after == {j \in (c.cursor + 1)..Len(c.steps) : ok \/ c.steps[j].batch # batch}
             cursor == IF after = {} THEN Len(c.steps) + 1 ELSE CHOOSE j \in after : \A x \in after : j <= x
             err == c.err \/ ~ok
  <1> HIDE DEF batch, after, cursor, err
  <1>6. WorldR(ClaimAsk(SetCont(w, ClaimsCont(c.steps, cursor, err, c.finish, Ticket(w), c.stopped, {})),
                        c.steps[cursor]), b)
    BY <1>3
  <1>7. WorldR(ClaimsEnd(w, c.finish, c.stopped, err, TRUE), b)
    BY <1>5
  <1> QED
    BY <1>6, <1>7 DEF Claimed, batch, after, cursor, err

(* An end of an effect is an input of its own, so the world it is taken in *)
(* keeps serving the targets the base keeps.                                *)

LEMMA ReplyR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).tstaying \subseteq b.u.tstaying, NEW ticket, NEW effect, NEW outcome
  PROVE  WorldR(Reply(w, ticket, effect, outcome), b)
  <1> DEFINE c == w.d.cont
             w0 == SetCont(w, NoCont)
  <1>1. WorldR(w0, b) /\ U(w0) = U(w) /\ w0.d.active = w.d.active /\ w0.d.cont.k = "none" /\ ContOK(c)
    BY SetContR, ContKinds, NoContOK, WorldFactsR DEF SetCont
  <1>2. c.k \in {"spawns", "copies"} => U(w).phase \in {"preparing", "abandoned"}
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
  <1>3. c.k = "spawns" => c.next \in DOMAIN U(w).launches
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
  <1>4. /\ c.k = "claims" /\ c.ticket # 0 /\ c.finish.k = "rollback" =>
             EpochOn(w.d) /\ c.stopped = Leaving(U(w)) /\ Leaving(U(w)) \subseteq U(w).texited
             /\ U(w).trelaunchDue = {} /\ U(w).back /\ U(w).tdraining
        /\ c.k = "claims" /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"}
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, Preparing, U
  \* A claim answered may end a rollback's claims: the input, an end of its own, keeps serving no
  \* target the base did not keep, and claims that keep a target have steps (`StayOK`).
  <1>4a. c.k = "claims" /\ c.ticket # 0 /\ c.finish.k = "rollback" =>
           /\ U(w).tstaying \subseteq b.u.tstaying \cup U(w).texited
           /\ U(w).tstaying # {} => DOMAIN c.steps # {}
    BY DEF WorldR, RollD, StayOK, U
  <1>5. EpochOn(w0.d) = EpochOn(w.d)
    BY <1>1 DEF EpochOn, U
  \* Claims in flight go with an active update (`BaseOK`) that is not on trial (`PhaseOK`).
  <1>6. c.k = "claims" => w.d.active /\ U(w).phase # "trial"
    BY DEF WorldR, RollD, BaseOK, PhaseOK, U
  <1> HIDE DEF c, w0
  <1>7. CASE c.k = "copies" /\ effect.k = "copy" /\ c.ticket = ticket
    <2>1. WorldR(SourceCopied(w0, c, outcome.k = "done"), b)
      BY <1>1, <1>2, <1>7, SourceCopiedR
    <2> QED
      BY <1>7, <2>1 DEF Reply, c, w0
  <1>8. CASE c.k = "spawns" /\ effect.k = "spawn" /\ c.ticket = ticket
    <2>1. WorldR(Spawned(w0, c, outcome.k = "done", outcome.k = "unknown"), b)
      BY <1>1, <1>2, <1>3, <1>8, SpawnedR
    <2> QED
      BY <1>8, <2>1 DEF Reply, c, w0
  <1>9. CASE c.k = "claims" /\ c.ticket # 0 /\ effect.k = "claim" /\ c.ticket = ticket
    <2>1. WorldR(Claimed(w0, c, outcome.k = "done"), b)
      BY <1>1, <1>4, <1>4a, <1>5, <1>6, <1>9, ClaimedR
    <2> QED
      BY <1>9, <2>1 DEF Reply, c, w0
  <1>10. CASE ~(c.k = "copies" /\ effect.k = "copy" /\ c.ticket = ticket)
              /\ ~(c.k = "spawns" /\ effect.k = "spawn" /\ c.ticket = ticket)
              /\ ~(c.k = "claims" /\ c.ticket # 0 /\ effect.k = "claim" /\ c.ticket = ticket)
    BY <1>10 DEF Reply, c
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10

(* `target_relaunched`: the target started again replaces the one lost, whose *)
(* earlier launch was proven ended; one that did not start rolls back.      *)

LEMMA TargetRelaunchedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW j \in U(w).trelaunchDue, NEW previous,
         U(w).targets[j].launch = previous, NEW outcome,
         outcome.k = "started" => /\ previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous]
                                  /\ outcome.launch \notin NL(U(w)) \cup TL(U(w))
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
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, EpochOn, U
  <1>1. /\ WorldR(w1, b) /\ w1.d.active /\ w1.d.cont = w.d.cont
        /\ U(w1) = [u EXCEPT !.trelaunchDue = u.trelaunchDue \ {j}]
    <2>1. w.d.active
      BY DEF WorldR, RollD, DueOK, BaseOK, U
    <2> QED
      BY <2>1, SetUDueShrinkR
  <1>b. /\ U(w1).targets = u.targets /\ U(w1).nodes = u.nodes
        /\ U(w1).texited = u.texited /\ U(w1).phase = u.phase /\ U(w1).back = u.back
        /\ U(w1).form = u.form /\ j \notin U(w1).trelaunchDue /\ DOMAIN u = UFields
    <2> HIDE DEF w1, L, v, w2
    <2>1. DOMAIN u = UFields
      BY WorldFactsR
    <2>2. /\ "trelaunchDue" \in UFields /\ "targets" \in UFields /\ "nodes" \in UFields
          /\ "texited" \in UFields /\ "phase" \in UFields /\ "back" \in UFields /\ "form" \in UFields
      BY DEF UFields
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>2. CASE outcome.k = "started"
    <2>1. IsSeq(u.targets) /\ IsSeq(v) /\ DOMAIN v = DOMAIN u.targets
      <3>1. IsSeq(u.targets)
        BY WorldFactsR
      <3> QED
        BY <3>1, IsSeqDomain
    <2>2. L \in Launches /\ Info[L].kind = "relaunch" /\ L \notin NL(U(w1))
      BY <1>2, <1>b, KindAssumption DEF NL
    \* Every target record has a launch, which the relaunch replaces at `j` alone.
    <2>1a. \A k \in DOMAIN u.targets : "launch" \in DOMAIN u.targets[k]
      BY DEF WorldR, RollD, KindsOK, U
    <2>3. /\ \A k \in DOMAIN v : k # j => v[k].launch = u.targets[k].launch
          /\ v[j].launch = L
          /\ \A k \in DOMAIN v : "launch" \in DOMAIN v[k]
      BY <1>a, <2>1, <2>1a
    <2>4. /\ WorldR(SetU(w1, "targets", v), b) /\ SetU(w1, "targets", v).d.active
          /\ SetU(w1, "targets", v).d.cont = w.d.cont
          /\ U(SetU(w1, "targets", v)) = [U(w1) EXCEPT !.targets = v]
      BY <1>1, <1>a, <1>b, <2>1, <2>2, <2>3, SetUTargetsRelaunchR
    <2>5. WorldR(w2, b) /\ WorldR(Stop(w2, L), b) /\ WorldR(SetU(w2, "tleft", u.tleft \ {j}), b)
      BY <2>4, SetUR, StopR DEF UFields, SeqUFields, TrackedU
    <2> HIDE DEF w1, w2, v
    <2> QED
      BY <1>0, <1>2, <2>5, ProgressR, SettleR DEF TargetRelaunched, w1, w2, v, L
  <1>3. CASE outcome.k # "started"
    <2>1. WorldR(RollBack(FailsUntrusted(w1), 0), b)
      <3>1. {"phase", "form", "program"} \subseteq UFields \ {"untrusted"}
        BY DEF UFields
      <3> QED
        BY <1>1, <1>a, <1>b, <3>1, FailsUntrustedR, RollBackR DEF U
    <2> QED
      BY <1>0, <1>1, <1>3, <2>1, ProgressR, SettleR DEF TargetRelaunched
  <1> QED
    BY <1>2, <1>3

LEMMA RelaunchedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW previous, NEW outcome,
         w.d.active => U(w).form # "generation",
         outcome.k = "started" => /\ previous \in DOMAIN Relaunch /\ outcome.launch = Relaunch[previous]
                                  /\ outcome.launch \notin NL(U(w)) \cup TL(U(w))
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
      BY <1>b, WorldFactsR DEF GenOn, GenForm, U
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
        \* The node record has a launch field, which the relaunch replaces at `i` alone.
        <4>0. {"gen", "launch"} \subseteq DOMAIN u.nodes[k]
          BY <3>2 DEF WorldR, RollD, KindsOK, U
        <4>1. u.nodes[k].launch \in Launches /\ Info[u.nodes[k].launch].kind # "target"
          BY <3>2 DEF WorldR, RollD, KindsOK, U
        <4>2. outcome.launch \in Launches /\ Info[outcome.launch].kind = "relaunch"
          BY <2>1, KindAssumption
        <4>3. nodes[k].launch = IF k = i THEN outcome.launch ELSE u.nodes[k].launch
          BY <3>2, <4>0
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>3a. \A k \in DOMAIN nodes : {"gen", "launch"} \subseteq DOMAIN nodes[k]
        BY <3>2 DEF WorldR, RollD, KindsOK, U
      \* No target is at a serving engine's launch, before the relaunch (`KindsOK`) or after it:
      \* the engine started again is at a launch no target is at.
      <3>3c. \A k \in DOMAIN nodes : \A j \in DOMAIN u.targets : nodes[k].launch # u.targets[j].launch
        <4> SUFFICES ASSUME NEW k \in DOMAIN nodes, NEW j \in DOMAIN u.targets
                     PROVE  nodes[k].launch # u.targets[j].launch
          OBVIOUS
        <4>0. {"gen", "launch"} \subseteq DOMAIN u.nodes[k]
          BY <3>2 DEF WorldR, RollD, KindsOK, U
        <4>1. \A m \in DOMAIN u.nodes : u.nodes[m].launch # u.targets[j].launch
          BY DEF WorldR, RollD, KindsOK, U
        <4>2. outcome.launch \notin TL(u)
          BY <2>1
        <4>3. nodes[k].launch = IF k = i THEN outcome.launch ELSE u.nodes[k].launch
          BY <3>2, <4>0
        <4> QED
          BY <3>2, <4>1, <4>2, <4>3 DEF TL
      \* So `Proven` reads every target by no serving engine's index, before and after: what the
      \* rollback's claims await of the targets stays.
      <3>3b. EpochOn(w.d) /\ w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback" /\ w.d.cont.ticket = 0 =>
               Unproven([U(w) EXCEPT !.nodes = nodes], w.d.cont.stopped) \subseteq w.d.cont.awaiting
        <4> SUFFICES ASSUME EpochOn(w.d), w.d.cont.k = "claims", w.d.cont.finish.k = "rollback",
                            w.d.cont.ticket = 0
                     PROVE  Unproven([U(w) EXCEPT !.nodes = nodes], w.d.cont.stopped) \subseteq w.d.cont.awaiting
          OBVIOUS
        <4>1. w.d.cont.stopped = Leaving(u) /\ Unproven(u, w.d.cont.stopped) \subseteq w.d.cont.awaiting
          BY DEF WorldR, RollD, DeadOK, EpochOn, U
        <4>2. /\ [u EXCEPT !.nodes = nodes].nodes = nodes /\ [u EXCEPT !.nodes = nodes].form = u.form
              /\ [u EXCEPT !.nodes = nodes].targets = u.targets /\ [u EXCEPT !.nodes = nodes].texited = u.texited
          BY WorldFactsR DEF UFields
        <4>3. \A l \in TL(u) : /\ FirstIndex(nodes, LAMBDA n : n.launch = l) = 0
                               /\ FirstIndex(u.nodes, LAMBDA n : n.launch = l) = 0
          <5> SUFFICES ASSUME NEW l \in TL(u)
                       PROVE  /\ FirstIndex(nodes, LAMBDA n : n.launch = l) = 0
                              /\ FirstIndex(u.nodes, LAMBDA n : n.launch = l) = 0
            OBVIOUS
          <5>1. PICK j \in DOMAIN u.targets : u.targets[j].launch = l
            BY DEF TL
          <5>2. /\ \A k \in DOMAIN nodes : nodes[k].launch # l
                /\ \A k \in DOMAIN u.nodes : u.nodes[k].launch # l
            BY <3>3c, <5>1 DEF WorldR, RollD, KindsOK, U
          <5> HIDE DEF nodes
          <5> QED
            BY <5>2, FirstIndexNone
        <4>4. \A l \in TL(u) : Proven([u EXCEPT !.nodes = nodes], l) = Proven(u, l)
          BY <4>2, <4>3 DEF Proven
        <4> QED
          BY <4>1, <4>4 DEF Unproven, U
      \* The nodes replaced, then the restart no longer due: neither changes the form.
      <3>4a. "relaunchDue" \in UFields \ (SeqUFields \cup TrackedU) /\ "form" \in UFields \ {"nodes"}
        BY DEF UFields, SeqUFields, TrackedU
      <3>4b. /\ WorldR(SetU(w, "nodes", nodes), b) /\ SetU(w, "nodes", nodes).d.active
             /\ U(SetU(w, "nodes", nodes)).form = u.form
        <4>0. \A k \in DOMAIN nodes : /\ nodes[k].launch \in Launches /\ Info[nodes[k].launch].kind # "target"
                                     /\ {"gen", "launch"} \subseteq DOMAIN nodes[k]
          BY <3>3, <3>3a
        <4> HIDE DEF nodes
        <4>1. /\ WorldR(SetU(w, "nodes", nodes), b) /\ SetU(w, "nodes", nodes).d.active = w.d.active
              /\ \A g \in UFields \ {"nodes"} : U(SetU(w, "nodes", nodes))[g] = U(w)[g]
          BY <2>0, <3>2, <3>3b, <3>3c, <4>0, SetUNodesRelaunchR
        <4> QED
          BY <1>b, <3>4a, <4>1
      <3>4c. WorldR(w1, b) /\ w1.d.active /\ U(w1).form = u.form
        <4> HIDE DEF nodes
        <4> QED
          BY <3>4a, <3>4b, SetUR
      <3>4. WorldR(w1, b) /\ ~GenOn(w1.d) /\ w1.d.active
        <4> HIDE DEF w1
        <4> QED
          BY <2>0, <3>4c DEF GenOn, U
      <3>5. WorldR(Settle(Progress(PreviousServes(w1, i))), b)
        BY <3>4, PreviousServesR, ProgressR, SettleR
      <3> HIDE DEF w1, nodes
      <3> QED
        BY <1>b, <2>1, <3>5 DEF Relaunched, w1, nodes, i, PL
    <2>2. CASE outcome.k # "started"
      <3>0. "relaunchDue" \in UFields \ (SeqUFields \cup TrackedU)
        BY DEF UFields, SeqUFields, TrackedU
      <3>a. /\ WorldR(SetU(w, "relaunchDue", u.relaunchDue \ {i}), b)
            /\ U(SetU(w, "relaunchDue", u.relaunchDue \ {i})).form = u.form
            /\ SetU(w, "relaunchDue", u.relaunchDue \ {i}).d.active = w.d.active
        BY <3>0, SetUR
      <3>b. ~GenOn(SetU(w, "relaunchDue", u.relaunchDue \ {i}).d)
        BY <2>0, <3>a DEF GenOn, U
      <3> DEFINE x1 == SetU(SetU(w, "relaunchDue", u.relaunchDue \ {i}), "acked", u.acked \cup {i})
                 kept == ~u.incorrect /\ ServeOn(u, outcome.beside)
                 x2 == IF kept
                       THEN SetRec(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), u.te, "status", "serving")
                       ELSE x1
      <3>1. /\ WorldR(x1, b)
            /\ U(x1).tstaying = u.tstaying /\ U(x1).tdraining = u.tdraining /\ U(x1).phase = u.phase
            /\ U(x1).targets = u.targets
        <4>1. {"tstaying", "tdraining", "phase", "targets"} \subseteq UFields \ {"acked", "relaunchDue"}
          BY DEF UFields
        <4>2. /\ U(SetU(w, "relaunchDue", u.relaunchDue \ {i})).targets = u.targets
              /\ \A g \in UFields \ {"relaunchDue"} : U(SetU(w, "relaunchDue", u.relaunchDue \ {i}))[g] = u[g]
          BY <3>0, SetUR
        <4>3. /\ WorldR(x1, b)
              /\ \A g \in UFields \ {"acked"} : U(x1)[g] = U(SetU(w, "relaunchDue", u.relaunchDue \ {i}))[g]
          BY <3>a, <3>b, SetUAckedR
        <4> QED
          BY <4>1, <4>2, <4>3
      \* The targets kept serving the replica are targets that do not drain yet (`ServeOn`) and the
      \* update switches back: the targets the rollback stops are fewer.
      <3>2. kept => WorldR(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), b)
        <4> SUFFICES ASSUME kept PROVE WorldR(SetU(x1, "tstaying", u.tstaying \cup outcome.beside), b)
          OBVIOUS
        <4>1. DOMAIN U(x1).targets # {}
          BY <3>1 DEF ServeOn
        <4> QED
          BY <1>b, <3>1, <4>1, SetUTstayingR DEF ServeOn
      <3>3. WorldR(x2, b)
        BY <3>1, <3>2, SetRecR
      <3> HIDE DEF x1, x2, kept
      <3> QED
        BY <1>b, <2>2, <3>3, ProgressR, SettleR DEF Relaunched, i, PL, x1, x2, kept
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>t, <1>a, <1>b

LEMMA RevocationDoneR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW outcome, outcome.k = "done" => Dead(launch)
  PROVE  WorldR(RevocationDone(w, launch, outcome), b)
  <1>0. EpochOn(w.d) => \A l \in U(w).texited : Dead(l)
    BY DEF WorldR, RollD, DeadOK, U
  <1>1. outcome.k = "done" => WorldR(SetU(w, "texited", U(w).texited \cup {launch}), b)
    BY <1>0, SetUTexitedR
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
  \* Taking the end drops its ticket from those awaited, a daemon field no fact reads.
  <1>1. WorldR(w0, b) /\ w0.out = << >> /\ w0.d.active = b.active /\ U(w0) = b.u
    <2>1. DOMAIN w = {"d", "out"} /\ DOMAIN w.d = DFields
      BY WorldFactsR
    <2>2. "asked" \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}
      BY DEF DFields
    <2>3. WorldR([w EXCEPT !.d["asked"] = w.d.asked \ {t}], b)
      BY <2>2, DFieldR
    <2>4. /\ [w EXCEPT !.d.asked = @ \ {t}] = [w EXCEPT !.d["asked"] = w.d.asked \ {t}]
          /\ [w EXCEPT !.d.asked = @ \ {t}].out = w.out
          /\ [w EXCEPT !.d.asked = @ \ {t}].d.active = w.d.active
          /\ [w EXCEPT !.d.asked = @ \ {t}].d.u = w.d.u
      BY <2>1 DEF DFields
    <2> QED
      BY <2>3, <2>4 DEF U
  <1>2. e.k = "command" => WorldR(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))), b)
    <2> SUFFICES ASSUME e.k = "command" PROVE WorldR(Settle(Progress(Undelivered(w0, e.host, e.launch, e.n))), b)
      OBVIOUS
    <2>1. e.n \in {0, U(w0).n} /\ GenOn(w0.d) /\ U(w0).phase \in {"switching", "trial"} /\ ~U(w0).back =>
            Safe(e.launch) /\ \A k \in 1..Len(w0.out) : w0.out[k].k = "switch" => w0.out[k].to # e.launch
      BY <1>1, IsSeqEmpty DEF DoneFactR, GenOn, GenForm, U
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
          /\ (o.k = "started" => /\ e.launch \in DOMAIN Relaunch /\ o.launch = Relaunch[e.launch]
                                /\ o.launch \notin NL(U(w0)) \cup TL(U(w0)))
      BY <1>1 DEF DoneFactR
    <2> QED
      BY <1>1, <2>1, RelaunchedR
  <1> HIDE DEF w0
  \* The end of a copy, spawn or claim is taken in the base's update.
  <1>6. WorldR(Reply(w0, t, e, o), b)
    BY <1>1, ReplyR
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, RecoveryRestartDoneR, RecoveryPublishedR,
       RetentionKeptR, RetentionStoppedR, ProgramDoneR, SanitizerHeldDoneR, RetirementClaimedR
    DEF HandleDone, w0, DoneKinds

LEMMA CommitUpdateR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(CommitUpdate(w), b)
  <1>1. U(w).phase = "trial" => w.d.cont.k = "none"
    BY DEF WorldR, RollD, BaseOK, KindsOK, GensOK, DueOK, PhaseOK, SafeOK, DeadOK, CommitOK, U
  <1>2. w.d.active /\ U(w).phase = "trial" => WorldR(Settle(CommitTrial(w)), b)
    BY <1>1, CommitTrialR, SettleR
  <1> QED
    BY <1>2, SetUR DEF CommitUpdate, UFields, SeqUFields, TrackedU

LEMMA RollbackUpdateR ==
  ASSUME NEW b, NEW w, WorldR(w, b)
  PROVE  WorldR(RollbackUpdate(w), b)
  BY SetUR, AbandonR, RollBackR, SettleR DEF RollbackUpdate, UFields, SeqUFields, TrackedU

LEMMA SteerUpdateR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW input
  PROVE  WorldR(SteerUpdate(w, input), b)
  <1> DEFINE u == U(w)
             share == IF u.draining THEN u.share ELSE input.share
             w1 == SetU(SetU(w, "recompute", input.recompute), "share", share)
             w2 == IF share # u.share /\ u.tserving # {} THEN Route(w1, u.te, share) ELSE w1
  <1>1. WorldR(w1, b)
    BY SetUR DEF UFields, SeqUFields, TrackedU
  <1>2. WorldR(w2, b)
    BY <1>1, RouteR
  <1> HIDE DEF w1, w2, share
  <1> QED
    BY <1>2, ProgressR, SettleR DEF SteerUpdate, w1, w2, share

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
                            !.d.unavailable = @ \cup input.unavailable,
                            !.d.retire = @ \cup input.retire, !.d.held = @ \cup input.held], x)
      <3>1. WorldOK([w EXCEPT !.d.recs = [y \in DOMAIN @ \cup DOMAIN input.recs |->
                                            IF y \in DOMAIN input.recs THEN input.recs[y] ELSE @[y]],
                              !.d.unavailable = @ \cup input.unavailable,
                              !.d.retire = @ \cup input.retire, !.d.held = @ \cup input.held])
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
      <3>1. WorldOK([w EXCEPT !.d.trial = TRUE])
        BY IsSeqEmpty DEF WorldOK, DaemonOK, DFields
      <3> QED
        BY <1>1, <3>1, FrameR DEF U, DaemonOK, DFields
    <2> QED
      BY <1>0, <1>1, <1>9, <2>1 DEF Act, RevisionInputs
  <1>10. CASE input.k = "done"
    <2>1. WorldR([w EXCEPT !.d.refusals = @ + 1], x)
      <3>1. WorldOK([w EXCEPT !.d.refusals = @ + 1])
        BY IsSeqEmpty DEF WorldOK, DaemonOK, DFields
      <3> QED
        BY <1>1, <3>1, FrameR DEF U, DaemonOK, DFields
    <2>2. WorldR(HandleDone(w, input), x)
      BY <1>1, <1>10, HandleDoneR DEF InputOK, InputFactR
    <2> QED
      BY <1>0, <1>10, <2>1, <2>2 DEF Act, RevisionInputs
  <1>11. CASE input.k = "promote"
    BY <1>0, <1>1, <1>11, PromoteCmdR, ProgramAskR DEF Act, RevisionInputs
  <1>13. CASE input.k = "retain"
    BY <1>0, <1>1, <1>13, RetainR DEF Act, RevisionInputs, InputOK
  <1>16. CASE input.k = "retire"
    BY <1>0, <1>1, <1>16, RetireQueuedR DEF Act, RevisionInputs
  <1>14. CASE input.k \in RevisionInputs
    <2>1. DaemonOK(RevisionStep(x, input))
      BY <1>14, RevisionStepOK
    <2>2. WorldR([w EXCEPT !.d = RevisionStep(x, input)], x)
      <3>1. WorldOK([w EXCEPT !.d = RevisionStep(x, input)])
        BY <2>1, IsSeqEmpty DEF WorldOK
      \* A revision input changes the revisions alone: the update, the continuation, the ends and
      \* the ticket stay.
      <3>2. /\ RevisionStep(x, input).u = x.u /\ RevisionStep(x, input).cont = x.cont
            /\ RevisionStep(x, input).active = x.active /\ RevisionStep(x, input).ended = x.ended
            /\ RevisionStep(x, input).ticket = x.ticket
        BY <1>14, RevisionFrameR
      <3>3. /\ [w EXCEPT !.d = RevisionStep(x, input)].d = RevisionStep(x, input)
            /\ [w EXCEPT !.d = RevisionStep(x, input)].out = w.out /\ w.d = x
        OBVIOUS
      <3>4. U([w EXCEPT !.d = RevisionStep(x, input)]) = U(w)
        BY <3>2, <3>3 DEF U
      <3> QED
        BY <1>1, <3>1, <3>2, <3>3, <3>4, FrameR
    <2>3. input.k \notin {"adopt", "apply", "advance", "commit", "steer", "rollback", "threshold", "begin_trial",
                          "done", "promote", "retain", "retire"}
      BY <1>14 DEF RevisionInputs
    <2>4. Act(x, input) = [[d |-> x, out |-> << >>] EXCEPT !.d = RevisionStep(x, input)]
      BY <1>14, <2>3 DEF Act
    <2> QED
      BY <1>0, <2>2, <2>3, <2>4
  <1>15. CASE input.k = "steer"
    BY <1>0, <1>1, <1>15, SteerUpdateR DEF Act, RevisionInputs
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>13, <1>14, <1>15, <1>16
    DEF InputKinds

=============================================================================
