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
