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
(* revoked (`Dead`), and its rollback ends only once every target is; a    *)
(* commit command goes out only once the commit is decided. `RollW` adds   *)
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
EpochOn(x) == x.active /\ x.u.form = "epoch"
TL(u) == {u.targets[j].launch : j \in DOMAIN u.targets}
NL(u) == {u.nodes[i].launch : i \in DOMAIN u.nodes}
Decided(x) == x.active /\ x.u.phase = "committed"
(* The commands that name the update that sends them.                       *)
GenCmd == {"prepare", "switch", "commit", "rollback", "grow"}
CommitSent(out) == \E i \in 1..Len(out) : out[i].k = "commit"
LastEnd(x) == x.ended[Len(x.ended)]
RolledUpdate(x) == x.active /\ x.u.phase = "rolled_back"
(* The continuation of a preparation: its copies, its spawns, or the claims *)
(* of the target epoch.                                                     *)
Preparing(x) == x.cont.k \in {"spawns", "copies"} \/ (x.cont.k = "claims" /\ x.cont.finish.k = "prepare")

(* The facts of one daemon state `x` with the outputs `out` sent so far.    *)
RollD(x, out) ==
    /\ x.ticket \in Nat \ {0}
    /\ IsSeq(x.ended)
    /\ ~x.active => x.cont.k = "none" /\ x.u.phase = "committed"
    /\ GenOn(x) /\ x.u.phase # "committed" => \A i \in DOMAIN x.u.nodes : GenOK(x.u.nodes[i])
    /\ \A i \in DOMAIN x.u.nodes : x.u.nodes[i].launch \in Launches /\ Info[x.u.nodes[i].launch].kind # "target"
    /\ \A i \in DOMAIN x.u.nodes : {"gen", "launch"} \subseteq DOMAIN x.u.nodes[i]
    /\ \A j \in DOMAIN x.u.targets :
          x.u.targets[j].launch \in Launches /\ Info[x.u.targets[j].launch].kind \in {"target", "relaunch"}
    /\ \A j \in x.u.trelaunchDue : j \in DOMAIN x.u.targets /\ x.u.targets[j].launch \in x.u.texited
    \* A target is started again only by an epoch update on trial, and the start ends before its
    \* rollback's claims begin (`ProgressRollback`) or its commit (`ProgressTrial`).
    /\ x.u.trelaunchDue # {} => x.u.form = "epoch" /\ x.u.phase \in {"trial", "switching"}
    /\ \A j \in DOMAIN x.u.launches : x.u.launches[j].launch \in Launches /\ Info[x.u.launches[j].launch].kind = "target"
    /\ x.u.phase = "preparing" => ~x.u.back
    /\ Preparing(x) => x.u.phase \in {"preparing", "abandoned"}
    /\ x.u.phase = "trial" => x.cont.k = "none"
    /\ x.u.program.on => x.u.form = "generation"
    /\ IsSeq(x.u.launches) /\ (x.cont.k = "spawns" => x.cont.next \in DOMAIN x.u.launches)
    /\ x.cont.k = "claims" /\ x.cont.finish.k = "rollback" => EpochOn(x) /\ x.u.back
    /\ GenOn(x) /\ x.u.phase = "switching" /\ x.u.back =>
          \A i \in x.u.acked : i \in DOMAIN x.u.nodes /\ SafeOut(x.u.nodes[i].launch, out)
    /\ GenOn(x) /\ x.u.phase = "rolled_back" => \A i \in DOMAIN x.u.nodes : SafeOut(x.u.nodes[i].launch, out)
    /\ EpochOn(x) => \A l \in x.u.texited : Dead(l)
    /\ EpochOn(x) /\ x.u.phase = "rolled_back" => TL(x.u) \subseteq x.u.texited
    /\ EpochOn(x) /\ x.cont.k = "claims" /\ x.cont.finish.k = "rollback" =>
          /\ x.cont.stopped = TL(x.u)
          /\ x.cont.ticket # 0 => TL(x.u) \subseteq x.u.texited
          /\ x.cont.ticket = 0 => Unproven(x.u, x.cont.stopped) \subseteq x.cont.awaiting
          /\ x.u.trelaunchDue = {}
    /\ x.active /\ CommitSent(out) => Decided(x)

(* What relates a world to the state `b` the input's operators start from: *)
(* the state the input is taken in, or for an apply the state that the      *)
(* update's activation leaves. With no update active nothing ends; a       *)
(* commit sent is of an update that ends committed with this input.         *)
RollRel(w, b) ==
    /\ w.d.active => b.active
    /\ ~b.active => w.d.ended = b.ended
    /\ b.active /\ b.u.phase = "committed" /\ w.d.active => U(w).phase = "committed"
    /\ CommitSent(w.out) /\ ~w.d.active => b.active /\ w.d.ended # << >> /\ LastEnd(w.d)[2] = "committed"
    /\ (\E i \in 1..Len(w.out) : w.out[i].k = "switch") => b.active /\ b.u.phase = "preparing"
    /\ w.d.active /\ U(w).phase = "preparing" => b.u.phase = "preparing"
    /\ b.active /\ w.d.active =>
          /\ U(w).n = b.u.n /\ U(w).form = b.u.form /\ TL(b.u) \subseteq TL(U(w)) \cup U(w).texited
          /\ GenOn(b) => GenOn(w.d)
          /\ b.u.form = "generation" => /\ DOMAIN U(w).nodes = DOMAIN b.u.nodes
                                        /\ \A i \in DOMAIN b.u.nodes : U(w).nodes[i].launch = b.u.nodes[i].launch
    /\ \A i \in 1..Len(w.out) : w.out[i].k = "switch" => w.out[i].to \in NL(b.u)
    /\ \A i \in 1..Len(w.out) : w.out[i].k \in GenCmd => b.active /\ w.out[i].n = b.u.n
    /\ b.active /\ ~w.d.active /\ w.d.ended # << >> /\ LastEnd(w.d) = <<b.u.n, "rolled_back">> =>
          /\ b.u.phase # "committed"
          /\ b.u.form = "epoch" => \A l \in TL(b.u) : Dead(l)
          /\ GenOn(b) => \A i \in DOMAIN b.u.nodes : SafeOut(b.u.nodes[i].launch, w.out)

WorldR(w, b) == WorldOK(w) /\ RollD(w.d, w.out) /\ RollRel(w, b)

TrackedU == {"n", "form", "phase", "back", "acked", "texited", "launches", "trelaunchDue"}

------------------------------------------------------------------------(* The generation commands are named alike everywhere below.               *)
USE DEF GenCmd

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
  <1>1. U(w2).n = U(w).n /\ U(w2).form = U(w).form /\ U(w2).phase = U(w).phase /\ U(w2).back = U(w).back
        /\ U(w2).acked = U(w).acked /\ U(w2).texited = U(w).texited /\ U(w2).launches = U(w).launches
    BY DEF TrackedU
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, U, GenOn, EpochOn, Preparing, TL, NL, Decided

(* What a step's outputs add keeps the facts unless it is a switch or a     *)
(* commit.                                                                  *)
LEMMA OutFrameR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW w2, WorldOK(w2), w2.d = w.d,
         IsSeq(w.out), NEW m, m.k \notin GenCmd, w2.out = Append(w.out, m)
  PROVE  WorldR(w2, b)
  <1>1. Len(w.out) \in Nat
    BY IsSeqLen
  <1>2. /\ Len(w2.out) = Len(w.out) + 1 /\ w2.out[Len(w.out) + 1] = m
        /\ \A i \in 1..Len(w.out) : w2.out[i] = w.out[i]
    BY <1>1, IsSeqAppend
  <1>3. \A l : SafeOut(l, w.out) => SafeOut(l, w2.out)
    BY <1>1, <1>2 DEF SafeOut
  <1>4. \A i \in 1..Len(w2.out) : w2.out[i].k = "switch" => \E j \in 1..Len(w.out) : w.out[j].k = "switch"
    BY <1>1, <1>2
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF WorldR, RollD, RollRel, U, GenCmd, CommitSent

-----------------------------------------------------------------------------
(* The daemon's fields, and the changes that keep the facts.                *)

LEMMA DFieldR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in DFields \ {"u", "cont", "retention", "active", "ended", "ticket"}, NEW v
  PROVE  WorldR([w EXCEPT !.d[f] = v], b) /\ [w EXCEPT !.d[f] = v].d.active = w.d.active
  <1>1. WorldOK([w EXCEPT !.d[f] = v])
    BY DFieldW DEF WorldR, DFields
  <1> QED
    BY <1>1, FrameR DEF WorldR, WorldOK, DFields, U

LEMMA SetUR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in UFields \ (SeqUFields \cup TrackedU), NEW v
  PROVE  WorldR(SetU(w, f, v), b) /\ SetU(w, f, v).d.active = w.d.active
         /\ U(SetU(w, f, v)).nodes = U(w).nodes /\ U(SetU(w, f, v)).targets = U(w).targets
  <1>1. WorldOK(SetU(w, f, v))
    BY SetUW DEF WorldR, UFields, SeqUFields, TrackedU
  <1>2. SetU(w, f, v).d.u = [U(w) EXCEPT ![f] = v] /\ SetU(w, f, v).out = w.out
        /\ SetU(w, f, v).d.active = w.d.active /\ SetU(w, f, v).d.ended = w.d.ended
        /\ SetU(w, f, v).d.ticket = w.d.ticket /\ SetU(w, f, v).d.cont = w.d.cont
    BY DEF SetU, U, WorldR, WorldOK, DaemonOK, DFields
  <1>3. \A g \in TrackedU \cup SeqUFields : [U(w) EXCEPT ![f] = v][g] = U(w)[g]
    BY DEF TrackedU, SeqUFields
  <1> QED
    BY <1>1, <1>2, <1>3, FrameR DEF U, SeqUFields

LEMMA SetRetentionR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW r, RetentionOK(r)
  PROVE  WorldR([w EXCEPT !.d.retention = r], b) /\ [w EXCEPT !.d.retention = r].d.active = w.d.active
  <1>1. WorldOK([w EXCEPT !.d.retention = r])
    BY SetRetentionW DEF WorldR
  <1> QED
    BY <1>1, FrameR DEF WorldR, WorldOK, DFields, U

LEMMA RetentionFieldsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW w2, WorldOK(w2), w2.out = w.out, w2.d.u = w.d.u, w2.d.cont = w.d.cont,
         w2.d.active = w.d.active, w2.d.ended = w.d.ended, w2.d.ticket = w.d.ticket
  PROVE  WorldR(w2, b)
  BY FrameR DEF U

LEMMA SetContR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW c, ContOK(c),
         c.k # "none" => w.d.active,
         c.k \in {"spawns", "copies"} => U(w).phase \in {"preparing", "abandoned"},
         c.k = "claims" /\ c.finish.k = "prepare" => U(w).phase \in {"preparing", "abandoned"},
         U(w).phase = "trial" => c.k = "none",
         c.k = "spawns" => c.next \in DOMAIN U(w).launches,
         c.k = "claims" /\ c.finish.k = "rollback" => EpochOn(w.d) /\ U(w).back,
         EpochOn(w.d) /\ c.k = "claims" /\ c.finish.k = "rollback" =>
            /\ c.stopped = TL(U(w))
            /\ c.ticket # 0 => TL(U(w)) \subseteq U(w).texited
            /\ c.ticket = 0 => Unproven(U(w), c.stopped) \subseteq c.awaiting
            /\ U(w).trelaunchDue = {}
  PROVE  WorldR(SetCont(w, c), b) /\ U(SetCont(w, c)) = U(w) /\ SetCont(w, c).d.active = w.d.active
  <1>1. WorldOK(SetCont(w, c))
    BY SetContW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetCont, U, WorldOK, DaemonOK, DFields, GenOn, EpochOn, Preparing, TL, NL, Decided

LEMMA ContFieldR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW f \in CFields \ {"k", "pending", "finish", "next", "stopped", "ticket", "awaiting"},
         NEW v
  PROVE  WorldR([w EXCEPT !.d.cont[f] = v], b)
  <1>1. WorldOK([w EXCEPT !.d.cont[f] = v])
    BY ContFieldW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, U, WorldOK, DaemonOK, ContOK, DFields, CFields, GenOn, EpochOn, Preparing, TL, NL,
               Decided

LEMMA AwaitingR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v,
         EpochOn(w.d) /\ w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback" /\ w.d.cont.ticket = 0 =>
            Unproven(U(w), w.d.cont.stopped) \subseteq v
  PROVE  WorldR([w EXCEPT !.d.cont.awaiting = v], b) /\ [w EXCEPT !.d.cont.awaiting = v].d.active = w.d.active
         /\ U([w EXCEPT !.d.cont.awaiting = v]) = U(w)
  <1>1. WorldOK([w EXCEPT !.d.cont.awaiting = v])
    BY ContFieldW DEF WorldR, CFields
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, U, WorldOK, DaemonOK, ContOK, DFields, CFields, GenOn, EpochOn, Preparing, TL, NL,
               Decided

LEMMA ContPendingR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v)
  PROVE  WorldR([w EXCEPT !.d.cont.pending = v], b)
  <1>1. WorldOK([w EXCEPT !.d.cont.pending = v])
    BY ContPendingW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, U, WorldOK, DaemonOK, ContOK, DFields, CFields, GenOn, EpochOn, Preparing, TL, NL,
               Decided

-----------------------------------------------------------------------------
(* What the machine sends.                                                  *)

LEMMA SendR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m, m.k \notin GenCmd
  PROVE  WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
  <1>1. WorldOK(Send(w, m)) /\ IsSeq(w.out)
    BY SendW DEF WorldR, WorldOK
  <1> QED
    BY <1>1, OutFrameR DEF Send

LEMMA AskR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW m, m.k \notin GenCmd
  PROVE  WorldR(Ask(w, m), b) /\ U(Ask(w, m)) = U(w) /\ Ask(w, m).d.active = w.d.active
         /\ Ask(w, m).d.cont = w.d.cont
  <1> DEFINE w1 == [w EXCEPT !.d.ticket = @ + 1, !.d.asked = @ \cup {w.d.ticket}]
  <1>1. WorldOK(w1)
    BY DEF WorldR, WorldOK, DaemonOK, DFields
  <1>2. WorldR(w1, b)
    BY <1>1 DEF WorldR, RollD, RollRel, U, WorldOK, DaemonOK, DFields, GenOn, EpochOn, Preparing, TL, NL, Decided
  <1> QED
    BY <1>2, SendR DEF Ask, U

(* A command that names the update: sent while the update is active, so    *)
(* the number it names is the base's.                                       *)
LEMMA TaggedOutR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW m, m.k \in GenCmd \ {"switch", "commit"}, m.n = U(w).n
  PROVE  WorldR(Send(w, m), b) /\ Send(w, m).d = w.d
  <1>1. WorldOK(Send(w, m)) /\ IsSeq(w.out) /\ Len(w.out) \in Nat
    BY SendW, IsSeqLen DEF WorldR, WorldOK
  <1>2. /\ Len(Send(w, m).out) = Len(w.out) + 1 /\ Send(w, m).out[Len(w.out) + 1] = m
        /\ \A i \in 1..Len(w.out) : Send(w, m).out[i] = w.out[i]
        /\ Send(w, m).d = w.d
    BY <1>1, IsSeqAppend DEF Send
  <1>3. \A l : SafeOut(l, w.out) => SafeOut(l, Send(w, m).out)
    BY <1>1, <1>2 DEF SafeOut
  <1>4. b.active /\ U(w).n = b.u.n
    BY DEF WorldR, RollRel
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF WorldR, RollD, RollRel, U, GenCmd, CommitSent, Decided

LEMMA CmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), w.d.active, NEW node, NEW kind, kind \in {"prepare", "rollback", "grow"}
  PROVE  WorldR(Cmd(w, node, kind), b) /\ Cmd(w, node, kind).d = w.d
  <1>1. [k |-> kind, to |-> node.launch, n |-> U(w).n].k \in GenCmd \ {"switch", "commit"}
    BY DEF GenCmd
  <1> QED
    BY <1>1, TaggedOutR DEF Cmd

LEMMA CmdCommitR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, Decided(w.d)
  PROVE  WorldR(Cmd(w, node, "commit"), b) /\ Cmd(w, node, "commit").d = w.d
  <1> DEFINE m == [k |-> "commit", to |-> node.launch, n |-> U(w).n]
  <1>1. WorldOK(Send(w, m)) /\ IsSeq(w.out) /\ Len(w.out) \in Nat
    BY SendW, IsSeqLen DEF WorldR, WorldOK
  <1>2. /\ Len(Send(w, m).out) = Len(w.out) + 1 /\ Send(w, m).out[Len(w.out) + 1] = m
        /\ \A i \in 1..Len(w.out) : Send(w, m).out[i] = w.out[i]
        /\ Send(w, m).d = w.d
    BY <1>1, IsSeqAppend DEF Send
  <1>3. \A l : SafeOut(l, w.out) => SafeOut(l, Send(w, m).out)
    BY <1>1, <1>2 DEF SafeOut
  <1>4. b.active /\ U(w).n = b.u.n
    BY DEF WorldR, RollRel, Decided
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Cmd, WorldR, RollD, RollRel, U, GenCmd, CommitSent, Decided

LEMMA SwitchCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW g, w.d.active,
         b.active /\ b.u.phase = "preparing", node.launch \in NL(b.u),
         ~(GenOn(w.d) /\ U(w).phase = "switching" /\ U(w).back),
         ~(GenOn(w.d) /\ U(w).phase = "rolled_back")
  PROVE  WorldR(SwitchCmd(w, node, g), b) /\ SwitchCmd(w, node, g).d = w.d
  <1> DEFINE m == [k |-> "switch", to |-> node.launch, g |-> g, n |-> U(w).n]
  <1>1. WorldOK(Send(w, m)) /\ IsSeq(w.out) /\ Len(w.out) \in Nat
    BY SendW, IsSeqLen DEF WorldR, WorldOK
  <1>2. /\ Len(Send(w, m).out) = Len(w.out) + 1 /\ Send(w, m).out[Len(w.out) + 1] = m
        /\ \A i \in 1..Len(w.out) : Send(w, m).out[i] = w.out[i]
        /\ Send(w, m).d = w.d
    BY <1>1, IsSeqAppend DEF Send
  <1> QED
    BY <1>1, <1>2 DEF SwitchCmd, WorldR, RollD, RollRel, U, GenCmd, CommitSent

LEMMA PromoteCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW recompute, NEW grow
  PROVE  WorldR(PromoteCmd(w, node, recompute, grow), b) /\ PromoteCmd(w, node, recompute, grow).d = w.d
  BY SendR DEF PromoteCmd, GenCmd

LEMMA DrainCmdR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW node, NEW epoch, NEW shrink
  PROVE  WorldR(DrainCmd(w, node, epoch, shrink), b) /\ DrainCmd(w, node, epoch, shrink).d = w.d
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

LEMMA RefuseRoomR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW launch, NEW r
  PROVE  WorldR(RefuseRoom(w, launch, r), b) /\ RefuseRoom(w, launch, r).d = w.d
  BY SendR DEF RefuseRoom, GenCmd

-----------------------------------------------------------------------------
(* Epoch records, phases, the end of an update.                             *)

LEMMA RecordR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW r
  PROVE  WorldR(Record(w, e, r), b) /\ U(Record(w, e, r)) = U(w) /\ Record(w, e, r).d.active = w.d.active
         /\ Record(w, e, r).d.cont = w.d.cont
  <1>1. WorldOK(Record(w, e, r))
    BY RecordW DEF WorldR
  <1> QED
    BY <1>1, FrameR DEF Record, U, WorldR, WorldOK, DaemonOK, DFields

LEMMA SetRecR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e, NEW f, NEW v
  PROVE  WorldR(SetRec(w, e, f, v), b) /\ U(SetRec(w, e, f, v)) = U(w) /\ SetRec(w, e, f, v).d.active = w.d.active
         /\ SetRec(w, e, f, v).d.cont = w.d.cont
  BY RecordR DEF SetRec

LEMMA RecordOpsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW e
  PROVE  /\ WorldR(Switched(w, e), b) /\ WorldR(CommittedRec(w, e), b) /\ WorldR(RolledBackRec(w, e), b)
         /\ U(Switched(w, e)) = U(w) /\ U(CommittedRec(w, e)) = U(w) /\ U(RolledBackRec(w, e)) = U(w)
         /\ Switched(w, e).d.active = w.d.active /\ CommittedRec(w, e).d.active = w.d.active
         /\ RolledBackRec(w, e).d.active = w.d.active
         /\ Switched(w, e).d.cont = w.d.cont /\ CommittedRec(w, e).d.cont = w.d.cont
         /\ RolledBackRec(w, e).d.cont = w.d.cont
         /\ Switched(w, e).out = w.out /\ CommittedRec(w, e).out = w.out /\ RolledBackRec(w, e).out = w.out
  BY RecordR DEF Switched, CommittedRec, RolledBackRec, Record

LEMMA OnRecordsR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW es, IsSeq(es), NEW op \in {"switched", "committed", "rolled_back"}
  PROVE  WorldR(OnRecords(w, es, op), b) /\ U(OnRecords(w, es, op)) = U(w)
         /\ OnRecords(w, es, op).d.active = w.d.active /\ OnRecords(w, es, op).d.cont = w.d.cont
         /\ OnRecords(w, es, op).out = w.out
  <1> DEFINE Op(x, e) == CASE op = "switched" -> Switched(x, e)
                           [] op = "committed" -> CommittedRec(x, e)
                           [] op = "rolled_back" -> RolledBackRec(x, e)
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
    <2>0. IsSeq(w.d.ended) /\ Len(w.d.ended) \in Nat /\ Hazards = {}
      BY IsSeqLen, Assumptions DEF WorldR, RollD, Design
    <2>1. IsSeq(kept)
      BY <2>0
    <2>2. s.d.active = FALSE /\ s.d.u = NoUpdate /\ s.d.ended = Append(kept, <<u.n, u.phase>>)
          /\ s.out = w.out /\ s.d.ticket = w.d.ticket /\ s.d.cont = w.d.cont
      BY <1>3, <2>0 DEF Settle, KeepEnds, U, WorldR, WorldOK, DaemonOK, DFields
    <2>3. IsSeq(s.d.ended) /\ s.d.ended # << >> /\ LastEnd(s.d) = <<u.n, u.phase>>
      <3>1. IsSeq(Append(kept, <<u.n, u.phase>>)) /\ Len(Append(kept, <<u.n, u.phase>>)) = Len(kept) + 1
            /\ Append(kept, <<u.n, u.phase>>)[Len(kept) + 1] = <<u.n, u.phase>>
        BY <2>1, IsSeqAppend
      <3>2. Len(kept) \in Nat
        BY <2>1, IsSeqLen
      <3> QED
        BY <2>2, <3>1, <3>2 DEF LastEnd
    <2>4. b.active /\ u.n = b.u.n
      BY <1>3 DEF WorldR, RollRel, U
    <2>5. RollD(s.d, s.out)
      BY <1>1, <1>3, <2>2, <2>3 DEF RollD, NoUpdate, GenOn, EpochOn, Preparing, Decided, WorldR
    <2>6. RollRel(s, b)
      <3>1. CommitSent(w.out) => u.phase = "committed"
        BY <1>3 DEF WorldR, RollD, Decided, U
      <3>2. b.active /\ LastEnd(s.d) = <<b.u.n, "rolled_back">> =>
              /\ b.u.form = "epoch" => \A l \in TL(b.u) : Dead(l)
              /\ GenOn(b) => \A i \in DOMAIN b.u.nodes : SafeOut(b.u.nodes[i].launch, s.out)
        <4> SUFFICES ASSUME b.active, LastEnd(s.d) = <<b.u.n, "rolled_back">>
                     PROVE  /\ b.u.form = "epoch" => \A l \in TL(b.u) : Dead(l)
                            /\ GenOn(b) => \A i \in DOMAIN b.u.nodes : SafeOut(b.u.nodes[i].launch, s.out)
          OBVIOUS
        <4>1. u.phase = "rolled_back"
          BY <2>3
        <4>2. u.form = b.u.form /\ TL(b.u) \subseteq TL(u)
              /\ (GenOn(b) => GenOn(w.d) /\ DOMAIN u.nodes = DOMAIN b.u.nodes
                              /\ \A i \in DOMAIN b.u.nodes : u.nodes[i].launch = b.u.nodes[i].launch)
          BY <1>3 DEF WorldR, RollRel
        <4>3. EpochOn(w.d) => TL(u) \subseteq u.texited /\ \A l \in u.texited : Dead(l)
          BY <1>3, <4>1 DEF WorldR, RollD
        <4>4. GenOn(w.d) => \A i \in DOMAIN u.nodes : SafeOut(u.nodes[i].launch, w.out)
          BY <4>1 DEF WorldR, RollD
        <4> QED
          BY <1>3, <2>2, <4>2, <4>3, <4>4 DEF EpochOn, GenOn
      <3> QED
        BY <1>3, <2>2, <2>3, <2>4, <3>1, <3>2 DEF RollRel, U, WorldR
    <2> QED
      BY <1>1, <2>5, <2>6 DEF WorldR
  <1> QED
    BY <1>2, <1>3

(* `Enter` moves an active update's phase; its acknowledgements restart.    *)
LEMMA EnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW phase, phase # "preparing",
         U(w).phase = "committed" => phase = "committed",
         Preparing(w.d) => phase = "abandoned",
         phase = "trial" => w.d.cont.k = "none",
         phase \notin {"trial", "switching"} => U(w).trelaunchDue = {},
         phase = "rolled_back" =>
            /\ GenOn(w.d) => \A i \in DOMAIN U(w).nodes : SafeOut(U(w).nodes[i].launch, w.out)
            /\ EpochOn(w.d) => TL(U(w)) \subseteq U(w).texited
  PROVE  /\ WorldR(Enter(w, phase), b) /\ Enter(w, phase).d.active = w.d.active
         /\ Enter(w, phase).d.cont = w.d.cont /\ U(Enter(w, phase)).nodes = U(w).nodes
         /\ U(Enter(w, phase)).targets = U(w).targets /\ U(Enter(w, phase)).texited = U(w).texited
         /\ U(Enter(w, phase)).back = U(w).back /\ U(Enter(w, phase)).phase = phase
  <1>1. WorldOK(Enter(w, phase))
    BY EnterW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, Enter, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided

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
(* update is launched where a target is.                                    *)
LEMMA ProvenTargets ==
  ASSUME NEW x, NEW out, RollD(x, out), x.u.form = "epoch", Unproven(x.u, TL(x.u)) = {}
  PROVE  TL(x.u) \subseteq x.u.texited
  <1> SUFFICES ASSUME NEW l \in TL(x.u) PROVE l \in x.u.texited
    OBVIOUS
  <1>1. PICK j \in DOMAIN x.u.targets : x.u.targets[j].launch = l
    BY DEF TL
  <1>2. Info[l].kind = "target" /\ \A i \in DOMAIN x.u.nodes : x.u.nodes[i].launch # l
    BY <1>1 DEF RollD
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
  BY DEF WorldR, RollD, U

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
  <1>1. WorldOK(SetU(w, "acked", v))
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided, Unproven, Proven

LEMMA SetUTexitedR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, U(w).texited \subseteq v,
         EpochOn(w.d) => \A l \in v : Dead(l)
  PROVE  /\ WorldR(SetU(w, "texited", v), b) /\ SetU(w, "texited", v).d.active = w.d.active
         /\ SetU(w, "texited", v).d.cont = w.d.cont
         /\ U(SetU(w, "texited", v)) = [U(w) EXCEPT !.texited = v]
  <1>1. WorldOK(SetU(w, "texited", v))
    BY SetUFieldOK DEF WorldR, UFields, SeqUFields
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided, Unproven, Proven

(* The serving engines' generations change; their launches stay.            *)
LEMMA SetUNodesR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).nodes,
         \A i \in DOMAIN v : v[i].launch = U(w).nodes[i].launch,
         GenOn(w.d) /\ U(w).phase # "committed" => \A i \in DOMAIN v : GenOK(v[i])
  PROVE  /\ WorldR(SetU(w, "nodes", v), b) /\ SetU(w, "nodes", v).d.active = w.d.active
         /\ SetU(w, "nodes", v).d.cont = w.d.cont
         /\ U(SetU(w, "nodes", v)) = [U(w) EXCEPT !.nodes = v]
  <1>1. WorldOK(SetU(w, "nodes", v))
    BY SetUSeqW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided, Unproven, Proven, SafeOut

(* A relaunch replaces a serving engine of an update that is not of the     *)
(* generation form.                                                         *)
LEMMA SetUNodesRelaunchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).form # "generation", NEW v, IsSeq(v),
         \A i \in DOMAIN v : v[i].launch \in Launches /\ Info[v[i].launch].kind # "target"
  PROVE  /\ WorldR(SetU(w, "nodes", v), b) /\ SetU(w, "nodes", v).d.active = w.d.active
         /\ SetU(w, "nodes", v).d.cont = w.d.cont
         /\ U(SetU(w, "nodes", v)) = [U(w) EXCEPT !.nodes = v]
  <1>1. WorldOK(SetU(w, "nodes", v))
    BY SetUSeqW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided, Unproven, Proven

LEMMA SetUTargetsSameR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).targets,
         \A j \in DOMAIN v : v[j].launch = U(w).targets[j].launch
  PROVE  /\ WorldR(SetU(w, "targets", v), b) /\ SetU(w, "targets", v).d.active = w.d.active
         /\ SetU(w, "targets", v).d.cont = w.d.cont
         /\ U(SetU(w, "targets", v)) = [U(w) EXCEPT !.targets = v]
  <1>1. WorldOK(SetU(w, "targets", v))
    BY SetUSeqW DEF WorldR
  <1>2. TL(v) = TL(U(w))
    BY DEF TL
  <1> QED
    BY <1>1, <1>2 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
                      NL, Decided, Unproven, Proven

LEMMA SetUTargetsAppendR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW t, t.launch \in Launches, Info[t.launch].kind = "target",
         w.d.cont.k # "claims", U(w).phase # "rolled_back"
  PROVE  /\ WorldR(SetU(w, "targets", Append(U(w).targets, t)), b)
         /\ SetU(w, "targets", Append(U(w).targets, t)).d.active = w.d.active
         /\ SetU(w, "targets", Append(U(w).targets, t)).d.cont = w.d.cont
  <1>1. IsSeq(U(w).targets) /\ Len(U(w).targets) \in Nat
    BY WorldFactsR, IsSeqLen
  <1>2. /\ IsSeq(Append(U(w).targets, t)) /\ Len(Append(U(w).targets, t)) = Len(U(w).targets) + 1
        /\ \A i \in 1..Len(U(w).targets) : Append(U(w).targets, t)[i] = U(w).targets[i]
        /\ Append(U(w).targets, t)[Len(U(w).targets) + 1] = t
        /\ DOMAIN Append(U(w).targets, t) = 1..(Len(U(w).targets) + 1)
    BY <1>1, IsSeqAppend
  <1>3. WorldOK(SetU(w, "targets", Append(U(w).targets, t)))
    BY <1>2, SetUSeqW DEF WorldR
  <1>4. TL(U(w)) \subseteq TL(Append(U(w).targets, t))
        /\ \A j \in DOMAIN Append(U(w).targets, t) :
             Append(U(w).targets, t)[j].launch \in Launches /\ Info[Append(U(w).targets, t)[j].launch].kind = "target"
    BY <1>1, <1>2, WorldFactsR DEF TL, RollD
  <1> QED
    BY <1>3, <1>4 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
                      NL, Decided, Unproven, Proven

(* A target lost on trial is started again at a launch of kind "relaunch"  *)
(* in its place; its earlier launch was proven ended, so the targets the    *)
(* base names stay targets or proven ended.                                 *)
LEMMA SetUTargetsRelaunchR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW j \in DOMAIN U(w).targets, U(w).targets[j].launch \in U(w).texited,
         j \notin U(w).trelaunchDue, U(w).phase # "rolled_back",
         ~(w.d.cont.k = "claims" /\ w.d.cont.finish.k = "rollback"),
         NEW v, IsSeq(v), DOMAIN v = DOMAIN U(w).targets,
         \A k \in DOMAIN v : k # j => v[k].launch = U(w).targets[k].launch,
         v[j].launch \in Launches, Info[v[j].launch].kind = "relaunch"
  PROVE  /\ WorldR(SetU(w, "targets", v), b) /\ SetU(w, "targets", v).d.active = w.d.active
         /\ SetU(w, "targets", v).d.cont = w.d.cont
         /\ U(SetU(w, "targets", v)) = [U(w) EXCEPT !.targets = v]
  <1>1. WorldOK(SetU(w, "targets", v))
    BY SetUSeqW DEF WorldR
  <1>2. TL(U(w)) \subseteq TL(v) \cup U(w).texited
    BY DEF TL
  <1>3. \A k \in U(w).trelaunchDue : k \in DOMAIN v /\ v[k].launch \in U(w).texited
    BY DEF WorldR, RollD
  <1> QED
    BY <1>1, <1>2, <1>3 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn,
                            EpochOn, TL, NL, Decided, Unproven, Proven

LEMMA SetUProgramR ==
  ASSUME NEW b, NEW w, WorldR(w, b), NEW v, ProgramOK(v),
         v.on = U(w).program.on \/ (~v.on /\ U(w).phase = "preparing")
  PROVE  /\ WorldR(SetU(w, "program", v), b) /\ SetU(w, "program", v).d.active = w.d.active
         /\ SetU(w, "program", v).d.cont = w.d.cont
         /\ U(SetU(w, "program", v)) = [U(w) EXCEPT !.program = v]
  <1>1. WorldOK(SetU(w, "program", v))
    BY SetUProgramW DEF WorldR
  <1> QED
    BY <1>1 DEF WorldR, RollD, RollRel, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn, EpochOn, Preparing,
               TL, NL, Decided, Unproven, Proven

(* A generation update goes back: failed, back, switching, nothing acked.   *)
LEMMA BackEnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).phase \notin {"preparing", "abandoned"}
  PROVE  LET w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
         IN /\ WorldR(w1, b) /\ w1.d.active = w.d.active /\ w1.d.cont = w.d.cont /\ w1.out = w.out
            /\ U(w1).nodes = U(w).nodes /\ U(w1).targets = U(w).targets /\ U(w1).acked = {}
            /\ U(w1).phase = "switching" /\ U(w1).back /\ U(w1).form = U(w).form
            /\ U(w1).program = U(w).program /\ U(w1).texited = U(w).texited
  <1> DEFINE w1 == Enter(SetU(SetU(w, "failed", TRUE), "back", TRUE), "switching")
  <1>1. WorldOK(w1)
    BY SetUFieldOK, EnterW DEF WorldR, UFields, SeqUFields
  <1>2. ~Preparing(w.d)
    BY DEF WorldR, RollD
  <1> QED
    BY <1>1, <1>2 DEF WorldR, RollD, RollRel, Enter, SetU, U, WorldOK, DaemonOK, UpdateOK, DFields, UFields, GenOn,
                      EpochOn, TL, NL, Decided, Unproven, Proven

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
          /\ i.outcome.k = "started" =>
                i.effect.launch \in DOMAIN Relaunch /\ i.outcome.launch = Relaunch[i.effect.launch]

(* A program update goes back: its continuation is dropped, it is failed,   *)
(* back and switching.                                                      *)
LEMMA ProgramBackEnterR ==
  ASSUME NEW b, NEW w, WorldR(w, b), U(w).program.on, U(w).phase # "preparing"
  PROVE  LET w1 == Enter(SetU(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "rollbackAsked", FALSE), "back", TRUE),
                         "switching")
         IN /\ WorldR(w1, b) /\ w1.d.active = w.d.active /\ w1.d.cont.k = "none" /\ U(w1).program = U(w).program
            /\ U(w1).phase = "switching" /\ U(w1).back
  <1> DEFINE w1 == Enter(SetU(SetU(SetU(SetCont(w, NoCont), "failed", TRUE), "rollbackAsked", FALSE), "back", TRUE),
                         "switching")
  <1>1. WorldOK(w1)
    BY SetContW, NoContOK, SetUFieldOK, EnterW DEF WorldR, UFields, SeqUFields
  <1> QED
    BY <1>1, ContKinds DEF WorldR, RollD, RollRel, Enter, SetU, SetCont, U, WorldOK, DaemonOK, UpdateOK, DFields,
                          UFields, GenOn, EpochOn, Preparing, TL, NL, Decided, Unproven, Proven

-----------------------------------------------------------------------------
(* What an input brings: an applied update's engines and targets, and the   *)
(* facts of the events and ends the environment gives.                      *)

ApplyFactR(i) ==
    /\ \A j \in DOMAIN i.nodes :
          {"gen", "launch"} \subseteq DOMAIN i.nodes[j] /\ i.nodes[j].gen = 0 /\ i.nodes[j].launch \in Launches /\ Info[i.nodes[j].launch].kind # "target"
    /\ IsSeq(i.launches)
    /\ \A j \in DOMAIN i.launches : i.launches[j].launch \in Launches /\ Info[i.launches[j].launch].kind = "target"

(* The state an input's operators start from: for an apply taken while no  *)
(* update is active, the update it activates.                               *)
ActBase(x, input) ==
    IF input.k = "apply" /\ ~x.active THEN [x EXCEPT !.active = TRUE, !.u = NewUpdate(input, x)] ELSE x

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
  <1>2. RollRel(w, x)
    BY <1>1 DEF RollRel, U, GenOn, TL
  <1> QED
    BY <1>1, <1>2 DEF WorldR

(* An update activated in a state with none active and nothing ended.       *)
LEMMA ActivateR ==
  ASSUME NEW x, DaemonOK(x), RollD(x, << >>), ~x.active, x.cont.k = "none",
         NEW input, input.k = "apply", ApplyOK(input), ApplyFactR(input),
         NEW w1, WorldOK(w1), w1.out = << >>, w1.d.active, w1.d.u = NewUpdate(input, x), w1.d.ended = x.ended,
         w1.d.ticket = x.ticket, w1.d.cont = x.cont
  PROVE  WorldR(w1, ActBase(x, input)) /\ U(w1).phase = "preparing"
  <1> DEFINE u == NewUpdate(input, x)
             b == ActBase(x, input)
  <1>1. /\ u.nodes = input.nodes /\ u.targets = << >> /\ u.launches = input.launches /\ u.phase = "preparing"
        /\ ~u.back /\ u.texited = {} /\ (u.program.on => u.form = "generation")
    BY NoProgramOK DEF NewUpdate, NoUpdate, NoProgram
  <1>2. b = [x EXCEPT !.active = TRUE, !.u = u] /\ b.active /\ b.u = u
    BY DEF ActBase, DaemonOK, DFields
  <1>3. Len(w1.out) = 0 /\ IsSeq(w1.d.ended) /\ ~CommitSent(w1.out)
    BY IsSeqEmpty
  <1>4. RollD(w1.d, w1.out)
    BY <1>1, <1>3 DEF RollD, ApplyFactR, GenOn, EpochOn, Preparing, TL, Decided, CommitSent
  <1>5. RollRel(w1, b)
    BY <1>1, <1>2, <1>3 DEF RollRel, U, GenOn, TL, NL
  <1> QED
    BY <1>4, <1>5 DEF WorldR, U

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
