---------------------------- MODULE ContextsTrace ----------------------------
(***************************************************************************)
(* A run of `hlse-core`'s `Contexts` machine checked as one behaviour  *)
(* of `Contexts` (`model/Contexts.tla`) from its initial state.            *)
(*                                                                         *)
(* Each input the implementation took is the unmodified model action it   *)
(* names, and the state it left is the implementation's executable state:  *)
(* `View` projects the model's state onto exactly what the implementation  *)
(* holds outside its proofs (request phases, records, committed positions, *)
(* groups, cells with the keys of the shared blocks they map, private      *)
(* overwritten values held, steps in flight with their placement, the      *)
(* shared blocks each group knows (tails among them, by their tail keys),  *)
(* the keys the host tier holds, the declaration's version and the counts  *)
(* of faults, moves, preemptions and forgotten slots). TLC tracks the      *)
(* contents the implementation keeps as ghost state itself (`pval`,        *)
(* `lval`, block and tier contents, a step's proposals, `ever`, `pubs`)    *)
(* and checks every invariant and action property of `ContextSafety`       *)
(* along the run.                                                          *)
(*                                                                         *)
(* An input the implementation refused changed nothing, and the model      *)
(* could not take it either, unless the refusal rests on what the model    *)
(* does not carry: a placement answer for another reservation than the     *)
(* one asked (`stale`), or a block identity the pool named twice.          *)
(*                                                                         *)
(* `TraceAccepted` holds when the whole run is a behaviour of the model.   *)
(***************************************************************************)
EXTENDS Contexts, ContextSafety, Sequences, TLC

CONSTANTS
    RunAt(_),    \* the run's i-th input: [act, view, ...its arguments]
    RunLength,   \* the number of inputs in the run
    TraceStart   \* the implementation's state before the run, as `View` states it

VARIABLE k       \* the index of the next input of the run (1 .. RunLength + 1)

\* A step as the implementation holds it: everything but the proposals the
\* device computed over, which it never learns.
StepView(s) ==
    [bound |-> s.bound, placed |-> s.placed, fwd |-> s.fwd, base |-> s.base,
     top |-> s.top, m |-> s.m, out |-> s.out]

\* The implementation's executable state. A free slot holds no record; a
\* shared block is known by its group and key, its content is a proof's.
View ==
    [phase |-> phase,
     rec |-> [r \in Requests |-> IF phase[r] = "free" THEN <<>> ELSE rec[r]],
     n |-> n,
     published |-> published,
     grp |-> grp,
     tab |-> tab,
     live |-> live,
     steps |-> [r \in Requests |-> [j \in 1 .. Len(steps[r]) |-> StepView(steps[r][j])]],
     shared |-> {<<s[1], s[2]>> : s \in shared},
     tier |-> {t[1] : t \in tier},
     ver |-> ver,
     publishing |-> publishing,
     faults |-> faults,
     moves |-> moves,
     preempts |-> preempts,
     forgets |-> forgets]

TraceInit == Init /\ k = 1 /\ View = TraceStart

Same == UNCHANGED vars

(***************************************************************************)
(* What an input states beyond the model's own choice of action.           *)
(***************************************************************************)

\* Whether a step's result of `t` tokens fits the oldest step of `r` that has
\* not run: none when the device's record already reaches past its positions,
\* otherwise the token after every position that stood (one to all of them).
Fits(r, t) ==
    LET s == steps[r][LastRan(r) + 1]
        top == DevN(r) + s.bound
        L == Len(DevRec(r))
    IN IF top < L THEN t = 0 ELSE 1 <= t /\ t <= top + 1 - L

\* The base lists overwritten contexts only, and none for a request of
\* `NoWrite` or while publication is paused; a commit that crosses no boundary
\* takes none of them.
SnapsFit(r, snaps) == snaps \subseteq Overwritten /\ ((r \notin NoWrite /\ publishing) \/ snaps = {})

\* Whether the model could not take the refused input `m`.
Refused(m) ==
    CASE m.input = "Admit" -> ~ENABLED Admit(m.r)
      [] m.input = "Pick" ->
            \/ phase[m.r] # "running"
            \/ Len(steps[m.r]) >= MaxInFlight
            \/ m.bound \notin 1 .. MaxBound
            \/ Upper(m.r) + m.bound > MaxLen
      [] m.input = "Import" -> ~ENABLED Import(m.r, m.through)
      [] m.input = "Placed" -> m.stale \/ ~ENABLED Placed(m.r)
      [] m.input = "Short" -> ~ENABLED Short(m.r)
      [] m.input = "Forward" -> ~ENABLED Forward(m.r) \/ ~Fits(m.r, m.tokens)
      [] m.input = "Commit" -> ~ENABLED Commit(m.r) \/ ~SnapsFit(m.r, m.snaps)
      [] m.input = "Discard" -> ~ENABLED Discard(m.r)
      [] m.input = "Withdraw" -> ~ENABLED Withdraw(m.r)
      [] m.input = "KeepTail" -> ~ENABLED KeepTail(m.r)
      [] m.input = "Preempt" -> ~ENABLED Preempt(m.r)
      [] m.input = "Reclaim" -> ~m.known \/ ~ENABLED Reclaim(m.g, m.key)
      [] m.input = "Learned" -> m.named
      [] m.input = "Fault" -> m.g \notin Groups \/ ~ENABLED Fault(m.g)
      [] m.input = "Replace" -> ~ENABLED Replace(m.ver)
      [] m.input = "SetPublishing" -> ~ENABLED SetPublishing(m.publishing)
      [] m.input = "Move" -> m.g \notin Groups \/ m.g = grp[m.r] \/ ~ENABLED Move(m.r, m.g)
      [] m.input = "Forget" -> ~ENABLED Forget(m.r)
      [] m.input = "Store" -> ~m.known \/ ~ENABLED Store(m.g, m.key)
      [] m.input = "Load" -> m.named \/ ~ENABLED Load(m.g, m.key)
      [] m.input = "Demote" -> ~m.known \/ ~ENABLED Demote(m.g, m.key)
      [] m.input = "TierLearned" -> ~ENABLED TierLearned(m.key)

\* The model action an accepted input takes. `Named` is the pool naming a
\* shared block the layer already knows: the identity is the pool's, so the
\* model's state does not change.
Act(m) ==
    CASE m.act = "Admit" -> Admit(m.r)
      [] m.act = "Pick" -> Pick(m.r)
      [] m.act = "Import" -> Import(m.r, m.through)
      [] m.act = "Placed" -> Placed(m.r)
      [] m.act = "Short" -> Short(m.r)
      [] m.act = "Forward" -> Forward(m.r)
      [] m.act = "Commit" -> Commit(m.r)
      [] m.act = "Discard" -> Discard(m.r)
      [] m.act = "Withdraw" -> Withdraw(m.r)
      [] m.act = "KeepTail" -> KeepTail(m.r)
      [] m.act = "Preempt" -> Preempt(m.r)
      [] m.act = "Reclaim" -> Reclaim(m.g, m.key)
      [] m.act = "Learned" -> Learned(m.g, m.key)
      [] m.act = "Named" -> Found(m.g, m.key) /\ Same
      [] m.act = "Fault" -> Fault(m.g)
      [] m.act = "Replace" -> Replace(m.ver)
      [] m.act = "SetPublishing" -> IF m.publishing = publishing THEN Same ELSE SetPublishing(m.publishing)
      [] m.act = "Move" -> Move(m.r, m.g)
      [] m.act = "Forget" -> Forget(m.r)
      [] m.act = "AddRequest" -> AddRequest(m.r)
      [] m.act = "Store" -> Store(m.g, m.key)
      [] m.act = "Load" -> Load(m.g, m.key)
      [] m.act = "Demote" -> Demote(m.g, m.key)
      [] m.act = "TierLearned" -> TierLearned(m.key)
      [] m.act = "Refused" -> Refused(m) /\ Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

TraceAccepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
