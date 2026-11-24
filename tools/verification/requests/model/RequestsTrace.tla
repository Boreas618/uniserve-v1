---------------------------- MODULE RequestsTrace ----------------------------
(***************************************************************************)
(* A run of `evoserve-core`'s `Requests` machine checked as one behaviour  *)
(* of `Requests` (`model/Requests.tla`) from its initial state.            *)
(*                                                                         *)
(* Every accepted `Requests::take` maps 1:1 to its `Requests.tla` action   *)
(* and is checked against the recorded full post-state `View`; every       *)
(* `Output::Rejected` maps to `Same` with the corresponding model action   *)
(* disabled. TLC checks `Safety` (Q1, Q3, Q4), `Q2_TokensAppendOnly`, and  *)
(* postcondition `Accepted`.                                               *)
(***************************************************************************)
EXTENDS Requests, RequestsSafety, Sequences, TLC

CONSTANTS
    RunAt(_),   \* the run's i-th action record: [act, check, view, ...args]
    RunLength,  \* number of actions in the trace
    Start       \* initial machine state as `View` states it

VARIABLE k      \* index of the next action in `Run` (1 .. RunLength + 1)

View ==
    [rstate |-> rstate,
     prompt |-> prompt,
     seed |-> seed,
     stopOf |-> stopOf,
     recTokens |-> recTokens,
     recPos |-> recPos,
     durablePos |-> durablePos,
     tokenOrigin |-> tokenOrigin,
     engineAlive |-> engineAlive,
     engineGen |-> engineGen,
     lossCount |-> lossCount,
     mounted |-> mounted,
     ctxCommitted |-> ctxCommitted,
     step |-> step]

TraceInit == Init /\ k = 1 /\ View = Start

Same == UNCHANGED vars

Act(m) ==
    CASE m.act = "Admit" -> Admit(m.q, m.prompt, m.s, m.stop)
      [] m.act = "AdmitRefused" ->
            (IF m.q \notin Requests \/ Len(m.prompt) = 0 \/ Len(m.prompt) # PromptLen[m.q]
             THEN TRUE
             ELSE ~ENABLED Admit(m.q, m.prompt, m.s, m.stop)) /\ Same
      [] m.act = "Mapped" -> Mapped(m.q, m.n)
      [] m.act = "MappedRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Mapped(m.q, m.n)) /\ Same
      [] m.act = "Discard" -> Discard(m.q)
      [] m.act = "DiscardRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Discard(m.q)) /\ Same
      [] m.act = "Forget" -> Forget(m.q)
      [] m.act = "ForgetRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Forget(m.q)) /\ Same
      [] m.act = "Mount" -> Mount(m.q)
      [] m.act = "MountRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Mount(m.q)) /\ Same
      [] m.act = "Launch" -> Launch(m.q, m.cnt)
      [] m.act = "LaunchRefused" ->
            (IF m.q \notin Requests \/ m.cnt <= 0 \/ m.cnt > PromptLen[m.q] + MaxGen
             THEN TRUE
             ELSE ~ENABLED Launch(m.q, m.cnt)) /\ Same
      [] m.act = "RankFinish" -> RankFinish(m.q, m.r)
      [] m.act = "RankFinishRefused" ->
            (IF m.q \notin Requests \/ m.r \notin Ranks THEN TRUE
             ELSE ~ENABLED RankFinish(m.q, m.r)) /\ Same
      [] m.act = "ContextCommit" -> ContextCommit(m.q)
      [] m.act = "ContextCommitRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED ContextCommit(m.q)) /\ Same
      [] m.act = "RecordCommitPosOnly" -> RecordCommitPosOnly(m.q)
      [] m.act = "RecordCommitPosOnlyRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED RecordCommitPosOnly(m.q)) /\ Same
      [] m.act = "RecordCommitToken" -> RecordCommitToken(m.q, m.tok)
      [] m.act = "RecordCommitTokenRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED RecordCommitToken(m.q, m.tok)) /\ Same
      [] m.act = "RecordFinish" -> RecordFinish(m.q)
      [] m.act = "RecordFinishRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED RecordFinish(m.q)) /\ Same
      [] m.act = "Preempt" -> Preempt(m.q)
      [] m.act = "PreemptRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Preempt(m.q)) /\ Same
      [] m.act = "Lose" -> Lose(m.q)
      [] m.act = "LoseRefused" ->
            (IF m.q \notin Requests THEN TRUE ELSE ~ENABLED Lose(m.q)) /\ Same
      [] m.act = "LoseEngine" -> LoseEngine
      [] m.act = "LoseEngineRefused" -> ~ENABLED LoseEngine /\ Same
      [] m.act = "RestartEngine" -> RestartEngine
      [] m.act = "RestartEngineRefused" -> ~ENABLED RestartEngine /\ Same
      [] m.act = "Same" -> Same

TraceNext ==
    /\ k <= RunLength
    /\ Act(RunAt(k))
    /\ RunAt(k).check => View' = RunAt(k).view
    /\ k' = k + 1

TraceSpec == TraceInit /\ [][TraceNext]_<<vars, k>>

Accepted == TLCGet("stats").diameter = RunLength + 1
=============================================================================
