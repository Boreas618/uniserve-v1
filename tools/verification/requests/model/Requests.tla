------------------------------ MODULE Requests ------------------------------
(***************************************************************************)
(* The design model of EvoServe's Requests machine                         *)
(* (docs/architecture.md, The request interface, Failure handling).        *)
(*                                                                         *)
(* Requests lives in the state-holding daemon: it holds every request's    *)
(* immutable prompt and RNG seed, its append-only committed generated      *)
(* tokens, and the committed position its contexts reached. The engine     *)
(* mounts running requests from these records and the daemon's durable     *)
(* blocks and keeps up to `MaxInFlight` steps of a request in flight, in   *)
(* launch order. A step reserves at most `bound` positions when it is      *)
(* launched; every tensor-parallel rank finishes it; its context commit    *)
(* names how many of them it committed (`1 .. bound`), oldest uncommitted  *)
(* step first; and the record commit consumes the oldest step, advancing   *)
(* the record by its committed positions and appending the tokens they     *)
(* sampled: none while the step stays inside the record, one per position  *)
(* reached at or past its end (several when a step commits drafted         *)
(* positions). Engine loss drops only volatile engine state; every running *)
(* request's record stays resumable by a replacement engine.               *)
(*                                                                         *)
(* A request's stop facts are values the protocol package states when it   *)
(* renders the request (`Stop`): its record ends at the first committed    *)
(* token that meets one, keeping the tokens up to it. A prefix of the      *)
(* record its contexts found cached is committed with no step (`Mapped`);  *)
(* a running request is discarded (`Discard`); an ended record leaves, so  *)
(* its id may be admitted again (`Forget`).                                *)
(*                                                                         *)
(* Each action is one `spec fn` of `core/src/requests/spec.rs`             *)
(* (`spec_admit`, ..., `spec_record_commit_tokens`, `spec_record_stop`,    *)
(* ...). The model counts positions in `Nat`; the implementation's         *)
(* `usize` and `u64` overflow refusals are not modelled.                   *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Requests,   \* request identifiers
    Ranks,      \* tensor-parallel ranks in the worker group (non-empty)
    Tokens,     \* token vocabulary
    Seeds,      \* RNG seeds
    PromptLen,  \* [Requests -> Nat]: prompt length per request (>= 1)
    MaxGen,     \* the most tokens a stop choice lets a request generate (each choice's max <= MaxGen)
    MaxBound,   \* the most positions one launch reserves (a bound of the search)
    MaxInFlight,\* the most steps of one request in flight (`Requests::max_in_flight`, >= 1)
    MaxLosses,  \* bound on engine and step losses (Nat in TLAPS)
    MaxPreempts,\* bound on preemptions (Nat in TLAPS)
    StopChoices,\* the stop facts a request may be admitted with: a set of StopRecs
    Hazards     \* active hazard names ({} for the design)

NONE == "none"
ReqStates == {"new", "running", "done"}

Max2(a, b) == IF a >= b THEN a ELSE b

\* A step in flight (`ActiveStep`): the engine generation that launched it, the positions it
\* reserved, the ranks that finished it, whether its context commit happened, and the positions
\* that commit named (0 before it).
StepRecs ==
    [gen : Nat, bound : Nat, ranks : SUBSET Ranks, ctxDone : BOOLEAN, committed : Nat]

NewStep(g, b) ==
    [gen |-> g, bound |-> b, ranks |-> {}, ctxDone |-> FALSE, committed |-> 0]

MakeOrigin(launched, q, rks) ==
    [fromLaunch |-> launched, req |-> q, ranks |-> rks]

OriginRecs ==
    [fromLaunch : BOOLEAN, req : Requests, ranks : SUBSET Ranks]

\* The positions the first i steps of s committed, for i in 0 .. Len(s).
PrefixSums(s) ==
    LET f[i \in 0..Len(s)] == IF i = 0 THEN 0 ELSE f[i - 1] + s[i].committed
    IN  f

\* The positions the steps of s committed in their contexts and the record has not consumed.
CommittedSum(s) == PrefixSums(s)[Len(s)]

\* Stop facts: the most tokens, the fewest before an end-of-sequence token ends the record, the
\* end-of-sequence tokens, and whether they end nothing.
StopRecs == [max : Nat, min : Nat, eos : SUBSET Tokens, ignore : BOOLEAN]

\* The stop facts of a record that was never admitted or was forgotten.
NoStop == [max |-> 0, min |-> 0, eos |-> {}, ignore |-> TRUE]

\* Whether the n-th generated token (1-based), tok, meets a stop fact of st (`spec_stop_fact`).
StopFact(st, n, tok) ==
    \/ n >= st.max
    \/ (~st.ignore /\ tok \in st.eos /\ n >= st.min)

\* Whether the i-th generated token of toks meets a stop fact of st.
StopAt(st, toks, i) == StopFact(st, i, toks[i])

VARIABLES
    \* Daemon-held durable request records and durable context block watermark.
    rstate,       \* [Requests -> ReqStates]
    prompt,       \* [Requests -> Seq(Tokens)]: immutable prompt tokens
    seed,         \* [Requests -> Seeds \cup {NONE}]: immutable RNG seed
    stopOf,       \* [Requests -> StopRecs]: immutable stop facts
    recTokens,    \* [Requests -> Seq(Tokens)]: committed generated tokens
    recPos,       \* [Requests -> Nat]: position the record says the request reached
    durablePos,   \* [Requests -> Nat]: highest position durably committed in daemon blocks
    tokenOrigin,  \* [Requests -> Seq(OriginRecs)]: provenance of each token in recTokens

    \* Engine-held volatile state (lost on LoseEngine, rebuilt on RestartEngine + Mount).
    engineAlive,  \* BOOLEAN
    engineGen,    \* Nat
    lossCount,    \* Nat
    mounted,      \* [Requests -> BOOLEAN]: whether current engine mounted request q
    ctxCommitted, \* [Requests -> Nat]: committed position in current engine's context
    steps,        \* [Requests -> Seq(StepRecs)]: steps in flight, oldest first
    preempts,     \* Nat: preemptions so far (bounded by MaxPreempts)
    lastEvent     \* STRING: witness tag

daemonVars == <<rstate, prompt, seed, stopOf, recTokens, recPos, durablePos, tokenOrigin>>
engineVars == <<engineAlive, engineGen, lossCount, mounted, ctxCommitted, steps, preempts>>
vars == <<rstate, prompt, seed, stopOf, recTokens, recPos, durablePos, tokenOrigin,
          engineAlive, engineGen, lossCount, mounted, ctxCommitted, steps, preempts, lastEvent>>

\* Total tokens currently in request q's record (prompt + committed generated tokens).
TotalLen(q) == Len(prompt[q]) + Len(recTokens[q])

Init ==
    /\ rstate = [q \in Requests |-> "new"]
    /\ prompt = [q \in Requests |-> <<>>]
    /\ seed = [q \in Requests |-> NONE]
    /\ stopOf = [q \in Requests |-> NoStop]
    /\ recTokens = [q \in Requests |-> <<>>]
    /\ recPos = [q \in Requests |-> 0]
    /\ durablePos = [q \in Requests |-> 0]
    /\ tokenOrigin = [q \in Requests |-> <<>>]
    /\ engineAlive = TRUE
    /\ engineGen = 0
    /\ lossCount = 0
    /\ mounted = [q \in Requests |-> FALSE]
    /\ ctxCommitted = [q \in Requests |-> 0]
    /\ steps = [q \in Requests |-> <<>>]
    /\ preempts = 0
    /\ lastEvent = NONE

(***************************************************************************)
(* Request admission and mounting on the active engine.                    *)
(***************************************************************************)

\* Daemon admits a request with a parsed prompt of length PromptLen[q], an RNG seed, and the stop
\* facts its protocol package stated.
Admit(q, pSeq, s, st) ==
    /\ rstate[q] = "new"
    /\ pSeq \in [1..PromptLen[q] -> Tokens]
    /\ s \in Seeds
    /\ st \in StopChoices
    /\ rstate' = [rstate EXCEPT ![q] = "running"]
    /\ prompt' = [prompt EXCEPT ![q] = pSeq]
    /\ seed' = [seed EXCEPT ![q] = s]
    /\ stopOf' = [stopOf EXCEPT ![q] = st]
    /\ lastEvent' = "Admitted"
    /\ UNCHANGED <<recTokens, recPos, durablePos, tokenOrigin, engineVars>>

\* Live engine mounts a running request from its daemon record and durable blocks.
Mount(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ ~mounted[q]
    /\ steps[q] = <<>>
    /\ mounted' = [mounted EXCEPT ![q] = TRUE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = recPos[q]]
    /\ lastEvent' = IF lossCount > 0 THEN "ResumedAfterLoss"
                     ELSE IF preempts > 0 THEN "Remounted" ELSE "Mounted"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, steps, preempts>>

\* The contexts found the record's first n positions cached: the record reaches them with no
\* step, leaving a position for a step to compute.
Mapped(q, n) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ steps[q] = <<>>
    /\ recPos[q] < n
    /\ n < TotalLen(q)
    /\ recPos' = [recPos EXCEPT ![q] = n]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = n]
    /\ durablePos' = [durablePos EXCEPT ![q] = Max2(@, n)]
    /\ lastEvent' = "Mapped"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, tokenOrigin,
                   engineAlive, engineGen, lossCount, mounted, steps, preempts>>

(***************************************************************************)
(* Step launch, per-rank completion, context commit, and record commit.    *)
(***************************************************************************)

\* Scheduler launches a step of q reserving at most b positions, behind the steps in flight.
Launch(q, b) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ Len(steps[q]) < MaxInFlight
    /\ b \in 1..MaxBound
    /\ steps' = [steps EXCEPT ![q] = Append(@, NewStep(engineGen, b))]
    /\ lastEvent' = "Launched"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Whether q's step i still awaits rank r: its context is not committed and r has not finished it.
AwaitsRank(q, r, i) == ~steps[q][i].ctxDone /\ r \notin steps[q][i].ranks

\* Rank r finishes its work on q's oldest step that awaits it.
RankFinish(q, r) ==
    /\ engineAlive
    /\ mounted[q]
    /\ r \in Ranks
    /\ \E i \in 1..Len(steps[q]) :
          /\ AwaitsRank(q, r, i)
          /\ \A j \in 1..(i - 1) : ~AwaitsRank(q, r, j)
          /\ steps' = [steps EXCEPT ![q][i].ranks = @ \cup {r}]
    /\ lastEvent' = "RankDone"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Engine commits c positions (1 .. bound) of q's oldest uncommitted step to q's context and the
\* daemon's durable blocks once every rank finished it. Hazards: `PartialRankCommit` commits before
\* every rank finished, `CommitOutOfOrder` commits a step behind an uncommitted one.
ContextCommit(q, c) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ \E i \in 1..Len(steps[q]) :
          /\ ~steps[q][i].ctxDone
          /\ (\A j \in 1..(i - 1) : steps[q][j].ctxDone) \/ "CommitOutOfOrder" \in Hazards
          /\ steps[q][i].ranks = Ranks \/ "PartialRankCommit" \in Hazards
          /\ c \in 1..steps[q][i].bound
          /\ steps' = [steps EXCEPT ![q][i].ctxDone = TRUE, ![q][i].committed = c]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = @ + c]
    /\ durablePos' = [durablePos EXCEPT ![q] = Max2(@, ctxCommitted[q] + c)]
    /\ lastEvent' = "CtxCommitted"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                   engineAlive, engineGen, lossCount, mounted, preempts>>

\* q's oldest step may be consumed by the record: its context is committed (or hazard
\* `RecordBeforeContext` takes it before).
RecordReady(q) ==
    /\ steps[q] # <<>>
    /\ (Head(steps[q]).ctxDone \/ "RecordBeforeContext" \in Hazards)

\* The position the record reaches by consuming q's oldest step: its committed positions (its
\* reserved bound when hazard `RecordBeforeContext` takes it before its context commit).
NewRecPos(q) ==
    recPos[q] + IF Head(steps[q]).ctxDone THEN Head(steps[q]).committed ELSE Head(steps[q]).bound

\* The tokens that step sampled: one per position it reached at or past the record's end.
Sampled(q) ==
    IF NewRecPos(q) < TotalLen(q) THEN 0 ELSE NewRecPos(q) - TotalLen(q) + 1

\* Whether token j of toks, appended to q's committed tokens, meets one of q's stop facts.
Meets(q, toks, j) == StopFact(stopOf[q], Len(recTokens[q]) + j, toks[j])

\* The provenance of n tokens sampled by q's oldest step.
Origins(q, n) == [i \in 1..n |-> MakeOrigin(TRUE, q, Head(steps[q]).ranks)]

\* Daemon consumes q's oldest step: the record reaches its committed position and appends toks,
\* the tokens it sampled, none of which meets a stop fact (unless hazard `IgnoreStop`).
RecordCommitTokens(q, toks) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ RecordReady(q)
    /\ toks \in [1..Sampled(q) -> Tokens]
    /\ (\A j \in 1..Len(toks) : ~Meets(q, toks, j)) \/ "IgnoreStop" \in Hazards
    /\ recPos' = [recPos EXCEPT ![q] = NewRecPos(q)]
    /\ recTokens' = [recTokens EXCEPT ![q] = @ \o toks]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = @ \o Origins(q, Len(toks))]
    /\ steps' = [steps EXCEPT ![q] = Tail(@)]
    /\ lastEvent' = IF toks = <<>> THEN "PosCommitted"
                    ELSE IF lossCount > 0 THEN "TokenAfterLoss"
                    ELSE IF preempts > 0 THEN "TokenAfterPreempt"
                    ELSE IF Len(toks) > 1 THEN "SpeculativeCommitted" ELSE "TokenCommitted"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, durablePos,
                   engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Daemon consumes q's oldest step as `RecordCommitTokens` does, but token j of toks is the first
\* that meets a stop fact: the record keeps the tokens up to it, reaches the position before it,
\* and ends; its mount and every step still in flight are dropped.
RecordStop(q, toks, j) ==
    /\ "IgnoreStop" \notin Hazards
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ RecordReady(q)
    /\ toks \in [1..Sampled(q) -> Tokens]
    /\ j \in 1..Len(toks)
    /\ Meets(q, toks, j)
    /\ \A k \in 1..(j - 1) : ~Meets(q, toks, k)
    /\ recPos' = [recPos EXCEPT ![q] = TotalLen(q) + j - 1]
    /\ recTokens' = [recTokens EXCEPT ![q] = @ \o SubSeq(toks, 1, j)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = @ \o Origins(q, j)]
    /\ rstate' = [rstate EXCEPT ![q] = "done"]
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ steps' = [steps EXCEPT ![q] = <<>>]
    /\ lastEvent' = "Stopped"
    /\ UNCHANGED <<prompt, seed, stopOf, durablePos, engineAlive, engineGen, lossCount, preempts>>

\* Daemon consumes q's oldest step, which reached the record's end, and ends the record.
RecordFinish(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ RecordReady(q)
    /\ Len(recTokens[q]) >= 1
    /\ NewRecPos(q) = TotalLen(q)
    /\ recPos' = [recPos EXCEPT ![q] = NewRecPos(q)]
    /\ rstate' = [rstate EXCEPT ![q] = "done"]
    /\ steps' = [steps EXCEPT ![q] = <<>>]
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ lastEvent' = IF lossCount > 0 THEN "DoneAfterLoss" ELSE "RequestDone"
    /\ UNCHANGED <<prompt, seed, stopOf, recTokens, durablePos, tokenOrigin,
                   engineAlive, engineGen, lossCount, preempts>>

\* A running request is discarded: its record ends where it reached, its volatile mount and
\* steps in flight dropped.
Discard(q) ==
    /\ rstate[q] = "running"
    /\ rstate' = [rstate EXCEPT ![q] = "done"]
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ steps' = [steps EXCEPT ![q] = <<>>]
    /\ lastEvent' = "Discarded"
    /\ UNCHANGED <<prompt, seed, stopOf, recTokens, recPos, durablePos, tokenOrigin,
                   engineAlive, engineGen, lossCount, preempts>>

\* An ended record leaves, so its id may be admitted again. Hazard `ForgetRunning` forgets a
\* running record too.
Forget(q) ==
    /\ rstate[q] = "done" \/ ("ForgetRunning" \in Hazards /\ rstate[q] = "running")
    /\ rstate' = [rstate EXCEPT ![q] = "new"]
    /\ prompt' = [prompt EXCEPT ![q] = <<>>]
    /\ seed' = [seed EXCEPT ![q] = NONE]
    /\ stopOf' = [stopOf EXCEPT ![q] = NoStop]
    /\ recTokens' = [recTokens EXCEPT ![q] = <<>>]
    /\ recPos' = [recPos EXCEPT ![q] = 0]
    /\ durablePos' = [durablePos EXCEPT ![q] = 0]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = <<>>]
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ steps' = [steps EXCEPT ![q] = <<>>]
    /\ lastEvent' = "Forgotten"
    /\ UNCHANGED <<engineAlive, engineGen, lossCount, preempts>>

(***************************************************************************)
(* Preemption: the engine gives up a request's contexts and mounts it      *)
(* again later.                                                            *)
(***************************************************************************)

\* A mounted request with no step in flight is preempted: the engine releases the positions its
\* contexts held, so its record reaches no position and its durable blocks hold none it can
\* name; it keeps its prompt, seed, stop facts and committed tokens, and is mounted again later
\* (`Mount`, then `Mapped` to the prefix its contexts find cached). Hazard `PreemptKeepsPos`
\* leaves the record claiming the positions the engine released.
Preempt(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ steps[q] = <<>>
    /\ preempts < MaxPreempts
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ durablePos' = [durablePos EXCEPT ![q] = 0]
    /\ recPos' = IF "PreemptKeepsPos" \in Hazards THEN recPos ELSE [recPos EXCEPT ![q] = 0]
    /\ preempts' = preempts + 1
    /\ lastEvent' = "Preempted"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, tokenOrigin,
                   engineAlive, engineGen, lossCount, steps>>

(***************************************************************************)
(* A lost step: the group computing a request's steps lost them (a rank    *)
(* was lost or a function trapped) while the engine lives on.              *)
(***************************************************************************)

\* Mounted running request q loses its steps in flight: they are dropped and it is unmounted;
\* its record keeps its tokens and the positions it committed, and a live engine mounts it again
\* at them (`Mount`). Counted with the engine's losses (`MaxLosses`). Hazard `LoseDropsBlocks`
\* drops the durable blocks of the positions the record committed.
Lose(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ lossCount < MaxLosses
    /\ lossCount' = lossCount + 1
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ steps' = [steps EXCEPT ![q] = <<>>]
    /\ durablePos' = IF "LoseDropsBlocks" \in Hazards THEN [durablePos EXCEPT ![q] = 0] ELSE durablePos
    /\ lastEvent' = "Lost"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                   engineAlive, engineGen, preempts>>

(***************************************************************************)
(* Engine loss and recovery (Q4).                                          *)
(***************************************************************************)

LoseEngine ==
    /\ engineAlive
    /\ lossCount < MaxLosses
    /\ engineAlive' = FALSE
    /\ lossCount' = lossCount + 1
    /\ mounted' = [q \in Requests |-> FALSE]
    /\ ctxCommitted' = [q \in Requests |-> 0]
    /\ IF "KeepStepOnLoss" \in Hazards
       THEN UNCHANGED steps
       ELSE steps' = [q \in Requests |-> <<>>]
    /\ IF "DropSeedOnLoss" \in Hazards /\ \E q \in Requests : rstate[q] = "running"
       THEN \E q \in Requests :
              /\ rstate[q] = "running"
              /\ seed' = [seed EXCEPT ![q] = NONE]
              /\ UNCHANGED <<rstate, prompt, stopOf, recTokens, recPos, durablePos, tokenOrigin>>
       ELSE IF "DropBlocksOnLoss" \in Hazards /\ \E q \in Requests : rstate[q] = "running" /\ recPos[q] > 0
       THEN \E q \in Requests :
              /\ rstate[q] = "running" /\ recPos[q] > 0
              /\ durablePos' = [durablePos EXCEPT ![q] = 0]
              /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin>>
       ELSE IF "TruncateTokensOnLoss" \in Hazards /\ \E q \in Requests : rstate[q] = "running" /\ Len(recTokens[q]) > 0
       THEN \E q \in Requests :
              /\ rstate[q] = "running" /\ Len(recTokens[q]) > 0
              /\ recTokens' = [recTokens EXCEPT ![q] = <<>>]
              /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = <<>>]
              /\ UNCHANGED <<rstate, prompt, seed, stopOf, recPos, durablePos>>
       ELSE UNCHANGED daemonVars
    /\ lastEvent' = "EngineLost"
    /\ UNCHANGED <<engineGen, preempts>>

RestartEngine ==
    /\ ~engineAlive
    /\ engineAlive' = TRUE
    /\ engineGen' = engineGen + 1
    /\ lastEvent' = "EngineRestarted"
    /\ UNCHANGED <<daemonVars, lossCount, mounted, ctxCommitted, steps, preempts>>

(***************************************************************************)
(* Faulty hazard actions (disabled when Hazards = {}). A hazard token      *)
(* meets no stop fact, so the record it lengthens stays running and the    *)
(* search stays finite.                                                    *)
(***************************************************************************)

\* Hazard `UnlaunchedToken`: appends a token with no launched step.
HazardUnlaunchedToken(q, tok) ==
    /\ "UnlaunchedToken" \in Hazards
    /\ rstate[q] = "running"
    /\ steps[q] = <<>>
    /\ tok \in Tokens
    /\ ~StopFact(stopOf[q], Len(recTokens[q]) + 1, tok)
    /\ recTokens' = [recTokens EXCEPT ![q] = Append(@, tok)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, MakeOrigin(FALSE, q, {}))]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recPos, durablePos, engineVars>>

\* Hazard `WrongRequestToken`: appends a token sampled by another request q2's committed step.
HazardWrongRequestToken(q, q2, tok) ==
    /\ "WrongRequestToken" \in Hazards
    /\ q # q2
    /\ rstate[q] = "running"
    /\ steps[q2] # <<>> /\ Head(steps[q2]).ctxDone
    /\ tok \in Tokens
    /\ ~StopFact(stopOf[q], Len(recTokens[q]) + 1, tok)
    /\ recTokens' = [recTokens EXCEPT ![q] = Append(@, tok)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, MakeOrigin(TRUE, q2, Head(steps[q2]).ranks))]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recPos, durablePos, engineVars>>

\* Hazard `OverwriteToken`: modifies or removes an already-committed token.
HazardOverwriteToken(q) ==
    /\ "OverwriteToken" \in Hazards
    /\ rstate[q] = "running"
    /\ Len(recTokens[q]) > 0
    /\ recTokens' = [recTokens EXCEPT ![q] = SubSeq(@, 1, Len(@) - 1)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = SubSeq(@, 1, Len(@) - 1)]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recPos, durablePos, engineVars>>

Next ==
    \/ \E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
          Admit(q, pSeq, s, st)
    \/ \E q \in Requests : Mount(q)
    \/ \E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n)
    \/ \E q \in Requests : \E b \in 1..MaxBound : Launch(q, b)
    \/ \E q \in Requests, r \in Ranks : RankFinish(q, r)
    \/ \E q \in Requests : \E c \in 1..MaxBound : ContextCommit(q, c)
    \/ \E q \in Requests : \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] :
          RecordCommitTokens(q, toks)
    \/ \E q \in Requests : \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k :
          RecordStop(q, toks, j)
    \/ \E q \in Requests : RecordFinish(q)
    \/ \E q \in Requests : Discard(q)
    \/ \E q \in Requests : Forget(q)
    \/ \E q \in Requests : Preempt(q)
    \/ \E q \in Requests : Lose(q)
    \/ LoseEngine
    \/ RestartEngine
    \/ \E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok)
    \/ \E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok)
    \/ \E q \in Requests : HazardOverwriteToken(q)

\* The quantifier bounds of Next are constant so that TLC names each action with its arguments.
\* They lose no behaviour: a running record holds fewer than MaxGen tokens (Q5: the token that
\* reaches its stop facts' max ends it), so a cached prefix n < TotalLen(q) is at most
\* PromptLen[q] + MaxGen; and a running record reaches no further than one position before its
\* end, so its oldest step samples at most its committed positions, at most MaxBound tokens.
Spec == Init /\ [][Next]_vars
=============================================================================
