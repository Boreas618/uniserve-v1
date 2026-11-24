------------------------------ MODULE Requests ------------------------------
(***************************************************************************)
(* The design model of EvoServe's Requests machine                         *)
(* (docs/architecture.md, The request interface, Failure handling).        *)
(*                                                                         *)
(* Requests lives in the state-holding daemon: it holds every request's    *)
(* immutable prompt and RNG seed, its append-only committed generated      *)
(* tokens, and the committed position its contexts reached. The engine     *)
(* mounts running requests from these records and the daemon's durable     *)
(* blocks, launches steps across all tensor-parallel ranks, commits        *)
(* context positions once every rank finishes, and reports the step's      *)
(* committed position and generated token back to Requests. Engine loss    *)
(* drops only volatile engine state; every running request's record stays  *)
(* resumable by a replacement engine.                                      *)
(*                                                                         *)
(* A request's stop facts are values the protocol package states when it   *)
(* renders the request (`Stop`): its record ends at the first committed    *)
(* token that meets one. A prefix of the record its contexts found cached  *)
(* is committed with no step (`Mapped`); a running request is discarded    *)
(* (`Discard`); an ended record leaves, so its id may be admitted again    *)
(* (`Forget`).                                                             *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Requests,   \* request identifiers
    Ranks,      \* tensor-parallel ranks in the worker group (non-empty)
    Tokens,     \* token vocabulary
    Seeds,      \* RNG seeds
    PromptLen,  \* [Requests -> Nat]: prompt length per request (>= 1)
    MaxGen,     \* bound on generated tokens per request (>= 1)
    MaxLosses,  \* bound on engine losses (Nat in TLAPS)
    MaxPreempts,\* bound on preemptions (Nat in TLAPS)
    StopChoices,\* the stop facts a request may be admitted with: a set of StopRecs
    Hazards     \* active hazard names ({} for the design)

NONE == "none"
ReqStates == {"new", "running", "done"}

Max2(a, b) == IF a >= b THEN a ELSE b

MakeStep(g, q, cnt, rks, done) ==
    [active |-> TRUE, gen |-> g, req |-> q, count |-> cnt, ranks |-> rks, ctxDone |-> done]

NoStep ==
    [active |-> FALSE, gen |-> 0, req |-> NONE, count |-> 0, ranks |-> {}, ctxDone |-> FALSE]

StepRecs ==
    [active : BOOLEAN, gen : Nat, req : Requests \cup {NONE},
     count : Nat, ranks : SUBSET Ranks, ctxDone : BOOLEAN]

MakeOrigin(launched, q, rks) ==
    [fromLaunch |-> launched, req |-> q, ranks |-> rks]

OriginRecs ==
    [fromLaunch : BOOLEAN, req : Requests, ranks : SUBSET Ranks]

\* Stop facts: the most tokens, the fewest before an end-of-sequence token ends the record, the
\* end-of-sequence tokens, and whether they end nothing.
StopRecs == [max : Nat, min : Nat, eos : SUBSET Tokens, ignore : BOOLEAN]

\* The stop facts of a record that was never admitted or was forgotten.
NoStop == [max |-> 0, min |-> 0, eos |-> {}, ignore |-> TRUE]

\* Whether the `i`-th generated token of `toks` meets a stop fact of `st`.
StopAt(st, toks, i) ==
    \/ i >= st.max
    \/ (~st.ignore /\ toks[i] \in st.eos /\ i >= st.min)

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
    step,         \* [Requests -> StepRecs]: in-flight step launched by scheduler
    preempts,     \* Nat: preemptions so far (bounded by MaxPreempts)
    lastEvent     \* STRING: witness tag

daemonVars == <<rstate, prompt, seed, stopOf, recTokens, recPos, durablePos, tokenOrigin>>
engineVars == <<engineAlive, engineGen, lossCount, mounted, ctxCommitted, step, preempts>>
vars == <<rstate, prompt, seed, stopOf, recTokens, recPos, durablePos, tokenOrigin,
          engineAlive, engineGen, lossCount, mounted, ctxCommitted, step, preempts, lastEvent>>

\* Total tokens currently in request q's record (prompt + committed generated tokens).
TotalLen(q) == Len(prompt[q]) + Len(recTokens[q])

\* Tokens waiting to be computed for request q.
Pending(q) == TotalLen(q) - recPos[q]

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
    /\ step = [q \in Requests |-> NoStep]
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
    /\ ~step[q].active
    /\ mounted' = [mounted EXCEPT ![q] = TRUE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = recPos[q]]
    /\ lastEvent' = IF lossCount > 0 THEN "ResumedAfterLoss"
                     ELSE IF preempts > 0 THEN "Remounted" ELSE "Mounted"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, step, preempts>>

\* The contexts found the record's first n positions cached: the record reaches them with no
\* step, leaving a position for a step to compute.
Mapped(q, n) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ ~step[q].active
    /\ recPos[q] < n
    /\ n < TotalLen(q)
    /\ recPos' = [recPos EXCEPT ![q] = n]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = n]
    /\ durablePos' = [durablePos EXCEPT ![q] = Max2(@, n)]
    /\ lastEvent' = "Mapped"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, tokenOrigin,
                   engineAlive, engineGen, lossCount, mounted, step, preempts>>

(***************************************************************************)
(* Step launch, per-rank completion, context commit, and record commit.    *)
(***************************************************************************)

\* Scheduler launches a step of k tokens (1 <= k <= Pending(q)) for mounted request q.
Launch(q, k) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ ~step[q].active
    /\ k \in 1..(PromptLen[q] + MaxGen)
    /\ recPos[q] + k <= TotalLen(q)
    /\ step' = [step EXCEPT ![q] = MakeStep(engineGen, q, k, {}, FALSE)]
    /\ lastEvent' = "Launched"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Rank r completes its work on request q's in-flight step.
RankFinish(q, r) ==
    /\ engineAlive
    /\ mounted[q]
    /\ step[q].active
    /\ ~step[q].ctxDone
    /\ r \in Ranks \ step[q].ranks
    /\ step' = [step EXCEPT ![q].ranks = @ \cup {r}]
    /\ lastEvent' = "RankDone"
    /\ UNCHANGED <<daemonVars, engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Engine commits the step's positions to q's context and daemon's durable blocks
\* once every rank has finished (unless hazard `PartialRankCommit`).
ContextCommit(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ step[q].active
    /\ ~step[q].ctxDone
    /\ (step[q].ranks = Ranks \/ "PartialRankCommit" \in Hazards)
    /\ LET newPos == ctxCommitted[q] + step[q].count IN
       /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = newPos]
       /\ durablePos' = [durablePos EXCEPT ![q] = Max2(@, newPos)]
       /\ step' = [step EXCEPT ![q].ctxDone = TRUE]
       /\ lastEvent' = "CtxCommitted"
       /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                      engineAlive, engineGen, lossCount, mounted, preempts>>

\* Daemon records the committed step's position (prefill chunk without token emission).
RecordCommitPosOnly(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ step[q].active
    /\ (step[q].ctxDone \/ "RecordBeforeContext" \in Hazards)
    /\ LET targetPos == IF step[q].ctxDone THEN ctxCommitted[q] ELSE recPos[q] + step[q].count IN
       /\ targetPos < TotalLen(q)
       /\ recPos' = [recPos EXCEPT ![q] = targetPos]
       /\ step' = [step EXCEPT ![q] = NoStep]
       /\ lastEvent' = "PosCommitted"
       /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, durablePos, tokenOrigin,
                      engineAlive, engineGen, lossCount, mounted, ctxCommitted, preempts>>

\* Daemon records the committed step's position and appends one newly sampled token; a token
\* that meets a stop fact ends the record (unless hazard `IgnoreStop`).
RecordCommitToken(q, tok) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ step[q].active
    /\ (step[q].ctxDone \/ "RecordBeforeContext" \in Hazards)
    /\ tok \in Tokens
    /\ Len(recTokens[q]) < MaxGen
    /\ LET targetPos == IF step[q].ctxDone THEN ctxCommitted[q] ELSE recPos[q] + step[q].count
           orig == MakeOrigin(TRUE, step[q].req, step[q].ranks)
           toks == Append(recTokens[q], tok)
           stops == StopAt(stopOf[q], toks, Len(toks)) /\ "IgnoreStop" \notin Hazards
       IN
       /\ targetPos = TotalLen(q)
       /\ recPos' = [recPos EXCEPT ![q] = targetPos]
       /\ recTokens' = [recTokens EXCEPT ![q] = toks]
       /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, orig)]
       /\ step' = [step EXCEPT ![q] = NoStep]
       /\ rstate' = IF stops THEN [rstate EXCEPT ![q] = "done"] ELSE rstate
       /\ mounted' = IF stops THEN [mounted EXCEPT ![q] = FALSE] ELSE mounted
       /\ ctxCommitted' = IF stops THEN [ctxCommitted EXCEPT ![q] = 0] ELSE ctxCommitted
       /\ lastEvent' = IF stops THEN "Stopped"
                       ELSE IF lossCount > 0 THEN "TokenAfterLoss"
                       ELSE IF preempts > 0 THEN "TokenAfterPreempt" ELSE "TokenCommitted"
       /\ UNCHANGED <<prompt, seed, stopOf, durablePos, engineAlive, engineGen, lossCount, preempts>>

\* Daemon records the final committed step and marks request q done.
RecordFinish(q) ==
    /\ engineAlive
    /\ rstate[q] = "running"
    /\ mounted[q]
    /\ step[q].active
    /\ (step[q].ctxDone \/ "RecordBeforeContext" \in Hazards)
    /\ Len(recTokens[q]) >= 1
    /\ LET targetPos == IF step[q].ctxDone THEN ctxCommitted[q] ELSE recPos[q] + step[q].count IN
       /\ targetPos = TotalLen(q)
       /\ recPos' = [recPos EXCEPT ![q] = targetPos]
       /\ rstate' = [rstate EXCEPT ![q] = "done"]
       /\ step' = [step EXCEPT ![q] = NoStep]
       /\ mounted' = [mounted EXCEPT ![q] = FALSE]
       /\ lastEvent' = IF lossCount > 0 THEN "DoneAfterLoss" ELSE "RequestDone"
       /\ UNCHANGED <<prompt, seed, stopOf, recTokens, durablePos, tokenOrigin,
                      engineAlive, engineGen, lossCount, ctxCommitted, preempts>>

\* A running request is discarded: its record ends where it reached, its volatile mount and
\* steps in flight dropped.
Discard(q) ==
    /\ rstate[q] = "running"
    /\ rstate' = [rstate EXCEPT ![q] = "done"]
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ step' = [step EXCEPT ![q] = NoStep]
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
    /\ step' = [step EXCEPT ![q] = NoStep]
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
    /\ ~step[q].active
    /\ preempts < MaxPreempts
    /\ mounted' = [mounted EXCEPT ![q] = FALSE]
    /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
    /\ durablePos' = [durablePos EXCEPT ![q] = 0]
    /\ recPos' = IF "PreemptKeepsPos" \in Hazards THEN recPos ELSE [recPos EXCEPT ![q] = 0]
    /\ preempts' = preempts + 1
    /\ lastEvent' = "Preempted"
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, tokenOrigin,
                   engineAlive, engineGen, lossCount, step>>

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
    /\ step' = [step EXCEPT ![q] = NoStep]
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
       THEN UNCHANGED step
       ELSE step' = [q \in Requests |-> NoStep]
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
    /\ UNCHANGED <<daemonVars, lossCount, mounted, ctxCommitted, step, preempts>>

(***************************************************************************)
(* Faulty hazard actions (disabled when Hazards = {}).                     *)
(***************************************************************************)

\* Hazard `UnlaunchedToken`: appends a token with no launched step.
HazardUnlaunchedToken(q, tok) ==
    /\ "UnlaunchedToken" \in Hazards
    /\ rstate[q] = "running"
    /\ ~step[q].active
    /\ tok \in Tokens
    /\ Len(recTokens[q]) < MaxGen
    /\ recTokens' = [recTokens EXCEPT ![q] = Append(@, tok)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, MakeOrigin(FALSE, q, {}))]
    /\ lastEvent' = NONE
    /\ UNCHANGED <<rstate, prompt, seed, stopOf, recPos, durablePos, engineVars>>

\* Hazard `WrongRequestToken`: appends a token attributed to another request q2 # q.
HazardWrongRequestToken(q, q2, tok) ==
    /\ "WrongRequestToken" \in Hazards
    /\ q # q2
    /\ rstate[q] = "running"
    /\ step[q2].active /\ step[q2].ctxDone
    /\ tok \in Tokens
    /\ Len(recTokens[q]) < MaxGen
    /\ recTokens' = [recTokens EXCEPT ![q] = Append(@, tok)]
    /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, MakeOrigin(TRUE, q2, step[q2].ranks))]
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
    \/ \E q \in Requests : \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k)
    \/ \E q \in Requests, r \in Ranks : RankFinish(q, r)
    \/ \E q \in Requests : ContextCommit(q)
    \/ \E q \in Requests : RecordCommitPosOnly(q)
    \/ \E q \in Requests, tok \in Tokens : RecordCommitToken(q, tok)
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

Spec == Init /\ [][Next]_vars
=============================================================================
