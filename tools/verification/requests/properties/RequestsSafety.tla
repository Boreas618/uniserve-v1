--------------------------- MODULE RequestsSafety ---------------------------
(***************************************************************************)
(* Safety properties Q1 to Q5 of Requests.                                 *)
(*                                                                         *)
(* - Q1: every token in a request's record came from a step launched by    *)
(*   the scheduler for that request that completed on every rank.          *)
(* - Q2: tokens in a request's record are only ever appended at the end.   *)
(* - Q3: the position the record says the request reached is committed in  *)
(*   its context and durable blocks.                                       *)
(* - Q4: after engine loss, every running request's record is a valid      *)
(*   continuation record from which a replacement engine can resume.       *)
(* - Q5: a record ends exactly once, by a stop fact, by `Discard`, or by   *)
(*   its final step: a running record holds no committed token that meets  *)
(*   a stop fact, an ended record never runs again, and only an ended      *)
(*   record is forgotten.                                                  *)
(***************************************************************************)
EXTENDS Requests

TypeOK ==
    /\ rstate \in [Requests -> ReqStates]
    /\ prompt \in [Requests -> Seq(Tokens)]
    /\ seed \in [Requests -> Seeds \cup {NONE}]
    /\ stopOf \in [Requests -> StopRecs]
    /\ recTokens \in [Requests -> Seq(Tokens)]
    /\ recPos \in [Requests -> Nat]
    /\ durablePos \in [Requests -> Nat]
    /\ tokenOrigin \in [Requests -> Seq(OriginRecs)]
    /\ engineAlive \in BOOLEAN
    /\ engineGen \in Nat
    /\ lossCount \in Nat
    /\ mounted \in [Requests -> BOOLEAN]
    /\ ctxCommitted \in [Requests -> Nat]
    /\ steps \in [Requests -> Seq(StepRecs)]
    /\ preempts \in Nat

\* Q1: Every token in recTokens[q] came from a step launched for q with all Ranks done.
Q1_TokenFromCompletedStep ==
    \A q \in Requests :
        /\ Len(tokenOrigin[q]) = Len(recTokens[q])
        /\ \A i \in 1..Len(tokenOrigin[q]) :
               /\ tokenOrigin[q][i].fromLaunch
               /\ tokenOrigin[q][i].req = q
               /\ tokenOrigin[q][i].ranks = Ranks

\* Q2 (action property): while a record exists, recTokens[q] grows only by appending at the end.
AppendOnlyAction ==
    \A q \in Requests :
        rstate[q] # "new" /\ rstate'[q] # "new" =>
            /\ Len(recTokens[q]) <= Len(recTokens'[q])
            /\ \A i \in 1..Len(recTokens[q]) : recTokens'[q][i] = recTokens[q][i]

Q2_TokensAppendOnly == [][AppendOnlyAction]_vars

\* Q3: The record's position is committed in its context and durable blocks: a mounted record
\* reaches no further than its context, which reaches no further than the durable blocks, and
\* the record reaches its context exactly unless its oldest step's context commit is pending.
Q3_PositionCommitted ==
    \A q \in Requests :
        rstate[q] # "new" =>
            /\ recPos[q] <= durablePos[q]
            /\ recPos[q] <= TotalLen(q)
            /\ mounted[q] =>
                   /\ recPos[q] <= ctxCommitted[q]
                   /\ ctxCommitted[q] <= durablePos[q]
                   /\ (steps[q] = <<>> \/ ~Head(steps[q]).ctxDone) => recPos[q] = ctxCommitted[q]

\* Q4: Every running request has a complete, consistent continuation record;
\* when the engine is lost, no volatile mount or in-flight step remains attached.
Q4_ResumableAfterLoss ==
    \A q \in Requests :
        rstate[q] = "running" =>
            /\ Len(prompt[q]) = PromptLen[q]
            /\ seed[q] \in Seeds
            /\ recPos[q] <= TotalLen(q)
            /\ recPos[q] <= durablePos[q]
            /\ (~engineAlive => ~mounted[q] /\ steps[q] = <<>>)

\* Q5: a running record holds no committed token that meets a stop fact.
Q5_RunningMeetsNoStop ==
    \A q \in Requests :
        rstate[q] = "running" => \A i \in 1..Len(recTokens[q]) : ~StopAt(stopOf[q], recTokens[q], i)

\* Q5 (action property): an ended record never runs again, and only an ended record leaves.
EndsOnceAction ==
    \A q \in Requests :
        /\ rstate[q] = "done" => rstate'[q] # "running"
        /\ rstate[q] = "running" => rstate'[q] # "new"

Q5_EndsOnce == [][EndsOnceAction]_vars

Safety ==
    /\ Q1_TokenFromCompletedStep
    /\ Q3_PositionCommitted
    /\ Q4_ResumableAfterLoss
    /\ Q5_RunningMeetsNoStop
=============================================================================
