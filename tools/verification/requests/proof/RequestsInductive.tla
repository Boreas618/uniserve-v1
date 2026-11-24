-------------------------- MODULE RequestsInductive -------------------------
(***************************************************************************)
(* Inductive invariant `IndInv` of Requests (Design: Hazards = {}).        *)
(* Implies Q1, Q3, and Q4 directly; Q2 is proved as an action property on  *)
(* every step of Next.                                                     *)
(***************************************************************************)
EXTENDS RequestsSafety

Design == Hazards = {}

Sizes ==
    /\ Ranks # {}
    /\ PromptLen \in [Requests -> Nat]
    /\ \A q \in Requests : PromptLen[q] >= 1
    /\ MaxGen \in Nat
    /\ MaxBound \in Nat
    /\ MaxInFlight \in Nat /\ MaxInFlight >= 1
    /\ MaxLosses \in Nat
    /\ MaxPreempts \in Nat
    /\ StopChoices \subseteq StopRecs
    /\ \A st \in StopChoices : st.max <= MaxGen
    /\ NONE \notin Requests
    /\ NONE \notin Seeds
    /\ NONE \notin Tokens

\* The steps in flight of a mounted request: at most `MaxInFlight`, launched by the live engine,
\* their context commits a prefix of the queue, each committed one finished by every rank and
\* naming 1 .. bound positions, and the context reaching the record's position plus every
\* committed position the record has not consumed (`spec_step_inv`).
StepInv ==
    \A q \in Requests :
        /\ (mounted[q] => engineAlive /\ rstate[q] = "running")
        /\ (~mounted[q] => steps[q] = <<>>)
        /\ Len(steps[q]) <= MaxInFlight
        /\ (mounted[q] => ctxCommitted[q] = recPos[q] + CommittedSum(steps[q]))
        /\ \A i, j \in 1..Len(steps[q]) : i < j /\ steps[q][j].ctxDone => steps[q][i].ctxDone
        /\ \A i \in 1..Len(steps[q]) :
              /\ steps[q][i].gen = engineGen
              /\ steps[q][i].bound >= 1
              /\ IF steps[q][i].ctxDone
                 THEN /\ steps[q][i].ranks = Ranks
                      /\ steps[q][i].committed \in 1..steps[q][i].bound
                 ELSE steps[q][i].committed = 0

RecordInv ==
    \A q \in Requests :
        /\ (rstate[q] = "new" =>
                /\ prompt[q] = <<>>
                /\ seed[q] = NONE
                /\ stopOf[q] = NoStop
                /\ recTokens[q] = <<>>
                /\ tokenOrigin[q] = <<>>
                /\ recPos[q] = 0
                /\ durablePos[q] = 0)
        /\ (rstate[q] # "new" =>
                /\ Len(prompt[q]) = PromptLen[q]
                /\ seed[q] \in Seeds)

IndInv ==
    /\ TypeOK
    /\ Q1_TokenFromCompletedStep
    /\ Q3_PositionCommitted
    /\ Q4_ResumableAfterLoss
    /\ Q5_RunningMeetsNoStop
    /\ StepInv
    /\ RecordInv
=============================================================================
