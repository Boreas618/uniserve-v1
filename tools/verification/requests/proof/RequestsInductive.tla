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
    /\ MaxGen \in Nat /\ MaxGen >= 1
    /\ MaxLosses \in Nat
    /\ MaxPreempts \in Nat
    /\ StopChoices \subseteq StopRecs
    /\ NONE \notin Requests
    /\ NONE \notin Seeds
    /\ NONE \notin Tokens

StepInv ==
    \A q \in Requests :
        /\ (mounted[q] => engineAlive /\ rstate[q] = "running")
        /\ (step[q].active =>
                /\ engineAlive
                /\ rstate[q] = "running"
                /\ mounted[q]
                /\ step[q].gen = engineGen
                /\ step[q].req = q
                /\ step[q].count >= 1
                /\ (step[q].ctxDone =>
                        /\ step[q].ranks = Ranks
                        /\ ctxCommitted[q] = recPos[q] + step[q].count
                        /\ ctxCommitted[q] <= durablePos[q]
                        /\ ctxCommitted[q] <= TotalLen(q))
                /\ (~step[q].ctxDone =>
                        /\ ctxCommitted[q] = recPos[q]
                        /\ recPos[q] + step[q].count <= TotalLen(q)))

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
