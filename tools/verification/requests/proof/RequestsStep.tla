---------------------------- MODULE RequestsStep ----------------------------
(***************************************************************************)
(* Inductive step of Requests for every action of Next, plus assembly:     *)
(*   THEOREM Invariant   == Spec => []IndInv                               *)
(*   THEOREM Safe        == Spec => []Safety         (Q1, Q3, Q4, Q5)      *)
(*   THEOREM AppendOnly  == Spec => Q2_TokensAppendOnly   (Q2)             *)
(*   THEOREM EndsOnce    == Spec => Q5_EndsOnce           (Q5)             *)
(***************************************************************************)
EXTENDS RequestsProof

USE Assumptions DEF Design

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted,
         Q4_ResumableAfterLoss, Q5_RunningMeetsNoStop, StepInv, RecordInv, TotalLen, vars

LEMMA StepAdmit ==
  ASSUME IndInv, NEW q \in Requests, NEW pSeq \in [1..PromptLen[q] -> Tokens], NEW s \in Seeds,
         NEW st \in StopChoices, Admit(q, pSeq, s, st)
  PROVE  IndInv'
  <1>1. pSeq \in Seq(Tokens) /\ Len(pSeq) = PromptLen[q]
    BY PromptSeqType
  <1>0. st \in StopRecs
    BY DEF Sizes
  <1>2. TypeOK'
    BY <1>0, <1>1 DEF IndInv, TypeOK, Admit, ReqStates, engineVars
  <1>3. Q1_TokenFromCompletedStep'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Admit
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordInv, StepInv, Admit, TotalLen, engineVars
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordInv, StepInv, Admit, TotalLen, engineVars
  <1>6. StepInv'
    BY <1>1 DEF IndInv, TypeOK, StepInv, RecordInv, Admit, TotalLen, engineVars
  <1>7. RecordInv'
    BY <1>1 DEF IndInv, TypeOK, RecordInv, Admit
  <1>8. Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q5_RunningMeetsNoStop, RecordInv, Admit
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepMount ==
  ASSUME IndInv, NEW q \in Requests, Mount(q)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Mount, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Mount, daemonVars
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Mount, daemonVars, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Mount, daemonVars, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Mount, daemonVars, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepMapped ==
  ASSUME IndInv, NEW q \in Requests, NEW n \in 1..(PromptLen[q] + MaxGen), Mapped(q, n)
  PROVE  IndInv'
  <1>1. n \in Nat /\ Max2(durablePos[q], n) \in Nat
        /\ durablePos[q] <= Max2(durablePos[q], n) /\ n <= Max2(durablePos[q], n)
    BY DEF IndInv, TypeOK, Max2
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Mapped
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Mapped
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, Mapped, TotalLen
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Mapped, TotalLen
  <1>6. StepInv'
    BY <1>1 DEF IndInv, TypeOK, StepInv, Mapped, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepLaunch ==
  ASSUME IndInv, NEW q \in Requests, NEW k \in 1..(PromptLen[q] + MaxGen), Launch(q, k)
  PROVE  IndInv'
  <1>1. MakeStep(engineGen, q, k, {}, FALSE) \in StepRecs
    BY DEF IndInv, TypeOK, MakeStep, StepRecs
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Launch, daemonVars
  <1>3. Q1_TokenFromCompletedStep' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q4_ResumableAfterLoss, RecordInv,
           Q5_RunningMeetsNoStop, Launch, daemonVars, TotalLen
  <1>4. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Launch, MakeStep, daemonVars, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, StepInv, Launch, MakeStep, daemonVars, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRankFinish ==
  ASSUME IndInv, NEW q \in Requests, NEW r \in Ranks, RankFinish(q, r)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, RankFinish, StepRecs, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ Q3_PositionCommitted' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted,
           Q4_ResumableAfterLoss, RecordInv, Q5_RunningMeetsNoStop, RankFinish, daemonVars, TotalLen
  <1>3. StepInv'
    BY DEF IndInv, TypeOK, StepInv, StepRecs, RankFinish, daemonVars, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA StepContextCommit ==
  ASSUME IndInv, NEW q \in Requests, ContextCommit(q)
  PROVE  IndInv'
  <1> DEFINE newPos == ctxCommitted[q] + step[q].count
  <1>1. newPos \in Nat /\ Max2(durablePos[q], newPos) \in Nat
        /\ durablePos[q] <= Max2(durablePos[q], newPos)
        /\ newPos <= Max2(durablePos[q], newPos)
    BY DEF IndInv, TypeOK, StepRecs, Max2
  <1>2. ctxCommitted[q] = recPos[q] /\ newPos <= TotalLen(q) /\ step[q].ranks = Ranks
    BY DEF IndInv, TypeOK, StepInv, ContextCommit
  <1>3. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, ContextCommit, StepRecs
  <1>4. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, ContextCommit
  <1>5. Q3_PositionCommitted'
    BY <1>1, <1>2 DEF IndInv, TypeOK, StepRecs, Q3_PositionCommitted, ContextCommit, TotalLen
  <1>6. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, ContextCommit, TotalLen
  <1>7. StepInv'
    BY <1>1, <1>2 DEF IndInv, TypeOK, StepInv, StepRecs, ContextCommit, TotalLen
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepRecordCommitPosOnly ==
  ASSUME IndInv, NEW q \in Requests, RecordCommitPosOnly(q)
  PROVE  IndInv'
  <1>1. step[q].ctxDone /\ ctxCommitted[q] <= durablePos[q] /\ ctxCommitted[q] <= TotalLen(q)
    BY DEF IndInv, StepInv, RecordCommitPosOnly
  <1>2. TypeOK'
    BY DEF IndInv, TypeOK, RecordCommitPosOnly, NoStep, StepRecs
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop,
           RecordCommitPosOnly
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordCommitPosOnly, NoStep, TotalLen
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordCommitPosOnly, NoStep, TotalLen
  <1>6. StepInv'
    BY DEF IndInv, TypeOK, StepInv, RecordCommitPosOnly, NoStep, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepRecordCommitToken ==
  ASSUME IndInv, NEW q \in Requests, NEW tok \in Tokens, RecordCommitToken(q, tok)
  PROVE  IndInv'
  <1> DEFINE orig == MakeOrigin(TRUE, step[q].req, step[q].ranks)
             toks == Append(recTokens[q], tok)
             stops == StopAt(stopOf[q], toks, Len(toks))
  <1>0. stops <=> (StopAt(stopOf[q], toks, Len(toks)) /\ "IgnoreStop" \notin Hazards)
    OBVIOUS
  <1>1. step[q].ctxDone /\ step[q].req = q /\ step[q].ranks = Ranks
        /\ ctxCommitted[q] <= durablePos[q] /\ ctxCommitted[q] = TotalLen(q)
    BY DEF IndInv, StepInv, RecordCommitToken
  <1>2. orig \in OriginRecs
    BY <1>1 DEF IndInv, TypeOK, MakeOrigin, OriginRecs
  <1>3. toks \in Seq(Tokens)
        /\ Len(toks) = Len(recTokens[q]) + 1
        /\ \A i \in 1..Len(recTokens[q]) : toks[i] = recTokens[q][i]
        /\ toks[Len(recTokens[q]) + 1] = tok
    BY AppendTokenProps DEF IndInv, TypeOK
  <1>4. Append(tokenOrigin[q], orig) \in Seq(OriginRecs)
        /\ Len(Append(tokenOrigin[q], orig)) = Len(tokenOrigin[q]) + 1
        /\ \A i \in 1..Len(tokenOrigin[q]) : Append(tokenOrigin[q], orig)[i] = tokenOrigin[q][i]
        /\ Append(tokenOrigin[q], orig)[Len(tokenOrigin[q]) + 1] = orig
    BY <1>2, AppendTokenProps DEF IndInv, TypeOK
  <1>a. /\ rstate[q] = "running"
        /\ recTokens' = [recTokens EXCEPT ![q] = toks]
        /\ tokenOrigin' = [tokenOrigin EXCEPT ![q] = Append(@, orig)]
        /\ recPos' = [recPos EXCEPT ![q] = ctxCommitted[q]]
        /\ step' = [step EXCEPT ![q] = NoStep]
        /\ rstate' = IF stops THEN [rstate EXCEPT ![q] = "done"] ELSE rstate
        /\ mounted' = IF stops THEN [mounted EXCEPT ![q] = FALSE] ELSE mounted
        /\ ctxCommitted' = IF stops THEN [ctxCommitted EXCEPT ![q] = 0] ELSE ctxCommitted
        /\ UNCHANGED <<prompt, seed, stopOf, durablePos, engineAlive, engineGen, lossCount>>
    BY <1>0, <1>1 DEF RecordCommitToken
  <1>5. TypeOK'
    BY <1>3, <1>4, <1>a DEF IndInv, TypeOK, NoStep, StepRecs, ReqStates
  <1>6. Q1_TokenFromCompletedStep'
    <2> SUFFICES ASSUME NEW r \in Requests
                 PROVE  /\ Len(tokenOrigin'[r]) = Len(recTokens'[r])
                        /\ \A i \in 1..Len(tokenOrigin'[r]) :
                               tokenOrigin'[r][i].fromLaunch
                               /\ tokenOrigin'[r][i].req = r
                               /\ tokenOrigin'[r][i].ranks = Ranks
      BY DEF Q1_TokenFromCompletedStep
    <2>1. CASE r = q
      <3>1. Len(tokenOrigin'[q]) = Len(recTokens'[q])
        BY <1>3, <1>4, <1>a, <2>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
      <3>2. ASSUME NEW i \in 1..Len(tokenOrigin'[q])
            PROVE  tokenOrigin'[q][i].fromLaunch /\ tokenOrigin'[q][i].req = q /\ tokenOrigin'[q][i].ranks = Ranks
        <4>1. CASE i \in 1..Len(tokenOrigin[q])
          BY <1>4, <1>a, <4>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
        <4>2. CASE i = Len(tokenOrigin[q]) + 1
          BY <1>1, <1>4, <1>a, <4>2 DEF IndInv, TypeOK, MakeOrigin
        <4> QED
          BY <1>4, <1>a, <4>1, <4>2 DEF IndInv, TypeOK
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>2. CASE r # q
      BY <1>a, <2>2 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep
    <2> QED
      BY <2>1, <2>2
  <1>7. Q3_PositionCommitted'
    BY <1>1, <1>3, <1>a DEF IndInv, TypeOK, Q3_PositionCommitted, NoStep, TotalLen
  <1>8. Q4_ResumableAfterLoss'
    BY <1>1, <1>3, <1>a DEF IndInv, TypeOK, Q4_ResumableAfterLoss, NoStep, TotalLen
  <1>9. StepInv'
    BY <1>3, <1>a DEF IndInv, TypeOK, StepInv, NoStep, TotalLen
  <1>10. RecordInv'
    BY <1>a DEF IndInv, TypeOK, RecordInv
  <1>11. Q5_RunningMeetsNoStop'
    <2> SUFFICES ASSUME NEW r \in Requests, rstate'[r] = "running",
                        NEW i \in 1..Len(recTokens'[r])
                 PROVE  ~StopAt(stopOf'[r], recTokens'[r], i)
      BY DEF Q5_RunningMeetsNoStop
    <2>1. CASE r = q
      <3>1. ~stops /\ rstate[q] = "running"
        BY <1>a, <2>1 DEF IndInv, TypeOK, RecordCommitToken
      <3>2. CASE i \in 1..Len(recTokens[q])
        <4>1. toks[i] = recTokens[q][i] BY <1>3, <3>2
        <4>2. ~StopAt(stopOf[q], recTokens[q], i) BY <3>1, <3>2 DEF IndInv, Q5_RunningMeetsNoStop
        <4> QED BY <1>a, <2>1, <4>1, <4>2 DEF StopAt, IndInv, TypeOK
      <3>3. CASE i = Len(recTokens[q]) + 1
        BY <1>3, <1>a, <2>1, <3>1, <3>3 DEF IndInv, TypeOK
      <3> QED
        BY <1>3, <1>a, <2>1, <3>2, <3>3 DEF IndInv, TypeOK
    <2>2. CASE r # q
      BY <1>a, <2>2 DEF IndInv, TypeOK, Q5_RunningMeetsNoStop
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

LEMMA StepRecordFinish ==
  ASSUME IndInv, NEW q \in Requests, RecordFinish(q)
  PROVE  IndInv'
  <1>1. step[q].ctxDone /\ ctxCommitted[q] <= durablePos[q] /\ ctxCommitted[q] = TotalLen(q)
    BY DEF IndInv, StepInv, RecordFinish
  <1>2. TypeOK'
    BY DEF IndInv, TypeOK, RecordFinish, ReqStates, NoStep, StepRecs
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, RecordFinish
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordFinish, NoStep, TotalLen
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordFinish, NoStep, TotalLen
  <1>6. StepInv'
    BY DEF IndInv, TypeOK, StepInv, RecordFinish, NoStep, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepDiscard ==
  ASSUME IndInv, NEW q \in Requests, Discard(q)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Discard, ReqStates, NoStep, StepRecs
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Discard
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Discard, NoStep, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Discard, NoStep, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Discard, NoStep, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepForget ==
  ASSUME IndInv, NEW q \in Requests, Forget(q)
  PROVE  IndInv'
  <1>0. NoStop \in StopRecs /\ NoStep \in StepRecs
    BY DEF NoStop, StopRecs, NoStep, StepRecs
  <1>1. TypeOK'
    BY <1>0 DEF IndInv, TypeOK, Forget, ReqStates
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Forget
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Forget, NoStep, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Forget, NoStep, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Forget, NoStep, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepPreempt ==
  ASSUME IndInv, NEW q \in Requests, Preempt(q)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Preempt
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, Preempt
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Preempt, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Preempt, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Preempt, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepLose ==
  ASSUME IndInv, NEW q \in Requests, Lose(q)
  PROVE  IndInv'
  <1>0. "LoseDropsBlocks" \notin Hazards
    BY Assumptions DEF Design
  <1>a. /\ lossCount' = lossCount + 1
        /\ mounted' = [mounted EXCEPT ![q] = FALSE]
        /\ ctxCommitted' = [ctxCommitted EXCEPT ![q] = 0]
        /\ step' = [step EXCEPT ![q] = NoStep]
        /\ durablePos' = durablePos
        /\ UNCHANGED <<rstate, prompt, seed, stopOf, recTokens, recPos, tokenOrigin,
                       engineAlive, engineGen, preempts>>
        /\ engineAlive /\ rstate[q] = "running" /\ mounted[q]
    BY <1>0 DEF Lose
  <1> HIDE DEF Lose
  <1>1. TypeOK'
    BY <1>a DEF IndInv, TypeOK, ReqStates, NoStep, StepRecs
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY <1>a DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop
  <1>3. Q3_PositionCommitted'
    BY <1>a DEF IndInv, TypeOK, Q3_PositionCommitted, NoStep, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY <1>a DEF IndInv, TypeOK, Q4_ResumableAfterLoss, NoStep, TotalLen
  <1>5. StepInv'
    BY <1>a DEF IndInv, TypeOK, StepInv, NoStep, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepLoseEngine ==
  ASSUME IndInv, LoseEngine
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, LoseEngine, daemonVars, NoStep, StepRecs
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv' /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, Q1_TokenFromCompletedStep, RecordInv, Q5_RunningMeetsNoStop, LoseEngine, daemonVars
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, LoseEngine, daemonVars, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, LoseEngine, daemonVars, NoStep, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, LoseEngine, daemonVars, NoStep
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRestartEngine ==
  ASSUME IndInv, RestartEngine
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, RestartEngine, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ Q3_PositionCommitted' /\ Q4_ResumableAfterLoss' /\ RecordInv'
        /\ Q5_RunningMeetsNoStop'
    BY DEF IndInv, Q1_TokenFromCompletedStep, Q3_PositionCommitted, Q4_ResumableAfterLoss,
           RecordInv, Q5_RunningMeetsNoStop, RestartEngine, daemonVars, TotalLen
  <1>3. StepInv'
    BY DEF IndInv, TypeOK, StepInv, RestartEngine, daemonVars
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA StepHazards ==
  ASSUME IndInv,
         (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
         \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
         \/ (\E q \in Requests : HazardOverwriteToken(q))
  PROVE  IndInv'
  BY DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
               Admit(q, pSeq, s, st)
    BY <1>1, StepAdmit
  <1>2. CASE \E q \in Requests : Mount(q)
    BY <1>2, StepMount
  <1>3. CASE \E q \in Requests : \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k)
    BY <1>3, StepLaunch
  <1>4. CASE \E q \in Requests, r \in Ranks : RankFinish(q, r)
    BY <1>4, StepRankFinish
  <1>5. CASE \E q \in Requests : ContextCommit(q)
    BY <1>5, StepContextCommit
  <1>6. CASE \E q \in Requests : RecordCommitPosOnly(q)
    BY <1>6, StepRecordCommitPosOnly
  <1>7. CASE \E q \in Requests, tok \in Tokens : RecordCommitToken(q, tok)
    BY <1>7, StepRecordCommitToken
  <1>8. CASE \E q \in Requests : RecordFinish(q)
    BY <1>8, StepRecordFinish
  <1>9. CASE LoseEngine \/ RestartEngine
    BY <1>9, StepLoseEngine, StepRestartEngine
  <1>10. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
              \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
              \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>10, StepHazards
  <1>11. CASE UNCHANGED vars
    BY <1>11, Stutter
  <1>12. CASE \E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n)
    BY <1>12, StepMapped
  <1>13. CASE \E q \in Requests : Discard(q)
    BY <1>13, StepDiscard
  <1>14. CASE \E q \in Requests : Forget(q)
    BY <1>14, StepForget
  <1>15. CASE \E q \in Requests : Preempt(q)
    BY <1>15, StepPreempt
  <1>16. CASE \E q \in Requests : Lose(q)
    BY <1>16, StepLose
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14,
       <1>15, <1>16
    DEF Next

THEOREM Invariant == Spec => []IndInv
  BY InitInv, Step, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  BY Invariant, InvSafe, PTL

(***************************************************************************)
(* Q2: Committed tokens are append-only while a record exists.             *)
(***************************************************************************)

LEMMA NextAppendOnly ==
  ASSUME IndInv, [Next]_vars
  PROVE  AppendOnlyAction
  <1>1. CASE \E q \in Requests, tok \in Tokens : RecordCommitToken(q, tok)
    <2> PICK q \in Requests, tok \in Tokens : RecordCommitToken(q, tok)
      BY <1>1
    <2>1. Append(recTokens[q], tok) \in Seq(Tokens)
          /\ Len(Append(recTokens[q], tok)) = Len(recTokens[q]) + 1
          /\ \A i \in 1..Len(recTokens[q]) : Append(recTokens[q], tok)[i] = recTokens[q][i]
      BY AppendTokenProps DEF IndInv, TypeOK
    <2> QED
      BY <2>1 DEF IndInv, TypeOK, RecordCommitToken, AppendOnlyAction
  <1>2. CASE (\E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
                Admit(q, pSeq, s, st))
             \/ (\E q \in Requests : Mount(q))
             \/ (\E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n))
             \/ (\E q \in Requests : \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k))
             \/ (\E q \in Requests, r \in Ranks : RankFinish(q, r))
             \/ (\E q \in Requests : ContextCommit(q))
             \/ (\E q \in Requests : RecordCommitPosOnly(q))
             \/ (\E q \in Requests : RecordFinish(q))
             \/ (\E q \in Requests : Discard(q))
             \/ (\E q \in Requests : Forget(q))
             \/ (\E q \in Requests : Preempt(q))
             \/ LoseEngine \/ RestartEngine
    BY <1>2 DEF IndInv, TypeOK, Admit, Mount, Mapped, Launch, RankFinish, ContextCommit,
                RecordCommitPosOnly, RecordFinish, Discard, Forget, Preempt, LoseEngine, RestartEngine,
                daemonVars, AppendOnlyAction
  <1>5. CASE \E q \in Requests : Lose(q)
    BY <1>5 DEF IndInv, TypeOK, Lose, AppendOnlyAction
  <1>3. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
             \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
             \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>3 DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken
  <1>4. CASE UNCHANGED vars
    BY <1>4 DEF IndInv, TypeOK, vars, AppendOnlyAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Next

THEOREM AppendOnly == Spec => Q2_TokensAppendOnly
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. [](IndInv /\ [Next]_vars) => [][AppendOnlyAction]_vars
    BY NextAppendOnly, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF Q2_TokensAppendOnly

(***************************************************************************)
(* Q5: a record ends once; only an ended record is forgotten.              *)
(***************************************************************************)

LEMMA NextEndsOnce ==
  ASSUME IndInv, [Next]_vars
  PROVE  EndsOnceAction
  <1>1. CASE (\E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds, st \in StopChoices :
                Admit(q, pSeq, s, st))
             \/ (\E q \in Requests : Mount(q))
             \/ (\E q \in Requests : \E n \in 1..(PromptLen[q] + MaxGen) : Mapped(q, n))
             \/ (\E q \in Requests : \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k))
             \/ (\E q \in Requests, r \in Ranks : RankFinish(q, r))
             \/ (\E q \in Requests : ContextCommit(q))
             \/ (\E q \in Requests : RecordCommitPosOnly(q))
             \/ (\E q \in Requests, tok \in Tokens : RecordCommitToken(q, tok))
             \/ (\E q \in Requests : RecordFinish(q))
             \/ (\E q \in Requests : Discard(q))
             \/ (\E q \in Requests : Forget(q))
             \/ (\E q \in Requests : Preempt(q))
             \/ (\E q \in Requests : Lose(q))
             \/ LoseEngine \/ RestartEngine
    BY <1>1 DEF IndInv, TypeOK, Admit, Mount, Mapped, Launch, RankFinish, ContextCommit,
                RecordCommitPosOnly, RecordCommitToken, RecordFinish, Discard, Forget, Preempt,
                Lose, LoseEngine, RestartEngine, daemonVars, EndsOnceAction
  <1>2. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
             \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
             \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>2 DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken
  <1>3. CASE UNCHANGED vars
    BY <1>3 DEF vars, EndsOnceAction
  <1> QED
    BY <1>1, <1>2, <1>3 DEF Next

THEOREM EndsOnce == Spec => Q5_EndsOnce
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. [](IndInv /\ [Next]_vars) => [][EndsOnceAction]_vars
    BY NextEndsOnce, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF Q5_EndsOnce
=============================================================================
