---------------------------- MODULE RequestsStep ----------------------------
(***************************************************************************)
(* Inductive step of Requests for every action of Next, plus assembly:     *)
(*   THEOREM Invariant   == Spec => []IndInv                               *)
(*   THEOREM Safe        == Spec => []Safety              (Q1, Q3, Q4)     *)
(*   THEOREM AppendOnly  == Spec => Q2_TokensAppendOnly   (Q2)             *)
(***************************************************************************)
EXTENDS RequestsProof

USE Assumptions DEF Design

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted,
         Q4_ResumableAfterLoss, StepInv, RecordInv, TotalLen, vars

LEMMA StepAdmit ==
  ASSUME IndInv, NEW q \in Requests, NEW pSeq \in [1..PromptLen[q] -> Tokens], NEW s \in Seeds,
         Admit(q, pSeq, s)
  PROVE  IndInv'
  <1>1. pSeq \in Seq(Tokens) /\ Len(pSeq) = PromptLen[q]
    BY PromptSeqType
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Admit, ReqStates, engineVars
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
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepMount ==
  ASSUME IndInv, NEW q \in Requests, Mount(q)
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, Mount, daemonVars
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv'
    BY DEF IndInv, Q1_TokenFromCompletedStep, RecordInv, Mount, daemonVars
  <1>3. Q3_PositionCommitted'
    BY DEF IndInv, TypeOK, Q3_PositionCommitted, Mount, daemonVars, TotalLen
  <1>4. Q4_ResumableAfterLoss'
    BY DEF IndInv, TypeOK, Q4_ResumableAfterLoss, Mount, daemonVars, TotalLen
  <1>5. StepInv'
    BY DEF IndInv, TypeOK, StepInv, Mount, daemonVars, TotalLen
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepLaunch ==
  ASSUME IndInv, NEW q \in Requests, NEW k \in 1..(PromptLen[q] + MaxGen), Launch(q, k)
  PROVE  IndInv'
  <1>1. MakeStep(engineGen, q, k, {}, FALSE) \in StepRecs
    BY DEF IndInv, TypeOK, MakeStep, StepRecs
  <1>2. TypeOK'
    BY <1>1 DEF IndInv, TypeOK, Launch, daemonVars
  <1>3. Q1_TokenFromCompletedStep' /\ Q4_ResumableAfterLoss' /\ RecordInv'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q4_ResumableAfterLoss, RecordInv,
           Launch, daemonVars, TotalLen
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
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, Q3_PositionCommitted,
           Q4_ResumableAfterLoss, RecordInv, RankFinish, daemonVars, TotalLen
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
  <1>4. Q1_TokenFromCompletedStep' /\ RecordInv'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, ContextCommit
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
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, RecordCommitPosOnly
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
  <1>1. step[q].ctxDone /\ step[q].req = q /\ step[q].ranks = Ranks
        /\ ctxCommitted[q] <= durablePos[q] /\ ctxCommitted[q] = TotalLen(q)
    BY DEF IndInv, StepInv, RecordCommitToken
  <1>2. orig \in OriginRecs
    BY <1>1 DEF IndInv, TypeOK, MakeOrigin, OriginRecs
  <1>3. Append(recTokens[q], tok) \in Seq(Tokens)
        /\ Len(Append(recTokens[q], tok)) = Len(recTokens[q]) + 1
    BY AppendTokenProps DEF IndInv, TypeOK
  <1>4. Append(tokenOrigin[q], orig) \in Seq(OriginRecs)
        /\ Len(Append(tokenOrigin[q], orig)) = Len(tokenOrigin[q]) + 1
        /\ \A i \in 1..Len(tokenOrigin[q]) : Append(tokenOrigin[q], orig)[i] = tokenOrigin[q][i]
        /\ Append(tokenOrigin[q], orig)[Len(tokenOrigin[q]) + 1] = orig
    BY <1>2, AppendTokenProps DEF IndInv, TypeOK
  <1>5. TypeOK'
    BY <1>3, <1>4 DEF IndInv, TypeOK, RecordCommitToken, NoStep, StepRecs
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
        BY <1>3, <1>4, <2>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordCommitToken
      <3>2. ASSUME NEW i \in 1..Len(tokenOrigin'[q])
            PROVE  tokenOrigin'[q][i].fromLaunch /\ tokenOrigin'[q][i].req = q /\ tokenOrigin'[q][i].ranks = Ranks
        <4>1. CASE i \in 1..Len(tokenOrigin[q])
          BY <1>4, <4>1 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordCommitToken
        <4>2. CASE i = Len(tokenOrigin[q]) + 1
          BY <1>1, <1>4, <4>2 DEF IndInv, TypeOK, RecordCommitToken, MakeOrigin
        <4> QED
          BY <1>4, <4>1, <4>2 DEF IndInv, TypeOK, RecordCommitToken
      <3> QED
        BY <2>1, <3>1, <3>2
    <2>2. CASE r # q
      BY <2>2 DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordCommitToken
    <2> QED
      BY <2>1, <2>2
  <1>7. Q3_PositionCommitted'
    BY <1>1, <1>3 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordCommitToken, NoStep, TotalLen
  <1>8. Q4_ResumableAfterLoss'
    BY <1>1, <1>3 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordCommitToken, NoStep, TotalLen
  <1>9. StepInv'
    BY <1>3 DEF IndInv, TypeOK, StepInv, RecordCommitToken, NoStep, TotalLen
  <1>10. RecordInv'
    BY DEF IndInv, TypeOK, RecordInv, RecordCommitToken
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA StepRecordFinish ==
  ASSUME IndInv, NEW q \in Requests, RecordFinish(q)
  PROVE  IndInv'
  <1>1. step[q].ctxDone /\ ctxCommitted[q] <= durablePos[q] /\ ctxCommitted[q] = TotalLen(q)
    BY DEF IndInv, StepInv, RecordFinish
  <1>2. TypeOK'
    BY DEF IndInv, TypeOK, RecordFinish, ReqStates, NoStep, StepRecs
  <1>3. Q1_TokenFromCompletedStep' /\ RecordInv'
    BY DEF IndInv, TypeOK, Q1_TokenFromCompletedStep, RecordInv, RecordFinish
  <1>4. Q3_PositionCommitted'
    BY <1>1 DEF IndInv, TypeOK, Q3_PositionCommitted, RecordFinish, NoStep, TotalLen
  <1>5. Q4_ResumableAfterLoss'
    BY <1>1 DEF IndInv, TypeOK, Q4_ResumableAfterLoss, RecordFinish, NoStep, TotalLen
  <1>6. StepInv'
    BY DEF IndInv, TypeOK, StepInv, RecordFinish, NoStep, TotalLen
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepLoseEngine ==
  ASSUME IndInv, LoseEngine
  PROVE  IndInv'
  <1>1. TypeOK'
    BY DEF IndInv, TypeOK, LoseEngine, daemonVars, NoStep, StepRecs
  <1>2. Q1_TokenFromCompletedStep' /\ RecordInv'
    BY DEF IndInv, Q1_TokenFromCompletedStep, RecordInv, LoseEngine, daemonVars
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
    BY DEF IndInv, Q1_TokenFromCompletedStep, Q3_PositionCommitted, Q4_ResumableAfterLoss,
           RecordInv, RestartEngine, daemonVars, TotalLen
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
  <1>1. CASE \E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds : Admit(q, pSeq, s)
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
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF Next

THEOREM Invariant == Spec => []IndInv
  BY InitInv, Step, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  BY Invariant, InvSafe, PTL

(***************************************************************************)
(* Q2: Committed tokens are append-only.                                   *)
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
  <1>2. CASE (\E q \in Requests : \E pSeq \in [1..PromptLen[q] -> Tokens], s \in Seeds : Admit(q, pSeq, s))
             \/ (\E q \in Requests : Mount(q))
             \/ (\E q \in Requests : \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k))
             \/ (\E q \in Requests, r \in Ranks : RankFinish(q, r))
             \/ (\E q \in Requests : ContextCommit(q))
             \/ (\E q \in Requests : RecordCommitPosOnly(q))
             \/ (\E q \in Requests : RecordFinish(q))
             \/ LoseEngine \/ RestartEngine
    BY <1>2 DEF IndInv, TypeOK, Admit, Mount, Launch, RankFinish, ContextCommit,
                RecordCommitPosOnly, RecordFinish, LoseEngine, RestartEngine,
                daemonVars, AppendOnlyAction
  <1>3. CASE (\E q \in Requests, tok \in Tokens : HazardUnlaunchedToken(q, tok))
             \/ (\E q, q2 \in Requests, tok \in Tokens : HazardWrongRequestToken(q, q2, tok))
             \/ (\E q \in Requests : HazardOverwriteToken(q))
    BY <1>3 DEF HazardUnlaunchedToken, HazardWrongRequestToken, HazardOverwriteToken
  <1>4. CASE UNCHANGED vars
    BY <1>4 DEF IndInv, TypeOK, vars, AppendOnlyAction
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF Next

THEOREM AppendOnly == Spec => Q2_TokensAppendOnly
  <1>1. Spec => []IndInv
    BY Invariant
  <1>2. Spec => [][Next]_vars
    BY PTL DEF Spec
  <1>3. [](IndInv /\ [Next]_vars) => [][AppendOnlyAction]_vars
    BY NextAppendOnly, PTL
  <1> QED
    BY <1>1, <1>2, <1>3, PTL DEF Q2_TokensAppendOnly
=============================================================================
