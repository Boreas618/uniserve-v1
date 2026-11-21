---------------------------- MODULE RequestsProof ---------------------------
(***************************************************************************)
(* Shared sequence lemmas, initiation (Init => IndInv), and safety         *)
(* implication (IndInv => Safety) for Requests.                            *)
(***************************************************************************)
EXTENDS RequestsInductive, SequenceTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

LEMMA AppendTokenProps ==
  ASSUME NEW S, NEW s \in Seq(S), NEW x \in S
  PROVE  /\ Append(s, x) \in Seq(S)
         /\ Len(Append(s, x)) = Len(s) + 1
         /\ \A i \in 1..Len(s) : Append(s, x)[i] = s[i]
         /\ Append(s, x)[Len(s) + 1] = x
  BY AppendProperties

LEMMA PromptSeqType ==
  ASSUME NEW q \in Requests, NEW pSeq \in [1..PromptLen[q] -> Tokens]
  PROVE  pSeq \in Seq(Tokens) /\ Len(pSeq) = PromptLen[q]
  <1>1. PromptLen[q] \in Nat
    BY Assumptions DEF Sizes
  <1> QED
    BY <1>1, SeqDef

LEMMA InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. TypeOK
    BY Assumptions DEF Init, TypeOK, Sizes, ReqStates, StepRecs, NoStep, StopRecs, NoStop
  <1>2. Q1_TokenFromCompletedStep /\ Q3_PositionCommitted /\ Q4_ResumableAfterLoss
        /\ Q5_RunningMeetsNoStop
    BY DEF Init, Q1_TokenFromCompletedStep, Q3_PositionCommitted, Q4_ResumableAfterLoss,
           Q5_RunningMeetsNoStop
  <1>3. StepInv /\ RecordInv
    BY DEF Init, StepInv, RecordInv, NoStep
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA InvSafe == IndInv => Safety
  BY DEF IndInv, Safety
=============================================================================
