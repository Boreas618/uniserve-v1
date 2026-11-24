---------------------------- MODULE RequestsProof ---------------------------
(***************************************************************************)
(* Shared sequence lemmas, initiation (Init => IndInv), and safety         *)
(* implication (IndInv => Safety) for Requests; the sums of committed      *)
(* positions are proved in `RequestsSums`.                                 *)
(***************************************************************************)
EXTENDS RequestsInductive, RequestsSums, SequenceTheorems, TLAPS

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

\* A sequence of n values of S, for n in Nat, is a sequence of S of length n.
LEMMA FcnSeqType ==
  ASSUME NEW S, NEW n \in Nat, NEW f \in [1..n -> S]
  PROVE  f \in Seq(S) /\ Len(f) = n
  BY SeqDef

(***************************************************************************)
(* Initiation and safety implication.                                      *)
(***************************************************************************)

LEMMA InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>0. <<>> \in Seq(StepRecs)
    BY EmptySeq
  <1>1. TypeOK
    BY <1>0, Assumptions DEF Init, TypeOK, Sizes, ReqStates, StopRecs, NoStop
  <1>2. Q1_TokenFromCompletedStep /\ Q3_PositionCommitted /\ Q4_ResumableAfterLoss
        /\ Q5_RunningMeetsNoStop
    BY DEF Init, Q1_TokenFromCompletedStep, Q3_PositionCommitted, Q4_ResumableAfterLoss,
           Q5_RunningMeetsNoStop
  <1>3. StepInv /\ RecordInv
    BY Assumptions DEF Init, StepInv, RecordInv, Sizes
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv

LEMMA InvSafe == IndInv => Safety
  BY DEF IndInv, Safety
=============================================================================
