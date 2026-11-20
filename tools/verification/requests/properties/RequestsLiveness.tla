-------------------------- MODULE RequestsLiveness --------------------------
(***************************************************************************)
(* Liveness properties of Requests under weak fairness of recovery,        *)
(* mounting, step execution, and commit actions (checked without symmetry).*)
(***************************************************************************)
EXTENDS RequestsSafety

StepProgress(q) ==
    \/ Mount(q)
    \/ \E k \in 1..(PromptLen[q] + MaxGen) : Launch(q, k)
    \/ \E r \in Ranks : RankFinish(q, r)
    \/ ContextCommit(q)
    \/ RecordCommitPosOnly(q)
    \/ \E tok \in Tokens : RecordCommitToken(q, tok)
    \/ RecordFinish(q)

FairSpec ==
    /\ Spec
    /\ WF_vars(RestartEngine)
    /\ \A q \in Requests : WF_vars(StepProgress(q))

\* Every running request eventually finishes, including across engine losses (Q4 progress).
RequestsFinish ==
    \A q \in Requests : (rstate[q] = "running") ~> (rstate[q] = "done")

\* A lost engine eventually restarts.
EngineRecovers == (~engineAlive) ~> engineAlive
=============================================================================
