-------------------------- MODULE RequestsLiveness --------------------------
(***************************************************************************)
(* Liveness properties of Requests under weak fairness of mounting, step   *)
(* execution, and commit actions (checked without symmetry).               *)
(***************************************************************************)
EXTENDS RequestsSafety

StepProgress(q) ==
    \/ Mount(q)
    \/ \E b \in 1..MaxBound : Launch(q, b)
    \/ \E r \in Ranks : RankFinish(q, r)
    \/ \E c \in 1..MaxBound : ContextCommit(q, c)
    \/ \E k \in 0..MaxBound : \E toks \in [1..k -> Tokens] : RecordCommitTokens(q, toks)
    \/ \E k \in 1..MaxBound : \E toks \in [1..k -> Tokens] : \E j \in 1..k : RecordStop(q, toks, j)
    \/ RecordFinish(q)

FairSpec ==
    /\ Spec
    /\ \A q \in Requests : WF_vars(StepProgress(q))

\* Every running request eventually finishes, including across preemptions and step losses.
RequestsFinish ==
    \A q \in Requests : (rstate[q] = "running") ~> (rstate[q] = "done")

=============================================================================
