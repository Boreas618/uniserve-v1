------------------------- MODULE ConvergenceLiveness -------------------------
(* C13: every rollback of an epoch update ends, under the fairness the      *)
(* deployment provides and none of the targets' own drains.                 *)
EXTENDS Convergence

\* The deployment's fairness: the daemon takes its events and the ends of its effects, the nodes
\* carry out the effects, engines take their commands and greet and park once started, a running
\* request ends or migrates and a lend ends by its import or without it, a continuation arrives
\* where it continues, and the replicas follow the epoch that serves. A target's drain
\* (`GiveBack`, `Drained`) is not part of it: a target may never finish its drain.
DeploymentFairness ==
    /\ WF_vars(Wake) /\ WF_vars(TakeEnd)
    /\ \A x \in Executors : WF_vars(Perform(x))
    /\ \A l \in Launches : WF_vars(Receive(l)) /\ WF_vars(Greet(l)) /\ WF_vars(Park(l))
                           /\ WF_vars(HandBack(l))
    /\ \A q \in Requests : /\ WF_vars(Finish(q)) /\ WF_vars(Migrate(q)) /\ WF_vars(LendEnds(q))
                           /\ \A r \in Replicas : WF_vars(Arrive(q, r))
    /\ \A r \in Replicas : WF_vars(Follow(r))

LiveSpec == Spec /\ DeploymentFairness

\* The update rolls back: the previous epoch serves again while the targets drain or are given up.
RollingBack == d.active /\ d.u.form = "epoch" /\ d.u.phase = "switching" /\ d.u.back

\* C13: every rollback ends.
RollbackEnds == RollingBack ~> ~RollingBack
=============================================================================
