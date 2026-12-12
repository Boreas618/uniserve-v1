------------------------- MODULE ConvergenceLiveness -------------------------
(* C13: every rollback of an epoch update ends, under the fairness the      *)
(* deployment provides and none of the targets' own drains. C14: the        *)
(* storage of an epoch held for engines not proven ended is retired once    *)
(* those engines ended, whatever update is in flight when they end.         *)
EXTENDS Convergence

\* The deployment's fairness: the daemon takes its events and the ends of its effects, the nodes
\* carry out the effects, engines take their commands and greet and park once started, a running
\* request ends or migrates and a lend ends by its import or without it, a continuation arrives
\* where it continues, the replicas follow the epoch that serves, and the leader retires the
\* epochs awaiting retirement once nothing is in flight. A target's drain (`GiveBack`, `Drained`)
\* is not part of it: a target may never finish its drain.
DeploymentFairness ==
    /\ WF_vars(Wake) /\ WF_vars(TakeEnd) /\ WF_vars(RetireKept)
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

\* The storage of epoch `e` is held for engines not proven ended, and each of them ended: its node
\* reaped it, after a stop or as it exited by itself.
HeldEnded(e) ==
    /\ \E p \in d.held : p[1] = e
    /\ \A p \in d.held : p[1] = e => eng[p[2]].life \in {"stopped", "exited"}
\* Epoch `e`'s storage is held no more and awaits no retirement: a claim retired it, and no page of
\* any host is its own any more, nor a weight record it retains.
Retired(e) ==
    /\ ~\E p \in d.held : p[1] = e
    /\ e \notin d.retire
    /\ ~(d.active /\ e \in d.u.retire)
    /\ \A h \in DOMAIN pages : \A k \in DOMAIN pages[h] :
          IF IsWeights(pages[h][k]) THEN \A o \in pages[h][k].owners : o[1] # e
          ELSE e \notin pages[h][k].owners

\* C14: the storage of an epoch held for engines not proven ended is retired once those engines
\* ended.
KeptRetired == \A e \in DOMAIN Seed : HeldEnded(e) ~> Retired(e)
=============================================================================
