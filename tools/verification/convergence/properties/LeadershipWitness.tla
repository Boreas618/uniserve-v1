-------------------------- MODULE LeadershipWitness --------------------------
(* Behaviours the leadership must reach, each stated as never happening.   *)
EXTENDS LeadershipSafety

\* A handover completes: the target leads and the node that handed ended.
NoHandover == ~\E x \in Nodes : roles[x] = "ended"
\* The target takes the state while the node that handed it is down.
NoTakenWhileDown == ~\E x \in Nodes : roles[x] = "handing" /\ x \in down /\ answer.k = "taken"
\* The node that handed leads again, the change ended, after its target refused.
NoResumedRefused == ~(answer.k = "refused" /\ roles[first[answer.rev]] = "member"
                      /\ \E x \in Nodes : roles[x] = "leader")
\* The node that handed leads again after its target's crash lost the state.
NoResumedLost == ~(answer.rev # 0 /\ answer.k = "none" /\ \E x \in Nodes : roles[x] = "leader")
\* The new leader converges a later change after the handover.
NoLaterCurrent == ~(answer.k = "taken" /\ d.cur > answer.rev)
=============================================================================
