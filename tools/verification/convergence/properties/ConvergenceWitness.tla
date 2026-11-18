------------------------- MODULE ConvergenceWitness -------------------------
(***************************************************************************)
(* Behaviours the design must reach, each stated as never happening so     *)
(* that TLC reports a behaviour that reaches it: the properties do not     *)
(* hold for want of reaching what they constrain.                          *)
(***************************************************************************)
EXTENDS ConvergenceSafety

Ends(phase) == \E k \in DOMAIN d.ended : d.ended[k][2] = phase
\* An update commits; one rolls back after its switch began.
NoCommit == ~Ends("committed")
NoRollback == ~Ends("rolled_back")
\* A batch runs the new generation on a rank.
NoNewBatch == ~\E x \in ran : x[4] = 2
\* A batch runs after a rollback ended.
NoRunAfterRollback == ~\E x \in ran : rolledAt[x[1]] # 0 /\ x[2] > rolledAt[x[1]]
\* The target grows into memory the serving epoch gave back on host 1.
NoGrow == ~\E k \in DOMAIN pages[1] : 2 \in pages[1][k].owners
\* A request the drain migrated continues on the target with the state it reached.
NoKeepRead == ~\E q \in Requests : req[q].keep
\* A request computes on the target.
NoTargetRequest == ~\E q \in Requests : req[q].st \in {"running", "done"} /\ req[q].epoch = 2
\* The target maps the serving epoch's segments.
NoSharedPage == ~\E k \in DOMAIN pages[1] : pages[1][k].owners = {1, 2}
\* The previous epoch's engine is started again for a rollback.
NoRelaunch == \A l \in DOMAIN Relaunch : eng[Relaunch[l]].life = "absent"
\* A replica switches its role.
NoRoleSwitch == \A r \in Replicas : role[r] = "mixed"
\* The replica the update left as it was serves a request after the commit.
NoBystanderAfterCommit == ~(Ends("committed") /\ \E q \in Requests : req[q].replica = 2 /\ req[q].st = "running")
=============================================================================
