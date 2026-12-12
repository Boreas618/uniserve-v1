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
\* A drain lends a request it runs to its continuation on the target.
NoLend == ~\E q \in Requests : req[q].st = "lent"
\* A request computes on the target.
NoTargetRequest == ~\E q \in Requests : req[q].st \in {"running", "done"} /\ req[q].epoch = 2
\* A starting target retains a record of its host it copies from while its copies read it.
NoCopyHeld == ~\E s \in Sources : /\ ~s.borrow /\ s.host = Info[s.launch].host
                                  /\ eng[s.launch].life = "starting" /\ eng[s.launch].helloed
                                  /\ Retainer(s.launch) \in pages[s.host][s.page].owners
\* A target serves on a weight record it borrowed after the epoch it borrowed it from stopped
\* retaining it: the target's retention alone keeps it.
NoBorrowAlone == ~\E s \in Sources : /\ s.borrow /\ eng[s.launch].life = "serving"
                                     /\ IsWeights(pages[s.host][s.page])
                                     /\ pages[s.host][s.page].owners = {Retainer(s.launch)}
\* The target maps the serving epoch's segments.
NoSharedPage == ~\E k \in DOMAIN pages[1] : pages[1][k].owners = {1, 2}
\* The previous epoch's engine is started again for a rollback.
NoRelaunch == \A l \in DOMAIN Relaunch : eng[Relaunch[l]].life = "absent"
\* A replica switches its role.
NoRoleSwitch == \A r \in Replicas : role[r] = "mixed"
\* The replica the update left as it was serves a request after the commit.
NoBystanderAfterCommit == ~(Ends("committed") /\ \E q \in Requests : req[q].replica = 2 /\ req[q].st = "running")
\* An update is abandoned.
NoAbandon == ~Ends("abandoned")
\* A recovery commits with a replica whose engine did not start: the replica serves nothing.
NoPartialRecovery == ~(Ends("committed") /\ \E r \in DOMAIN Restarts : eng[Restarts[r]].life = "absent")
\* A request computes on an engine a recovery started.
NoRecoveredRequest == ~\E q \in Requests : req[q].st = "running" /\ Info[req[q].engine].kind = "restart"
\* A retention of closed epochs' weights keeps them.
NoRetained == TRUE \notin retained
\* A stop of unknown end leaves the storage of the engine it stopped held: the engine runs on
\* and its epoch still owns its pages after the retention or the update that stopped it ended.
NoHeldStorage ==
    ~\E l \in ToSet(Retention.engines) \cup Undeliverable :
        /\ Alive(l)
        /\ (FALSE \in retained \/ Ends("committed"))
        /\ \E h \in DOMAIN pages : \E k \in DOMAIN pages[h] : Info[l].epoch \in pages[h][k].owners
\* With no update in flight, the claims of the serving layout the leader stated retire an epoch an
\* update left held for an engine whose stop proved nothing, once that engine ended.
NoIdleRetirement == ~(~d.active /\ d.retirement.on)
\* An epoch update's trial runs with the previous epoch serving a part of the new requests.
NoPartTrial == ~(d.active /\ d.u.form = "epoch" /\ d.u.phase = "trial" /\ d.u.share # Whole)
\* A request runs on a replica's previous epoch while the replica routes to its target: a part
\* share split the replica's new requests between the two sides.
NoSplitRequest == ~\E q \in Requests : req[q].st = "running" /\ req[q].epoch # route[req[q].replica]
                                       /\ d.active /\ Part(d.u)
\* A target lost on trial serves again, started in its place.
NoRelaunchedTarget == ~\E l \in DOMAIN Relaunch : Info[l].kind = "target" /\ eng[Relaunch[l]].life = "serving"
\* An update commits after a target lost on its trial was started again.
NoCommitAfterLoss == ~(Ends("committed") /\ \E l \in DOMAIN Relaunch : Info[l].kind = "target" /\ eng[l].life = "exited")
\* A rollback ends once a target whose stop ended without proof was revoked: no lost target keeps
\* it from ending.
NoRevokedRollback == ~\E l \in rolled : eng[l].life = "revoked"
\* A program update's first replica declines the target's program, and the generation update it
\* leaves commits.
NoDeclinedCommit == \A l \in Launches : eng[l].gen = 1
\* A world enters trial with a hot bucket subset switched while at least one cold bucket remains
\* on the kept generation and switches during trial.
NoHotSubsetTrial == ~\E w \in Worlds : eng[w].gst = "trial" /\ switching[w] # {} /\ switching[w] # Buckets
=============================================================================
