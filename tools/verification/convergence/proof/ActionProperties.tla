-------------------------- MODULE ActionProperties --------------------------
(***************************************************************************)
(* E1, E2 and E4, the data plane's assumptions of convergence that are     *)
(* properties of the steps, proved of `Convergence` under no hazard        *)
(* (`Design`): a role switch changes the role alone (`RoleOnly`), a        *)
(* replica's switch to another epoch moves no block (`SwitchMovesNoBlock`) *)
(* and replicas switch one at a time (`OneAtATime`).                       *)
(*                                                                         *)
(* Every step but a replica's `Follow` and `RoleSwitch` leaves the routes  *)
(* and the roles as they are (`Frame`): the daemon's inputs, the effects   *)
(* the nodes and the leader carry out, the engines, the batches and the    *)
(* requests name both among what they keep. The only invariant the proof   *)
(* needs is that the routes stay a function of the replicas (`RouteDom`).  *)
(***************************************************************************)
EXTENDS ConvergenceSafety, FiniteSetTheorems, TLAPS

Design == Hazards = {}

ASSUME DesignAssumption == Design

RouteDom == DOMAIN route = Replicas

-----------------------------------------------------------------------------
(* Every step keeps the routes and the roles but a replica's own.           *)

RoutesKept == UNCHANGED <<route, role>>

LEMMA FrameDaemon ==
  ASSUME NEW input, NEW xs, DaemonActs(input, xs), OutsideDaemon
  PROVE  RoutesKept
  BY DEF OutsideDaemon, RoutesKept

LEMMA Frame ==
  ASSUME [Next]_vars
  PROVE  \/ RoutesKept
         \/ \E r \in Replicas : Follow(r)
         \/ \E r \in Replicas, x \in Roles : RoleSwitch(r, x)
  <1>1. CASE UNCHANGED vars
    BY <1>1 DEF vars, blockVars, RoutesKept
  <1>2. CASE Apply
    BY <1>2 DEF Apply, OutsideDaemon, RoutesKept
  <1>3. CASE \E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind)
    BY <1>3 DEF Decide, OutsideDaemon, RoutesKept
  <1>3a. CASE \E st \in Steers : Steer(st)
    BY <1>3a DEF Steer, OutsideDaemon, RoutesKept
  <1>4. CASE Wake
    BY <1>4 DEF Wake, OutsideDaemon, RoutesKept
  <1>5. CASE TakeEnd
    BY <1>5 DEF TakeEnd, OutsideDaemon, RoutesKept
  <1>6. CASE RetainWeights
    BY <1>6 DEF RetainWeights, OutsideDaemon, RoutesKept
  <1>6a. CASE RetireKept
    BY <1>6a DEF RetireKept, OutsideDaemon, RoutesKept
  <1>8. CASE \E x \in Executors : Perform(x)
    BY <1>8 DEF Perform, RoutesKept
  <1>9. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  RoutesKept
      BY <1>9
    <2>1. CASE Receive(l)
      BY <2>1 DEF Receive, RoutesKept
    <2>2. CASE PrepareEnds(l)
      BY <2>2 DEF PrepareEnds, blockVars, RoutesKept
    <2>3. CASE Fault(l)
      BY <2>3 DEF Fault, blockVars, RoutesKept
    <2>4. CASE Lose(l)
      BY <2>4 DEF Lose, RoutesKept
    <2>5. CASE Greet(l)
      BY <2>5 DEF Greet, blockVars, RoutesKept
    <2>6. CASE Park(l)
      BY <2>6 DEF Park, RoutesKept
    <2>7. CASE Undeliver(l)
      BY <2>7 DEF Undeliver, blockVars, RoutesKept
    <2>8. CASE GiveBack(l)
      BY <2>8 DEF GiveBack, RoutesKept
    <2>9. CASE Drained(l) \/ HandBack(l)
      BY <2>9 DEF Drained, HandBack, blockVars, RoutesKept
    <2>10. CASE Run(l)
      BY <2>10 DEF Run, blockVars, RoutesKept
    <2>11. CASE \E b \in Buckets : Install(l, b)
      BY <2>11 DEF Install, blockVars, RoutesKept
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9, <2>10, <2>11
  <1>10. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                                \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    <2> SUFFICES ASSUME NEW w \in Worlds,
                        \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                        \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
                 PROVE  RoutesKept
      BY <1>10
    <2>1. CASE SwitchWhole(w)
      BY <2>1 DEF SwitchWhole, blockVars, RoutesKept
    <2>2. CASE SwitchEnds(w)
      BY <2>2 DEF SwitchEnds, blockVars, RoutesKept
    <2>3. CASE GoesBack(w)
      BY <2>3 DEF GoesBack, blockVars, RoutesKept
    <2>4. CASE \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
      BY <2>4 DEF SwitchBucket, Batch, blockVars, RoutesKept
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4
  <1>11. CASE \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q) \/ \E r \in Replicas : Arrive(q, r)
    BY <1>11 DEF Decode, Finish, Migrate, LendEnds, Arrive, ArriveAt, RoutesKept
  <1>12. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    BY <1>12
  <1> QED
    BY <1>1, <1>2, <1>3, <1>3a, <1>4, <1>5, <1>6, <1>6a, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

-----------------------------------------------------------------------------
(* The routes stay a function of the replicas.                              *)

LEMMA RouteDomInit == Init => RouteDom
  BY DEF Init, RouteDom, Replicas

LEMMA RouteDomNext == RouteDom /\ [Next]_vars => RouteDom'
  <1> SUFFICES ASSUME RouteDom, [Next]_vars PROVE RouteDom'
    OBVIOUS
  <1>1. CASE RoutesKept
    BY <1>1 DEF RoutesKept, RouteDom
  <1>2. CASE \E r \in Replicas : Follow(r)
    BY <1>2 DEF Follow, RouteDom
  <1>3. CASE \E r \in Replicas, x \in Roles : RoleSwitch(r, x)
    BY <1>3 DEF RoleSwitch, RouteDom
  <1> QED
    BY <1>1, <1>2, <1>3, Frame

THEOREM RouteDomHolds == Spec => []RouteDom
  BY RouteDomInit, RouteDomNext, PTL DEF Spec

-----------------------------------------------------------------------------
(* E1, E2 and E4 of a step.                                                 *)

LEMMA StepRoleOnly ==
  ASSUME [Next]_vars
  PROVE  role' # role => UNCHANGED <<pages, req, route>>
  <1>1. CASE RoutesKept
    BY <1>1 DEF RoutesKept
  <1>2. CASE \E r \in Replicas : Follow(r)
    BY <1>2 DEF Follow
  <1>3. CASE \E r \in Replicas, x \in Roles : RoleSwitch(r, x)
    BY <1>3, DesignAssumption DEF RoleSwitch, Design
  <1> QED
    BY <1>1, <1>2, <1>3, Frame

LEMMA StepSwitchMovesNoBlock ==
  ASSUME [Next]_vars
  PROVE  route' # route => UNCHANGED pages
  <1>1. CASE RoutesKept
    BY <1>1 DEF RoutesKept
  <1>2. CASE \E r \in Replicas : Follow(r)
    BY <1>2 DEF Follow
  <1>3. CASE \E r \in Replicas, x \in Roles : RoleSwitch(r, x)
    BY <1>3 DEF RoleSwitch
  <1> QED
    BY <1>1, <1>2, <1>3, Frame

LEMMA StepOneAtATime ==
  ASSUME RouteDom, [Next]_vars
  PROVE  Cardinality({r \in Replicas : route'[r] # route[r]}) <= 1
  <1> DEFINE Moved == {r \in Replicas : route'[r] # route[r]}
  <1>1. CASE route' = route
    <2>1. Moved = {}
      BY <1>1
    <2> QED
      BY <2>1, FS_EmptySet
  <1>2. CASE route' # route
    <2>1. PICK r \in Replicas : Follow(r)
      <3>1. ~RoutesKept
        BY <1>2 DEF RoutesKept
      <3>2. ~\E r \in Replicas, x \in Roles : RoleSwitch(r, x)
        BY <1>2 DEF RoleSwitch
      <3> QED
        BY <3>1, <3>2, Frame
    <2>2. route' = [route EXCEPT ![r] = served]
      BY <2>1 DEF Follow
    <2>3. Moved \subseteq {r}
      BY <2>2 DEF RouteDom
    <2>4. IsFiniteSet({r}) /\ Cardinality({r}) = 1
      BY FS_Singleton
    <2> QED
      BY <2>3, <2>4, FS_Subset
  <1> QED
    BY <1>1, <1>2

-----------------------------------------------------------------------------
THEOREM RoleOnlyHolds == Spec => RoleOnly
  <1>1. [Next]_vars => [role' # role => UNCHANGED <<pages, req, route>>]_vars
    BY StepRoleOnly
  <1> QED
    BY <1>1, PTL DEF Spec, RoleOnly

THEOREM SwitchMovesNoBlockHolds == Spec => SwitchMovesNoBlock
  <1>1. [Next]_vars => [route' # route => UNCHANGED pages]_vars
    BY StepSwitchMovesNoBlock
  <1> QED
    BY <1>1, PTL DEF Spec, SwitchMovesNoBlock

THEOREM OneAtATimeHolds == Spec => OneAtATime
  <1>1. RouteDom /\ [Next]_vars => [Cardinality({r \in Replicas : route'[r] # route[r]}) <= 1]_vars
    BY StepOneAtATime
  <1> QED
    BY <1>1, RouteDomHolds, PTL DEF Spec, OneAtATime
=============================================================================
