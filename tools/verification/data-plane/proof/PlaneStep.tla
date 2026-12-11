------------------------------ MODULE PlaneStep -------------------------------
(***************************************************************************)
(* The assembly of the proof: the inductive step for every step of Next    *)
(* and for a stutter, then                                                 *)
(*     Spec => []IndInv,  Spec => []Safety  (D1 to D7 and D9)              *)
(*     Spec => ConfigUntouched              (G1)                           *)
(***************************************************************************)
EXTENDS PlaneStep1, PlaneStep2, PlaneStep3, PlaneStep4, PlaneStep5, PlaneStep6

USE Assumptions DEF Design, Sizes

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  <1>1. /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, seed>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, misread>>
    BY DEF vars, device, tiers, known, env, reqs, flight
  <1> QED
    BY <1>1, TypeKept, RouteKept, PrefillKept, DecodeKeptAll, CopyKept, OwnKept, LeaseKept, MoveKept,
       KeyKept, RestKept DEF IndInv

LEMMA PlaneStepRequest ==
  ASSUME IndInv, NEW q \in Requests,
         \/ Route(q) \/ Compute(q) \/ Abandon(q) \/ Reserve(q) \/ Choose(q) \/ Decode(q) \/ Finish(q)
         \/ Release(q) \/ Abort(q)
         \/ \E i \in Full[q] : EarlyTransfer(q, i)
         \/ \E i \in ItemsOf(q) : StartRead(q, i)
         \/ \E i \in ItemsOf(q) : StartGet(q, i)
         \/ \E i \in ItemsOf(q) : Recompute(q, i)
  PROVE  IndInv'
  BY StepRoute, StepCompute, StepEarlyTransfer, StepAbandon, StepReserve, StepChoose, StepDecode,
     StepFinish, StepRelease, StepAbort, StepStartRead, StepStartGet, StepRecompute

THEOREM Step == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE \E q \in Requests :
               \/ Route(q) \/ Compute(q) \/ Abandon(q) \/ Reserve(q) \/ Choose(q) \/ Decode(q) \/ Finish(q)
               \/ Release(q) \/ Abort(q)
               \/ \E i \in Full[q] : EarlyTransfer(q, i)
               \/ \E i \in ItemsOf(q) : StartRead(q, i)
               \/ \E i \in ItemsOf(q) : StartGet(q, i)
               \/ \E i \in ItemsOf(q) : Recompute(q, i)
    BY <1>1, PlaneStepRequest
  <1>2. CASE \E t \in xfers : \E j \in Ranks : Span(t, j)
    BY <1>2, StepSpan
  <1>3. CASE \E t \in xfers : Ack(t) \/ Fail(t) \/ FinishGet(t)
    BY <1>3, StepAck, StepFail, StepFinishGet
  <1>4. CASE \E q \in Requests, f \in Frames : Expire(q, f)
    BY <1>4, StepExpire
  <1>5. CASE StartMove \/ \E m \in moves : FinishMove(m)
    BY <1>5, StepStartMove, StepFinishMove
  <1>6. CASE \/ \E f \in Frames : EvictFrame(f)
             \/ \E h \in Slots : EvictSlot(h)
             \/ \E k \in Keys, l \in Layouts : EvictStore(k, l)
    BY <1>6, StepEvictFrame, StepEvictSlot, StepEvictStore
  <1>7. CASE \/ \E r \in Replicas : Report(r) \/ Restart(r)
             \/ Events
    BY <1>7, StepKnown
  <1>8. CASE Environment
    BY <1>8, StepEnvironment
  <1>9. CASE UNCHANGED vars
    BY <1>9, Stutter
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next, Plane

THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY Step
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe == Spec => []Safety
  <1>1. IndInv => Safety
    BY InvSafe
  <1> QED
    BY <1>1, Invariant, PTL

-----------------------------------------------------------------------------
(* G1: no step of the data plane changes a role or a seed; only the        *)
(* environment's switches do, and each counts itself.                      *)
Config == (role' # role \/ seed' # seed) => switches' = switches + 1

LEMMA PlaneConfig ==
  ASSUME Plane
  PROVE  role' = role /\ seed' = seed
  <1>1. CASE \E q \in Requests : Route(q) \/ Compute(q) \/ Abandon(q) \/ Reserve(q) \/ Choose(q)
    BY <1>1 DEF Route, Compute, Abandon, Reserve, Choose, env
  <1>2. CASE \E q \in Requests : Decode(q) \/ Finish(q) \/ Release(q) \/ Abort(q)
    BY <1>2 DEF Decode, Finish, Release, Abort, env
  <1>3. CASE \E q \in Requests : (\E i \in Full[q] : EarlyTransfer(q, i)) \/ (\E i \in ItemsOf(q) :
               StartRead(q, i) \/ StartGet(q, i) \/ Recompute(q, i))
    BY <1>3 DEF EarlyTransfer, StartRead, StartGet, Recompute, env
  <1>4. CASE \E t \in xfers : (\E j \in Ranks : Span(t, j)) \/ Ack(t) \/ Fail(t)
                             \/ FinishGet(t)
    BY <1>4 DEF Span, Ack, Fail, FinishGet, env
  <1>5. CASE \/ \E q \in Requests, f \in Frames : Expire(q, f)
             \/ StartMove \/ \E m \in moves : FinishMove(m)
    BY <1>5 DEF Expire, StartMove, FinishMove, env
  <1>6. CASE \/ \E f \in Frames : EvictFrame(f)
             \/ \E h \in Slots : EvictSlot(h)
             \/ \E k \in Keys, l \in Layouts : EvictStore(k, l)
             \/ \E r \in Replicas : Report(r) \/ Restart(r)
             \/ Events
    BY <1>6 DEF EvictFrame, EvictSlot, EvictStore, Report, Restart, Events, env
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Plane

LEMMA NextConfig == [Next]_vars => [Config]_vars
  <1> SUFFICES ASSUME [Next]_vars PROVE [Config]_vars
    OBVIOUS
  <1>1. CASE Plane
    BY <1>1, PlaneConfig DEF Config
  <1>2. CASE Environment
    BY <1>2 DEF Environment, RoleSwitch, EpochSwitch, Config
  <1>3. CASE UNCHANGED vars
    BY <1>3 DEF vars, env
  <1> QED
    BY <1>1, <1>2, <1>3 DEF Next

THEOREM ConfigGuarantee == Spec => ConfigUntouched
  <1>1. [][Next]_vars => [][Config]_vars
    BY NextConfig, PTL
  <1> QED
    BY <1>1 DEF Spec, ConfigUntouched, Config
=============================================================================
