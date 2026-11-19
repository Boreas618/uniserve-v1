---------------------------- MODULE PlaneFinality ----------------------------
(* D8 Finality: a routed request ends, whatever the directory states. A     *)
(* stale account makes a pull miss or a move skip, and the decode computes  *)
(* what was missed; it never stops a handoff. Checked under weak fairness   *)
(* of each request's own steps, a lease's expiry among them; the            *)
(* environment, cancellation, a transport's failure, the start of a move   *)
(* and reports need no fairness. Room for a request's pages across        *)
(* replicas comes from the model's own steps (log.md entries 22 to 25):     *)
(* the decode reserves only after the prefill computed, and the prefill's   *)
(* hold passes with the lend's lease, so two requests routed across each    *)
(* other never each hold the page the other needs; within one replica, the  *)
(* scheduler's admission gives it.                                          *)
EXTENDS PlaneSafety

Steps(q) ==
    \/ Compute(q) \/ Reserve(q) \/ Choose(q) \/ Decode(q) \/ Finish(q) \/ Release(q)
    \/ \E i \in ItemsOf(q) : StartPush(q, i) \/ StartRead(q, i) \/ StartGet(q, i) \/ Recompute(q, i)
    \/ \E t \in xfers : t.q = q /\ (FinishPush(t) \/ Ack(t) \/ FinishGet(t) \/ \E j \in Ranks : Span(t, j))
    \/ \E f \in Frames : Expire(q, f)

(* Moves in flight end, so the pages they hold are given back.              *)
Ends == \E m \in moves : FinishMove(m)

(* A device page nobody uses, leases or holds is evicted in the end: what   *)
(* the buffer pool does when an allocation needs room (it evicts unpinned   *)
(* cached blocks in its installed order).                                   *)
Evicts == \E f \in Frames : EvictFrame(f)

FairSpec == Spec /\ (\A q \in Requests : WF_vars(Steps(q))) /\ WF_vars(Ends) /\ WF_vars(Evicts)

Finality == \A q \in Requests : phase[q] = "routed" ~> phase[q] = "done"

(* The prefill's pages are released once the request has ended.             *)
Released == \A q \in Requests : phase[q] = "done" /\ pstate[q] = "computed" ~> pstate[q] = "released"
=============================================================================
