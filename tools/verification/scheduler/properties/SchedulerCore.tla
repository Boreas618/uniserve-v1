---------------------------- MODULE SchedulerCore ----------------------------
(***************************************************************************)
(* Properties of the core scheduler (`model/Scheduler.tla`).               *)
(*                                                                         *)
(* - C1 `Depth`: a group has at most `QueueDepth` batches in flight.       *)
(* - C2 `Window`: a request has at most `CallWindow` steps in flight.      *)
(* - C3 `Isolation`: a request's steps in flight all run on one group,     *)
(*   whose queue names it in exactly that many batches, and a request the  *)
(*   scheduler does not hold has nothing in flight and no statement.       *)
(* - C4 `Order`: a group's batches in flight ascend by step, every step    *)
(*   lies below the next question's, and an open question is the one      *)
(*   asked last.                                                           *)
(* - R1 `AnsweredAsked`: an answer is accepted only to the open question.  *)
(* - R2 `InOrder`: an end is accepted only of the batch it names, the      *)
(*   oldest in flight on its group.                                        *)
(* - R3 `Stated`: a launch consumes a statement the model made since the   *)
(*   request's last launch.                                                *)
(* - S2 `Watchdog`: a ready request passed over more than `Stall` steps in *)
(*   a row faults the schedule (`Stalled`).                                *)
(***************************************************************************)
EXTENDS Scheduler

TypeOK ==
    /\ known \subseteq Requests
    /\ pending \in [Requests -> Nat]
    /\ group \in [Requests -> Groups \cup {None}]
    /\ inflight \in [Requests -> Nat]
    /\ idle \in [Requests -> Nat]
    /\ queue \in [Groups -> Seq(Flights)]
    /\ step \in Nat
    /\ asked \in Nat \cup {None}
    /\ refused \in Nat
    /\ fresh \in [Requests -> BOOLEAN]
    /\ h \in [stalled : BOOLEAN, refusedAnswer : BOOLEAN, launched : BOOLEAN,
              unasked : BOOLEAN, restated : BOOLEAN, wrongEnd : BOOLEAN, dropped : BOOLEAN]

\* The batches of `q` that name `r`.
Count(q, r) == SumSeq(q, LAMBDA b : IF r \in b.members THEN 1 ELSE 0)

Depth == \A g \in Groups : Len(queue[g]) <= QueueDepth

Window == \A r \in Requests : inflight[r] <= CallWindow

Isolation ==
    \A r \in Requests :
        /\ (group[r] = None) <=> (inflight[r] = 0)
        /\ \A g \in Groups : Count(queue[g], r) = (IF group[r] = g THEN inflight[r] ELSE 0)
        /\ r \notin known => pending[r] = 0 /\ group[r] = None /\ idle[r] = 0

Order ==
    /\ \A g \in Groups :
          /\ \A i, j \in 1..Len(queue[g]) : i < j => queue[g][i].step < queue[g][j].step
          /\ \A i \in 1..Len(queue[g]) : queue[g][i].step < step
    /\ asked # None => /\ asked + 1 = step
                       /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < asked

AnsweredAsked == ~h.unasked

InOrder == ~h.wrongEnd

Stated == ~h.restated

Watchdog == (\E r \in Requests : idle[r] > Stall) => h.stalled

Safety ==
    /\ Depth
    /\ Window
    /\ Isolation
    /\ Order
    /\ AnsweredAsked
    /\ InOrder
    /\ Stated
    /\ Watchdog

(***************************************************************************)
(* Witnesses of reachability: each must be violated in a configuration.    *)
(***************************************************************************)
NoLaunch == ~h.launched
NoRefusedAnswer == ~h.refusedAnswer
NoStalled == ~h.stalled
NoRefusal == refused = 0
NoPipelined == \A r \in Requests : inflight[r] <= 1
NoFullGroup == \A g \in Groups : Len(queue[g]) < QueueDepth
NoDrop == ~h.dropped
=============================================================================
