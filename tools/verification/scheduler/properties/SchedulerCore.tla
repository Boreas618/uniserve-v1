---------------------------- MODULE SchedulerCore ----------------------------
(***************************************************************************)
(* Properties of the core scheduler (`model/Scheduler.tla`).               *)
(*                                                                         *)
(* - C1 `Depth`: a group has at most `QueueDepth` batches in flight.       *)
(* - C2 `Window`: a request has at most `CallWindow` steps in flight.      *)
(* - C3 `Isolation`: a request's steps in flight all run on one group,     *)
(*   whose queue names it in exactly that many batches, and a request the  *)
(*   scheduler does not hold has nothing in flight and no statement.       *)
(* - C4 `Order`: a group's batches in flight ascend by step, and every     *)
(*   step lies below the next decision's.                                  *)
(* - R1 `FromCandidates`: an accepted answer names only candidates the     *)
(*   decision lent: groups with room and ready requests, each once.        *)
(* - R2 `InOrder`: an end is accepted only of the batch it names, the      *)
(*   oldest in flight on its group.                                        *)
(* - R3 `Stated`: a launch consumes a statement the model made since the   *)
(*   request's last launch.                                                *)
(* - S2 `Watchdog`: a ready request passed over more than `Stall` steps in *)
(*   a row faults the schedule (`Stalled`).                                *)
(* - R4 `Incremental`: the judgment of one more piece of work against the  *)
(*   step under formation (`Accepts`) agrees with the decision's judgment  *)
(*   of the whole step: a refused piece makes every step holding it one    *)
(*   the decision refuses, and an accepted piece added to a step the       *)
(*   decision accepts gives a step it accepts.                             *)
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
    /\ refused \in Nat
    /\ fresh \in [Requests -> BOOLEAN]
    /\ h \in [stalled : BOOLEAN, refusedAnswer : BOOLEAN, launched : BOOLEAN,
              unlent : BOOLEAN, restated : BOOLEAN, wrongEnd : BOOLEAN, dropped : BOOLEAN]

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
    \A g \in Groups :
        /\ \A i, j \in 1..Len(queue[g]) : i < j => queue[g][i].step < queue[g][j].step
        /\ \A i \in 1..Len(queue[g]) : queue[g][i].step < step

FromCandidates == ~h.unlent

InOrder == ~h.wrongEnd

Stated == ~h.restated

Watchdog == (\E r \in Requests : idle[r] > Stall) => h.stalled

\* R4 of one step `prop`, group `g` and work `w` (`Scheduler::accepts`' postcondition).
IncrementalAt(prop, g, w) ==
    \A trial \in Trials(prop, g, w) :
        /\ ~Accepts(prop, g, w) => ~Accepted(trial)
        /\ Accepts(prop, g, w) /\ Accepted(prop) => Accepted(trial)

\* The pieces of work TLC asks about: every request, up to one token more than a statement holds.
Probes == [req : Requests, tokens : 0..(MaxPending + 1)]

\* R4 over the answers of the configuration, taken as the steps a package forms.
Incremental == \A prop \in Answers, g \in Groups, w \in Probes : IncrementalAt(prop, g, w)

Safety ==
    /\ Depth
    /\ Window
    /\ Isolation
    /\ Order
    /\ FromCandidates
    /\ InOrder
    /\ Stated
    /\ Watchdog
    /\ Incremental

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
\* R4 is not vacuous: a piece of work is accepted beside a step the decision accepts, and work of
\* a ready request is refused beside such a step for what the step already holds (the request,
\* the budget) or for what no candidate states (`Pinned`, `BeyondPending`).
NoAccepted ==
    ~\E prop \in Answers, g \in Groups, w \in Probes : Accepted(prop) /\ Accepts(prop, g, w)
NoRefusedWork ==
    ~\E prop \in Answers, g \in Groups, w \in Probes :
        /\ Accepted(prop)
        /\ Ready(w.req) /\ 1 <= w.tokens /\ FreeIn(queue, g)
        /\ ~Accepts(prop, g, w)
=============================================================================
