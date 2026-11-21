------------------------------ MODULE Scheduler ------------------------------
(***************************************************************************)
(* The core scheduler (`core/src/scheduler.rs`): the bookkeeping of the    *)
(* step loop between the schedule package in effect and the groups' ranks. *)
(*                                                                         *)
(* The scheduler holds, per request, the positions the model stated for    *)
(* its next step (`pending`, a `Demand`), the group its steps in flight    *)
(* run on and their number, and the steps in a row it was ready and passed *)
(* over; per group, the batches in flight, oldest first, each under the    *)
(* step whose answer launched it. It asks the package a question when none *)
(* is open and a request is ready (`asked`), accepts an answer to the open *)
(* question only, and only if `Check` holds of it, and ends a group's      *)
(* oldest batch only on a report naming that batch's step. A launch        *)
(* consumes the statement it used: the request is ready again only once    *)
(* the model states its next step.                                         *)
(*                                                                         *)
(* The environment is the model (`Demand`), the request records           *)
(* (`Dropped`), the step clock (`Tick`), the package (`Answer`,            *)
(* `PickRefused`) and the ranks (`Finish`); a recorded trace replayed out  *)
(* of order, or a backend that took a timeout for an end, gives the        *)
(* responses that answer nothing (`PickStale`, `FinishStale`), which       *)
(* change nothing but the count of refusals. Each hazard is switched on by *)
(* its name in `Hazards`.                                                  *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, SeqOps

CONSTANTS
    Requests,       \* the request ids
    Groups,         \* the group ids
    QueueDepth,     \* the most batches a group has in flight
    CallWindow,     \* the most steps a request has in flight
    TokenBudget,    \* the most tokens of one step
    RequestBudget,  \* the most pieces of work of one step
    Stall,          \* the steps in a row a ready request may be passed over
    MaxPending,     \* the most positions a statement names
    MaxSteps,       \* the questions asked at most (the step counter's bound)
    MaxRefused,     \* the refusal counter's bound
    Answers,        \* the answers a package may give: sequences of batches
    Hazards         \* the hazards switched on, by name

\* No group, no open question: not a group id nor a step.
None == -1

\* A piece of work and a batch, as a package answers them.
Works == [req : Requests, tokens : Nat]
BatchRecs == [group : Groups, work : Seq(Works)]
\* A batch in flight on a group: the step that launched it and the requests it names.
Flights == [step : Nat, members : SUBSET Requests]

VARIABLES
    known,      \* the requests the scheduler holds
    pending,    \* [Requests -> Nat]: positions stated for the next step, 0 once consumed
    group,      \* [Requests -> Groups \cup {None}]: where its steps in flight run
    inflight,   \* [Requests -> Nat]: its steps in flight
    idle,       \* [Requests -> Nat]: steps in a row it was ready and passed over
    queue,      \* [Groups -> Seq(Flights)]: each group's batches in flight, oldest first
    step,       \* the step the next question names
    asked,      \* the step of the open question, or None
    refused,    \* responses that answered nothing
    fresh,      \* [Requests -> BOOLEAN]: a statement waits that no launch consumed (history)
    h           \* history the properties read; no guard reads it

vars == <<known, pending, group, inflight, idle, queue, step, asked, refused, fresh, h>>

Init ==
    /\ known = {}
    /\ pending = [r \in Requests |-> 0]
    /\ group = [r \in Requests |-> None]
    /\ inflight = [r \in Requests |-> 0]
    /\ idle = [r \in Requests |-> 0]
    /\ queue = [g \in Groups |-> <<>>]
    /\ step = 0
    /\ asked = None
    /\ refused = 0
    /\ fresh = [r \in Requests |-> FALSE]
    /\ h = [stalled |-> FALSE, refusedAnswer |-> FALSE, launched |-> FALSE,
            unasked |-> FALSE, restated |-> FALSE, wrongEnd |-> FALSE, dropped |-> FALSE]

(***************************************************************************)
(* Readiness, judged on a state given by its parts.                        *)
(***************************************************************************)
FreeIn(qu, g) == Len(qu[g]) < QueueDepth
AnyFreeIn(qu) == \E g \in Groups : FreeIn(qu, g)

\* A request is ready: it runs, a statement waits, its window has room, and a group where its
\* next step may run has room (the group of its steps in flight, else any).
ReadyIn(kn, pe, gr, inf, qu, r) ==
    /\ r \in kn
    /\ pe[r] > 0
    /\ inf[r] < CallWindow
    /\ IF gr[r] = None THEN AnyFreeIn(qu) ELSE FreeIn(qu, gr[r])

Ready(r) == ReadyIn(known, pending, group, inflight, queue, r)

\* `Ask`, folded into every input but an answer: the question of the next step is put when none
\* is open and a request is ready in the state the input left.
AskIn(kn, pe, gr, inf, qu) ==
    IF asked = None /\ step < MaxSteps /\ \E r \in Requests : ReadyIn(kn, pe, gr, inf, qu, r)
    THEN asked' = step /\ step' = step + 1
    ELSE UNCHANGED <<asked, step>>

Refuse == refused' = IF refused < MaxRefused THEN refused + 1 ELSE refused

(***************************************************************************)
(* The model states a request's next step; the request records drop it;   *)
(* the step clock ticks.                                                   *)
(***************************************************************************)
Demand(r, p) ==
    /\ known' = known \cup {r}
    /\ pending' = [pending EXCEPT ![r] = p]
    /\ fresh' = [fresh EXCEPT ![r] = p > 0]
    /\ AskIn(known', pending', group, inflight, queue)
    /\ UNCHANGED <<group, inflight, idle, queue, refused, h>>

\* The request leaves the table and every batch in flight; its batches end without it.
Dropped(r) ==
    /\ known' = known \ {r}
    /\ pending' = [pending EXCEPT ![r] = 0]
    /\ group' = [group EXCEPT ![r] = None]
    /\ inflight' = [inflight EXCEPT ![r] = 0]
    /\ idle' = [idle EXCEPT ![r] = 0]
    /\ fresh' = [fresh EXCEPT ![r] = FALSE]
    /\ queue' = [g \in Groups |->
                    [i \in 1..Len(queue[g]) |-> [queue[g][i] EXCEPT !.members = @ \ {r}]]]
    /\ h' = [h EXCEPT !.dropped = TRUE]
    /\ AskIn(known', pending', group', inflight', queue')
    /\ UNCHANGED refused

Tick ==
    /\ AskIn(known, pending, group, inflight, queue)
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, refused, fresh, h>>

(***************************************************************************)
(* The package's answer (`Scheduler::check`).                              *)
(***************************************************************************)
WorkAt(ans, i, k) == ans[i].work[k]
Slots(ans) == UNION {{<<i, k>> : k \in 1..Len(ans[i].work)} : i \in 1..Len(ans)}
Mentioned(ans, r) == \E s \in Slots(ans) : WorkAt(ans, s[1], s[2]).req = r
TotalTokens(ans) == SumSeq(ans, LAMBDA b : SumSeq(b.work, LAMBDA w : w.tokens))
TotalWorks(ans) == SumSeq(ans, LAMBDA b : Len(b.work))

\* What `Scheduler::check` accepts of an answer: every batch names a distinct group with room
\* (`NoGroup`); every piece of work a request held, with room in its window, whose steps in flight
\* run on the batch's group (`NoRequest`), of 1 to `pending` tokens (`NoTokens`,
\* `BeyondPending`); no request twice (`Twice`); within the budget (`BeyondBudget`). Hazards
\* `NoDepth` and `NoWindow` leave out the room of the group's queue and of the request's window.
Check(ans) ==
    /\ ans \in Seq(BatchRecs)
    /\ \A i \in 1..Len(ans) :
          /\ "NoDepth" \in Hazards \/ FreeIn(queue, ans[i].group)
    /\ \A i, j \in 1..Len(ans) : i # j => ans[i].group # ans[j].group
    /\ \A s \in Slots(ans) :
          LET w == WorkAt(ans, s[1], s[2]) IN
          /\ w.req \in known
          /\ "NoWindow" \in Hazards \/ inflight[w.req] < CallWindow
          /\ group[w.req] \in {None, ans[s[1]].group}
          /\ 1 <= w.tokens /\ w.tokens <= pending[w.req]
    /\ \A s, t \in Slots(ans) : s # t => WorkAt(ans, s[1], s[2]).req # WorkAt(ans, t[1], t[2]).req
    /\ TotalTokens(ans) <= TokenBudget
    /\ TotalWorks(ans) <= RequestBudget

\* The batch of an answer that names `r`, and the requests a group's batch names.
GroupOf(ans, r) == ans[(CHOOSE s \in Slots(ans) : WorkAt(ans, s[1], s[2]).req = r)[1]].group
LaunchesOn(ans, g) == \E i \in 1..Len(ans) : ans[i].group = g /\ Len(ans[i].work) > 0
MembersOn(ans, g) ==
    {WorkAt(ans, s[1], s[2]).req : s \in {t \in Slots(ans) : ans[t[1]].group = g}}

\* Watchdog counter step, capped at `Stall + 1` so the model stays finite.
IncIdle(n) == IF n <= Stall THEN n + 1 ELSE n

\* An accepted answer to the question of step `s`. Hazard `AnyStep` accepts an answer to any
\* step; hazard `KeepPending` leaves the statement a launch used; hazard `NoWatchdog` never
\* faults a schedule that passes a ready request over.
Answer(s, ans) ==
    /\ asked # None
    /\ "AnyStep" \in Hazards \/ s = asked
    /\ s <= step
    /\ Check(ans)
    /\ asked' = None
    /\ queue' = [g \in Groups |->
                    IF LaunchesOn(ans, g)
                    THEN Append(queue[g], [step |-> s, members |-> MembersOn(ans, g)])
                    ELSE queue[g]]
    /\ pending' = IF "KeepPending" \in Hazards THEN pending
                  ELSE [r \in Requests |-> IF Mentioned(ans, r) THEN 0 ELSE pending[r]]
    /\ group' = [r \in Requests |-> IF Mentioned(ans, r) THEN GroupOf(ans, r) ELSE group[r]]
    /\ inflight' = [r \in Requests |-> IF Mentioned(ans, r) THEN inflight[r] + 1 ELSE inflight[r]]
    /\ idle' = [r \in Requests |->
                   IF Ready(r) THEN (IF Mentioned(ans, r) THEN 0 ELSE IncIdle(idle[r]))
                   ELSE idle[r]]
    /\ fresh' = [r \in Requests |-> IF Mentioned(ans, r) THEN FALSE ELSE fresh[r]]
    /\ h' = [h EXCEPT
                !.stalled = @ \/ (/\ "NoWatchdog" \notin Hazards
                                  /\ \E r \in Requests :
                                        Ready(r) /\ ~Mentioned(ans, r) /\ IncIdle(idle[r]) > Stall),
                !.launched = @ \/ \E g \in Groups : LaunchesOn(ans, g),
                !.unasked = @ \/ s # asked,
                !.restated = @ \/ \E r \in Requests : Mentioned(ans, r) /\ ~fresh[r]]
    /\ UNCHANGED <<known, step, refused>>

\* An illegal answer to the open question: refused whole, the question closed.
PickRefused(ans) ==
    /\ asked # None
    /\ ~Check(ans)
    /\ asked' = None
    /\ h' = [h EXCEPT !.refusedAnswer = TRUE]
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, step, refused, fresh>>

\* An answer to a question no one put or one already answered: counted, nothing else changes.
PickStale(s) ==
    /\ s <= step
    /\ asked # s
    /\ Refuse
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, step, asked, fresh, h>>

(***************************************************************************)
(* The ranks report the end of a batch (`Launch::finished`).               *)
(***************************************************************************)
\* The end of group `g`'s oldest batch, which step `s` launched. Hazard `AnyFinish` takes the
\* report of any step for the end of the oldest batch.
Finish(s, g) ==
    /\ queue[g] # <<>>
    /\ "AnyFinish" \in Hazards \/ Head(queue[g]).step = s
    /\ LET done == Head(queue[g]).members
           ends(r) == r \in done /\ group[r] = g
       IN /\ queue' = [queue EXCEPT ![g] = Tail(@)]
          /\ inflight' = [r \in Requests |-> IF ends(r) THEN inflight[r] - 1 ELSE inflight[r]]
          /\ group' = [r \in Requests |->
                          IF ends(r) /\ inflight[r] = 1 THEN None ELSE group[r]]
          /\ h' = [h EXCEPT !.wrongEnd = @ \/ Head(queue[g]).step # s]
          /\ AskIn(known, pending, group', inflight', queue')
    /\ UNCHANGED <<known, pending, idle, refused, fresh>>

\* A report of a batch that is not the oldest in flight on its group: counted, nothing changes.
FinishStale(s, g) ==
    /\ s <= step
    /\ ~(queue[g] # <<>> /\ Head(queue[g]).step = s)
    /\ "AnyFinish" \notin Hazards \/ queue[g] = <<>>
    /\ Refuse
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, step, asked, fresh, h>>

Next ==
    \/ \E r \in Requests, p \in 0..MaxPending : Demand(r, p)
    \/ \E r \in Requests : Dropped(r)
    \/ Tick
    \/ \E s \in 0..step, ans \in Answers : Answer(s, ans)
    \/ \E ans \in Answers : PickRefused(ans)
    \/ \E s \in 0..step : PickStale(s)
    \/ \E s \in 0..step, g \in Groups : Finish(s, g)
    \/ \E s \in 0..step, g \in Groups : FinishStale(s, g)

Spec == Init /\ [][Next]_vars

=============================================================================
