------------------------------ MODULE Scheduler ------------------------------
(***************************************************************************)
(* The core scheduler (`core/src/scheduler.rs`): the bookkeeping of the    *)
(* step loop between the schedule package in effect and the groups' ranks. *)
(*                                                                         *)
(* The scheduler holds, per request, the positions the model stated for    *)
(* its next step (`pending`, a `Demand`), the group its steps in flight    *)
(* run on and their number, and the steps in a row it was ready and passed *)
(* over; per group, the batches in flight, oldest first, each under the    *)
(* step of the decision that launched it. Each step it lends the package   *)
(* a decision (`Scheduler::decide`): the ready requests and the groups     *)
(* with room are its candidates, and an answer is made of picks of them    *)
(* (`Formed`), so only `Check`'s numeric part and the group a request's    *)
(* steps run on are judged. An accepted answer launches under the next     *)
(* step; a group's oldest batch ends only on a report naming that batch's  *)
(* step. A launch consumes the statement it used: the request is ready     *)
(* again only once the model states its next step.                         *)
(*                                                                         *)
(* The environment is the model (`Demand`), the request records           *)
(* (`Dropped`), the package (`Answer`, `PickRefused`) and the ranks        *)
(* (`Finish`); a recorded trace replayed out of order, or a backend that   *)
(* took a timeout for an end, gives the reports that answer nothing        *)
(* (`FinishStale`), which change nothing but the count of refusals. An     *)
(* answer of another decision is no value of this one's type, so it is no  *)
(* action here. `Tick` sets only the clock, which no judgment reads, so it *)
(* is a stutter here. Each hazard is switched on by its name in `Hazards`. *)
(*                                                                         *)
(* While it forms a step, the package may ask whether the scheduler        *)
(* accepts one more piece of work beside the work it holds so far         *)
(* (`Scheduler::accepts`, `Accepts`). The query changes nothing, so it is  *)
(* no action; `Incremental` (`SchedulerCore.tla`) states that it agrees    *)
(* with the decision's judgment of the whole step (`Accepted`).            *)
(*                                                                         *)
(* The watchdog counts a step against a request only while it is `Ready`:  *)
(* a request stated no positions, or not stated, is no schedule's fault.   *)
(* The base states a request from its first call on, once it runs; a       *)
(* request that waits for its admission is judged by the base alone, by    *)
(* the time it had room and was left out (`KvScheduler.tla` counts only    *)
(* running requests ready).                                                *)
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
    MaxSteps,       \* the decisions made at most (the step counter's bound)
    MaxRefused,     \* the refusal counter's bound
    Answers,        \* the answers a package may give: sequences of batches
    Hazards         \* the hazards switched on, by name

\* No group: not a group id.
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
    step,       \* the step the next decision launches under
    refused,    \* responses that answered nothing
    fresh,      \* [Requests -> BOOLEAN]: a statement waits that no launch consumed (history)
    h           \* history the properties read; no guard reads it

vars == <<known, pending, group, inflight, idle, queue, step, refused, fresh, h>>

Init ==
    /\ known = {}
    /\ pending = [r \in Requests |-> 0]
    /\ group = [r \in Requests |-> None]
    /\ inflight = [r \in Requests |-> 0]
    /\ idle = [r \in Requests |-> 0]
    /\ queue = [g \in Groups |-> <<>>]
    /\ step = 0
    /\ refused = 0
    /\ fresh = [r \in Requests |-> FALSE]
    /\ h = [stalled |-> FALSE, refusedAnswer |-> FALSE, launched |-> FALSE,
            unlent |-> FALSE, restated |-> FALSE, wrongEnd |-> FALSE, dropped |-> FALSE]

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

Refuse == refused' = IF refused < MaxRefused THEN refused + 1 ELSE refused

(***************************************************************************)
(* The model states a request's next step; the request records drop it.  *)
(***************************************************************************)
Demand(r, p) ==
    /\ known' = known \cup {r}
    /\ pending' = [pending EXCEPT ![r] = p]
    /\ fresh' = [fresh EXCEPT ![r] = p > 0]
    /\ UNCHANGED <<group, inflight, idle, queue, step, refused, h>>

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
    /\ UNCHANGED <<step, refused>>

(***************************************************************************)
(* The step's decision (`Scheduler::decide`) and its answer               *)
(* (`Scheduler::check`).                                                   *)
(***************************************************************************)
WorkAt(ans, i, k) == ans[i].work[k]
Slots(ans) == UNION {{<<i, k>> : k \in 1..Len(ans[i].work)} : i \in 1..Len(ans)}
Mentioned(ans, r) == \E s \in Slots(ans) : WorkAt(ans, s[1], s[2]).req = r
TotalTokens(ans) == SumSeq(ans, LAMBDA b : SumSeq(b.work, LAMBDA w : w.tokens))
TotalWorks(ans) == SumSeq(ans, LAMBDA b : Len(b.work))

\* The answers the step's decision admits: made of picks of its candidates, the groups with room
\* and the ready requests (`Scheduler::candidates`), each named once (a pick is not `Copy`), each
\* work of at least one token (`NonZeroU32`). Hazards `NoDepth` and `NoWindow` lend a group
\* without room and a request without room in its window.
Lent(ans) ==
    /\ ans \in Seq(BatchRecs)
    /\ \A i \in 1..Len(ans) :
          /\ "NoDepth" \in Hazards \/ FreeIn(queue, ans[i].group)
    /\ \A i, j \in 1..Len(ans) : i # j => ans[i].group # ans[j].group
    /\ \A s \in Slots(ans) :
          LET w == WorkAt(ans, s[1], s[2]) IN
          /\ w.req \in known
          /\ pending[w.req] > 0
          /\ "NoWindow" \in Hazards \/ inflight[w.req] < CallWindow
          /\ IF group[w.req] = None THEN AnyFreeIn(queue) ELSE FreeIn(queue, group[w.req])
          /\ 1 <= w.tokens
    /\ \A s, t \in Slots(ans) : s # t => WorkAt(ans, s[1], s[2]).req # WorkAt(ans, t[1], t[2]).req

\* The same, of the candidates the decision lends without any hazard: what R1 holds launches to.
Formed(ans) ==
    /\ ans \in Seq(BatchRecs)
    /\ \A i \in 1..Len(ans) : FreeIn(queue, ans[i].group)
    /\ \A i, j \in 1..Len(ans) : i # j => ans[i].group # ans[j].group
    /\ \A s \in Slots(ans) :
          LET w == WorkAt(ans, s[1], s[2]) IN
          /\ Ready(w.req)
          /\ 1 <= w.tokens
    /\ \A s, t \in Slots(ans) : s # t => WorkAt(ans, s[1], s[2]).req # WorkAt(ans, t[1], t[2]).req

\* What `Scheduler::check` judges of a lent answer: every piece of work of a request whose steps
\* in flight run on another group is refused (`Pinned`), and so is one of more than `pending`
\* tokens (`BeyondPending`), or a step beyond the budget (`BeyondBudget`).
Check(ans) ==
    /\ \A s \in Slots(ans) :
          LET w == WorkAt(ans, s[1], s[2]) IN
          /\ group[w.req] \in {None, ans[s[1]].group}
          /\ w.tokens <= pending[w.req]
    /\ TotalTokens(ans) <= TokenBudget
    /\ TotalWorks(ans) <= RequestBudget

\* The decision accepts `ans` (`spec_accepted`): an answer of its candidates that `Check` passes,
\* judged without any hazard.
Accepted(ans) == Formed(ans) /\ Check(ans)

(***************************************************************************)
(* One more piece of work judged against the step under formation         *)
(* (`Scheduler::accepts`, a pure query of the state).                      *)
(***************************************************************************)
\* The step `prop` holds a batch of group `g`.
Holds(prop, g) == \E i \in 1..Len(prop) : prop[i].group = g

\* The steps `prop` with work `w` added on group `g` (`spec_proposed`): appended to a batch of `g`
\* the step holds, else a batch of its own after the others.
Trials(prop, g, w) ==
    IF Holds(prop, g)
    THEN {[prop EXCEPT ![i] = [group |-> g, work |-> Append(prop[i].work, w)]] :
             i \in {j \in 1..Len(prop) : prop[j].group = g}}
    ELSE {Append(prop, [group |-> g, work |-> <<w>>])}

\* Whether the scheduler accepts work `w` on group `g` beside the step `prop`, judged in the order
\* `Scheduler::accepts` judges it: the group (held by the step, or lent), the request (lent and not
\* named yet), the token count, `Pinned`, `BeyondPending`, and the budget over the step's totals.
\* Hazard `Twice` leaves out whether the step names the request already.
Accepts(prop, g, w) ==
    /\ Holds(prop, g) \/ FreeIn(queue, g)
    /\ Ready(w.req)
    /\ "Twice" \in Hazards \/ ~Mentioned(prop, w.req)
    /\ 1 <= w.tokens
    /\ group[w.req] \in {None, g}
    /\ w.tokens <= pending[w.req]
    /\ TotalTokens(prop) + w.tokens <= TokenBudget
    /\ TotalWorks(prop) + 1 <= RequestBudget

\* The batch of an answer that names `r`, and the requests a group's batch names.
GroupOf(ans, r) == ans[(CHOOSE s \in Slots(ans) : WorkAt(ans, s[1], s[2]).req = r)[1]].group
LaunchesOn(ans, g) == \E i \in 1..Len(ans) : ans[i].group = g /\ Len(ans[i].work) > 0
MembersOn(ans, g) ==
    {WorkAt(ans, s[1], s[2]).req : s \in {t \in Slots(ans) : ans[t[1]].group = g}}

\* Watchdog counter step, capped at `Stall + 1` so the model stays finite.
IncIdle(n) == IF n <= Stall THEN n + 1 ELSE n

\* An accepted answer of the step's decision, launching under `step`. Hazard `KeepPending` leaves
\* the statement a launch used; hazard `NoWatchdog` never faults a schedule that passes a ready
\* request over; hazard `NoCheck` accepts every lent answer unjudged.
Answer(ans) ==
    /\ step < MaxSteps
    /\ Lent(ans)
    /\ "NoCheck" \in Hazards \/ Check(ans)
    /\ step' = step + 1
    /\ queue' = [g \in Groups |->
                    IF LaunchesOn(ans, g)
                    THEN Append(queue[g], [step |-> step, members |-> MembersOn(ans, g)])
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
                !.unlent = @ \/ ~Formed(ans),
                !.restated = @ \/ \E r \in Requests : Mentioned(ans, r) /\ ~fresh[r]]
    /\ UNCHANGED <<known, refused>>

\* A lent answer `Check` refuses: refused whole, no step spent.
PickRefused(ans) ==
    /\ Lent(ans)
    /\ "NoCheck" \notin Hazards
    /\ ~Check(ans)
    /\ h' = [h EXCEPT !.refusedAnswer = TRUE]
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, step, refused, fresh>>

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
    /\ UNCHANGED <<known, pending, idle, step, refused, fresh>>

\* A report of a batch that is not the oldest in flight on its group: counted, nothing changes.
FinishStale(s, g) ==
    /\ s <= step
    /\ ~(queue[g] # <<>> /\ Head(queue[g]).step = s)
    /\ "AnyFinish" \notin Hazards \/ queue[g] = <<>>
    /\ Refuse
    /\ UNCHANGED <<known, pending, group, inflight, idle, queue, step, fresh, h>>

Next ==
    \/ \E r \in Requests, p \in 0..MaxPending : Demand(r, p)
    \/ \E r \in Requests : Dropped(r)
    \/ \E ans \in Answers : Answer(ans)
    \/ \E ans \in Answers : PickRefused(ans)
    \/ \E s \in 0..step, g \in Groups : Finish(s, g)
    \/ \E s \in 0..step, g \in Groups : FinishStale(s, g)

Spec == Init /\ [][Next]_vars

=============================================================================
