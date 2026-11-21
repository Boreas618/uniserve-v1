------------------------------ MODULE CoreProof ------------------------------
(***************************************************************************)
(* TLAPS safety proof of the core scheduler (`model/Scheduler.tla`) for    *)
(* every answer a package may give and every response a backend may send:  *)
(*   THEOREM CoreInvariant == Spec => []CoreInv                            *)
(*   THEOREM CoreSafe      == Spec => []Safety  (C1 to C4, R1 to R3, S2)   *)
(* under `CoreDesign` (no hazard) and `CoreSizes`.                         *)
(***************************************************************************)
EXTENDS SchedulerCore, SeqOpsProof, TLAPS

CoreDesign == Hazards = {}

CoreSizes ==
    /\ Groups \subseteq Nat
    /\ QueueDepth \in Nat
    /\ CallWindow \in Nat
    /\ Stall \in Nat
    /\ MaxPending \in Nat
    /\ MaxSteps \in Nat
    /\ MaxRefused \in Nat

ASSUME CoreAssumptions == CoreDesign /\ CoreSizes

\* Every request a batch in flight names is held and pinned to the batch's group.
Members ==
    \A g \in Groups : \A i \in 1..Len(queue[g]) : \A r \in queue[g][i].members :
        r \in known /\ group[r] = g

\* A statement waits exactly while the model's stated positions are unconsumed.
FreshInv == \A r \in Requests : fresh[r] <=> pending[r] > 0

\* A request passed over beyond the bound faulted the schedule.
IdleInv == \A r \in Requests : idle[r] > Stall => h.stalled

Flags == ~h.unasked /\ ~h.restated /\ ~h.wrongEnd

CoreInv ==
    /\ TypeOK
    /\ Depth
    /\ Window
    /\ Isolation
    /\ Order
    /\ Members
    /\ FreshInv
    /\ IdleInv
    /\ Flags

\* A group's queue with request `x` taken out of every batch (`Dropped`).
Strip(q, x) == [i \in 1..Len(q) |-> [q[i] EXCEPT !.members = @ \ {x}]]

USE CoreAssumptions DEF CoreDesign, CoreSizes

-----------------------------------------------------------------------------
(* The batches of a queue that name a request.                             *)

LEMMA CountType ==
  ASSUME NEW q \in Seq(Flights), NEW r
  PROVE  Count(q, r) \in Nat
  <1> DEFINE F(b) == IF r \in b.members THEN 1 ELSE 0
  <1>1. \A x \in Flights : F(x) \in Nat OBVIOUS
  <1>2. SumSeq(q, F) \in Nat
    <2>1. HIDE DEF F
    <2> QED BY ONLY q \in Seq(Flights), <1>1, SumSeqNat
  <1> QED BY <1>2 DEF Count

LEMMA CountEmpty ==
  ASSUME NEW r
  PROVE  Count(<<>>, r) = 0
  <1> DEFINE F(b) == IF r \in b.members THEN 1 ELSE 0
  <1>1. SumSeq(<<>>, F) = 0
    <2>1. HIDE DEF F
    <2> QED BY ONLY SumSeqEmpty
  <1> QED BY <1>1 DEF Count

LEMMA CountAppend ==
  ASSUME NEW q \in Seq(Flights), NEW b \in Flights, NEW r
  PROVE  Count(Append(q, b), r) = Count(q, r) + (IF r \in b.members THEN 1 ELSE 0)
  <1> DEFINE F(x) == IF r \in x.members THEN 1 ELSE 0
  <1>1. SumSeq(Append(q, b), F) = SumSeq(q, F) + F(b)
    <2>1. HIDE DEF F
    <2> QED BY ONLY q \in Seq(Flights), b \in Flights, SumSeqAppend
  <1> QED BY <1>1 DEF Count

LEMMA CountTail ==
  ASSUME NEW q \in Seq(Flights), q # <<>>, NEW r
  PROVE  Count(q, r) = (IF r \in Head(q).members THEN 1 ELSE 0) + Count(Tail(q), r)
  <1> DEFINE P(s) == s # <<>> =>
                       Count(s, r) = (IF r \in Head(s).members THEN 1 ELSE 0) + Count(Tail(s), r)
  <1>1. P(<<>>) OBVIOUS
  <1>2. \A s \in Seq(Flights), e \in Flights : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(Flights), NEW e \in Flights, P(s)
                 PROVE  P(Append(s, e))
      OBVIOUS
    <2>1. Count(Append(s, e), r) = Count(s, r) + (IF r \in e.members THEN 1 ELSE 0)
      BY CountAppend
    <2>2. CASE s = <<>>
      <3>1. Head(Append(s, e)) = e /\ Tail(Append(s, e)) = <<>>
        BY <2>2, HeadTailAppend
      <3>2. Count(s, r) = 0 /\ Count(<<>>, r) = 0
        BY <2>2, CountEmpty
      <3> QED BY <2>1, <3>1, <3>2 DEF P
    <2>3. CASE s # <<>>
      <3>1. Head(Append(s, e)) = Head(s) /\ Tail(Append(s, e)) = Append(Tail(s), e)
        BY <2>3, HeadTailAppend
      <3>2. Tail(s) \in Seq(Flights)
        BY <2>3, HeadTailProperties
      <3>3. Count(Append(Tail(s), e), r) = Count(Tail(s), r) + (IF r \in e.members THEN 1 ELSE 0)
        BY <3>2, CountAppend
      <3>4. Count(s, r) = (IF r \in Head(s).members THEN 1 ELSE 0) + Count(Tail(s), r)
        BY <2>3 DEF P
      <3>5. Count(Tail(s), r) \in Nat /\ Count(s, r) \in Nat
        BY <3>2, CountType
      <3>6. Append(s, e) # <<>>
        BY AppendProperties
      <3> QED BY <2>1, <3>1, <3>3, <3>4, <3>5, <3>6 DEF P
    <2> QED BY <2>2, <2>3
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(Flights) : P(s)
    BY ONLY <1>1, <1>2, SequencesInductionAppend
  <1> QED BY <1>4 DEF P

LEMMA CountZero ==
  ASSUME NEW q \in Seq(Flights), NEW r
  PROVE  Count(q, r) = 0 <=> \A i \in 1..Len(q) : r \notin q[i].members
  <1> DEFINE P(s) == Count(s, r) = 0 <=> \A i \in 1..Len(s) : r \notin s[i].members
  <1>1. P(<<>>)
    BY CountEmpty DEF P
  <1>2. \A s \in Seq(Flights), e \in Flights : P(s) => P(Append(s, e))
    <2> SUFFICES ASSUME NEW s \in Seq(Flights), NEW e \in Flights, P(s)
                 PROVE  P(Append(s, e))
      OBVIOUS
    <2>1. Count(Append(s, e), r) = Count(s, r) + (IF r \in e.members THEN 1 ELSE 0)
      BY CountAppend
    <2>2. Count(s, r) \in Nat
      BY CountType
    <2>3. Len(Append(s, e)) = Len(s) + 1
          /\ \A i \in 1..Len(s) : Append(s, e)[i] = s[i]
          /\ Append(s, e)[Len(s) + 1] = e
          /\ Len(s) \in Nat
      BY AppendProperties
    <2>4. Count(s, r) = 0 <=> \A i \in 1..Len(s) : r \notin s[i].members
      BY DEF P
    <2>5. Count(Append(s, e), r) = 0 <=> (Count(s, r) = 0 /\ r \notin e.members)
      BY <2>1, <2>2
    <2>6. (\A i \in 1..Len(Append(s, e)) : r \notin Append(s, e)[i].members)
          <=> ((\A i \in 1..Len(s) : r \notin s[i].members) /\ r \notin e.members)
      <3>1. 1..Len(Append(s, e)) = (1..Len(s)) \cup {Len(s) + 1}
        BY <2>3
      <3> QED BY <2>3, <3>1
    <2> QED BY <2>4, <2>5, <2>6 DEF P
  <1>3. HIDE DEF P
  <1>4. \A s \in Seq(Flights) : P(s)
    BY ONLY <1>1, <1>2, SequencesInductionAppend
  <1> QED BY <1>4 DEF P

LEMMA StripProps ==
  ASSUME NEW q \in Seq(Flights), NEW x
  PROVE  /\ Strip(q, x) \in Seq(Flights)
         /\ Len(Strip(q, x)) = Len(q)
         /\ \A i \in 1..Len(q) : /\ Strip(q, x)[i].step = q[i].step
                                 /\ Strip(q, x)[i].members = q[i].members \ {x}
  <1>1. Len(q) \in Nat BY LenProperties
  <1>2. \A i \in 1..Len(q) : q[i] \in Flights BY ElementOfSeq
  <1>3. \A i \in 1..Len(q) : [q[i] EXCEPT !.members = @ \ {x}] \in Flights
    BY <1>2 DEF Flights
  <1>4. Strip(q, x) \in [1..Len(q) -> Flights]
    BY <1>3 DEF Strip
  <1>5. Strip(q, x) \in Seq(Flights)
    BY <1>1, <1>4, SeqDef
  <1> QED BY <1>1, <1>2, <1>5, LenProperties DEF Strip, Flights

LEMMA CountStrip ==
  ASSUME NEW q \in Seq(Flights), NEW x, NEW r
  PROVE  Count(Strip(q, x), r) = IF r = x THEN 0 ELSE Count(q, r)
  <1>0. /\ Strip(q, x) \in Seq(Flights)
        /\ Len(Strip(q, x)) = Len(q)
        /\ \A i \in 1..Len(q) : Strip(q, x)[i].members = q[i].members \ {x}
    BY StripProps
  <1>1. CASE r = x
    <2>1. \A i \in 1..Len(Strip(q, x)) : r \notin Strip(q, x)[i].members
      BY <1>0, <1>1
    <2> QED BY <1>0, <1>1, <2>1, CountZero
  <1>2. CASE r # x
    <2> DEFINE G1(acc, i) == acc + (IF r \in q[i].members THEN 1 ELSE 0)
               G2(acc, i) == acc + (IF r \in Strip(q, x)[i].members THEN 1 ELSE 0)
    <2>a. Len(q) \in Nat BY LenProperties
    <2>1. \A i \in 1..Len(q) : \A v : G1(v, i) = G2(v, i)
      BY <1>0, <1>2
    <2>2. Fold(Len(q), 0, G1) = Fold(Len(q), 0, G2)
      <3>1. HIDE DEF G1, G2
      <3> QED BY ONLY <2>a, <2>1, FoldExt
    <2>3. Count(q, r) = Fold(Len(q), 0, G1)
      <3>1. \A i \in 1..Len(q) : \A v : v + (IF r \in q[i].members THEN 1 ELSE 0) = G1(v, i)
        OBVIOUS
      <3>2. HIDE DEF G1
      <3> QED BY <2>a, <3>1, FoldExt DEF Count, SumSeq
    <2>4. Count(Strip(q, x), r) = Fold(Len(q), 0, G2)
      <3>1. \A i \in 1..Len(q) : \A v : v + (IF r \in Strip(q, x)[i].members THEN 1 ELSE 0) = G2(v, i)
        OBVIOUS
      <3>2. HIDE DEF G2
      <3> QED BY <1>0, <2>a, <3>1, FoldExt DEF Count, SumSeq
    <2> QED BY <1>2, <2>2, <2>3, <2>4
  <1> QED BY <1>1, <1>2

-----------------------------------------------------------------------------
(* Initiation and the invariant's consequences.                            *)

LEMMA CoreInitInv == Init => CoreInv
  <1> SUFFICES ASSUME Init PROVE CoreInv OBVIOUS
  <1>1. TypeOK
    BY DEF Init, TypeOK
  <1>2. \A g \in Groups, r \in Requests : Count(queue[g], r) = 0
    BY CountEmpty DEF Init
  <1> QED
    BY <1>1, <1>2 DEF Init, CoreInv, Depth, Window, Isolation, Order, Members, FreshInv, IdleInv,
                      Flags, None

LEMMA CoreInvSafe == CoreInv => Safety
  BY DEF CoreInv, Safety, AnsweredAsked, InOrder, Stated, Watchdog, IdleInv, Flags

\* Asking the next question keeps the order of the steps: they lie below the question asked.
LEMMA AskOrder ==
  ASSUME CoreInv, NEW kn, NEW pe, NEW gr, NEW inf, NEW qu,
         AskIn(kn, pe, gr, inf, qu),
         qu \in [Groups -> Seq(Flights)],
         \A g \in Groups : \A i, j \in 1..Len(qu[g]) : i < j => qu[g][i].step < qu[g][j].step,
         \A g \in Groups : \A i \in 1..Len(qu[g]) : qu[g][i].step < step,
         asked # None => \A g \in Groups : \A i \in 1..Len(qu[g]) : qu[g][i].step < asked
  PROVE  /\ asked' \in Nat \cup {None}
         /\ step' \in Nat
         /\ step <= step'
         /\ \A g \in Groups : \A i \in 1..Len(qu[g]) : qu[g][i].step < step'
         /\ asked' # None => /\ asked' + 1 = step'
                             /\ \A g \in Groups : \A i \in 1..Len(qu[g]) : qu[g][i].step < asked'
  <1>1. step \in Nat /\ asked \in Nat \cup {None} /\ (asked # None => asked + 1 = step)
    BY DEF CoreInv, TypeOK, Order
  <1>2. CASE asked = None /\ step < MaxSteps /\ \E r \in Requests : ReadyIn(kn, pe, gr, inf, qu, r)
    <2>1. asked' = step /\ step' = step + 1
      BY <1>2 DEF AskIn
    <2>2. \A g \in Groups : \A i \in 1..Len(qu[g]) : qu[g][i].step \in Nat
      <3> SUFFICES ASSUME NEW g \in Groups, NEW i \in 1..Len(qu[g]) PROVE qu[g][i].step \in Nat
        OBVIOUS
      <3>0. qu[g] \in Seq(Flights) OBVIOUS
      <3>1. qu[g][i] \in Flights BY <3>0, ElementOfSeq
      <3> QED BY <3>1 DEF Flights
    <2> QED BY <1>1, <2>1, <2>2 DEF None
  <1>3. CASE ~(asked = None /\ step < MaxSteps /\ \E r \in Requests : ReadyIn(kn, pe, gr, inf, qu, r))
    <2>1. asked' = asked /\ step' = step
      BY <1>3 DEF AskIn
    <2> QED BY <1>1, <2>1
  <1> QED BY <1>2, <1>3

-----------------------------------------------------------------------------
(* The inputs that change no request or batch.                             *)

LEMMA CoreStutter ==
  ASSUME CoreInv, UNCHANGED vars
  PROVE  CoreInv'
  BY DEF CoreInv, TypeOK, Depth, Window, Isolation, Order, Members, FreshInv, IdleInv, Flags,
         vars, Count, SumSeq, Fold

LEMMA CoreTick ==
  ASSUME CoreInv, Tick
  PROVE  CoreInv'
  <1>1. /\ asked' \in Nat \cup {None} /\ step' \in Nat
        /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < step'
        /\ asked' # None => /\ asked' + 1 = step'
                            /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < asked'
    <2>1. AskIn(known, pending, group, inflight, queue) BY DEF Tick
    <2> QED BY <2>1, AskOrder DEF CoreInv, TypeOK, Order
  <1> QED
    BY <1>1 DEF Tick, CoreInv, TypeOK, Depth, Window, Isolation, Order, Members, FreshInv,
                IdleInv, Flags

LEMMA CorePickRefused ==
  ASSUME CoreInv, NEW ans, PickRefused(ans)
  PROVE  CoreInv'
  BY DEF PickRefused, CoreInv, TypeOK, Depth, Window, Isolation, Order, Members, FreshInv,
         IdleInv, Flags, None

LEMMA CorePickStale ==
  ASSUME CoreInv, NEW s \in 0..step, PickStale(s)
  PROVE  CoreInv'
  BY DEF PickStale, Refuse, CoreInv, TypeOK, Depth, Window, Isolation, Order, Members, FreshInv,
         IdleInv, Flags

LEMMA CoreFinishStale ==
  ASSUME CoreInv, NEW s \in 0..step, NEW g \in Groups, FinishStale(s, g)
  PROVE  CoreInv'
  BY DEF FinishStale, Refuse, CoreInv, TypeOK, Depth, Window, Isolation, Order, Members,
         FreshInv, IdleInv, Flags

-----------------------------------------------------------------------------
(* The model states a request's next step.                                 *)

LEMMA CoreDemand ==
  ASSUME CoreInv, NEW r \in Requests, NEW p \in 0..MaxPending, Demand(r, p)
  PROVE  CoreInv'
  <1>0. /\ known' = known \cup {r}
        /\ pending' = [pending EXCEPT ![r] = p]
        /\ fresh' = [fresh EXCEPT ![r] = p > 0]
        /\ AskIn(known', pending', group, inflight, queue)
        /\ UNCHANGED <<group, inflight, idle, queue, refused, h>>
    BY DEF Demand
  <1>1. /\ asked' \in Nat \cup {None} /\ step' \in Nat
        /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < step'
        /\ asked' # None => /\ asked' + 1 = step'
                            /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < asked'
    BY <1>0, AskOrder DEF CoreInv, TypeOK, Order
  <1>2. TypeOK'
    BY <1>0, <1>1 DEF CoreInv, TypeOK
  <1>3. Isolation'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ (group'[x] = None) <=> (inflight'[x] = 0)
                        /\ \A g \in Groups : Count(queue'[g], x) = (IF group'[x] = g THEN inflight'[x] ELSE 0)
                        /\ x \notin known' => pending'[x] = 0 /\ group'[x] = None /\ idle'[x] = 0
      BY DEF Isolation
    <2>1. x \notin known' => x # r /\ x \notin known
      BY <1>0
    <2>2. x # r => pending'[x] = pending[x]
      BY <1>0 DEF CoreInv, TypeOK
    <2> QED BY <1>0, <2>1, <2>2 DEF CoreInv, Isolation
  <1>4. Order'
    BY <1>0, <1>1 DEF CoreInv, Order
  <1>5. Members'
    BY <1>0 DEF CoreInv, Members
  <1>6. FreshInv'
    BY <1>0 DEF CoreInv, FreshInv, TypeOK
  <1> QED
    BY <1>0, <1>2, <1>3, <1>4, <1>5, <1>6 DEF CoreInv, Depth, Window, IdleInv, Flags

-----------------------------------------------------------------------------
(* The request records drop a request.                                     *)

LEMMA CoreDropped ==
  ASSUME CoreInv, NEW r \in Requests, Dropped(r)
  PROVE  CoreInv'
  <1>a. /\ known' = known \ {r}
        /\ pending' = [pending EXCEPT ![r] = 0]
        /\ group' = [group EXCEPT ![r] = None]
        /\ inflight' = [inflight EXCEPT ![r] = 0]
        /\ idle' = [idle EXCEPT ![r] = 0]
        /\ fresh' = [fresh EXCEPT ![r] = FALSE]
        /\ h' = [h EXCEPT !.dropped = TRUE]
        /\ AskIn(known', pending', group', inflight', queue')
        /\ UNCHANGED refused
    BY DEF Dropped
  <1>0. /\ \A g \in Groups : queue'[g] = Strip(queue[g], r)
        /\ queue' \in [Groups -> Seq(Flights)]
        /\ \A g \in Groups : Len(queue'[g]) = Len(queue[g])
        /\ \A g \in Groups : \A i \in 1..Len(queue[g]) :
              /\ queue'[g][i].step = queue[g][i].step
              /\ queue'[g][i].members = queue[g][i].members \ {r}
    <2>1. \A g \in Groups : queue'[g] = Strip(queue[g], r)
      BY DEF Dropped, Strip
    <2>2. \A g \in Groups : queue[g] \in Seq(Flights)
      BY DEF CoreInv, TypeOK
    <2>3. queue' = [g \in Groups |-> Strip(queue[g], r)]
      BY DEF Dropped, Strip
    <2> QED BY <2>1, <2>2, <2>3, StripProps
  <1>1. /\ asked' \in Nat \cup {None} /\ step' \in Nat
        /\ \A g \in Groups : \A i \in 1..Len(queue'[g]) : queue'[g][i].step < step'
        /\ asked' # None => /\ asked' + 1 = step'
                            /\ \A g \in Groups : \A i \in 1..Len(queue'[g]) : queue'[g][i].step < asked'
    <2>2. \A g \in Groups : \A i, j \in 1..Len(queue'[g]) : i < j => queue'[g][i].step < queue'[g][j].step
      BY <1>0 DEF CoreInv, Order
    <2>3. \A g \in Groups : \A i \in 1..Len(queue'[g]) : queue'[g][i].step < step
      BY <1>0 DEF CoreInv, Order
    <2>4. asked # None => \A g \in Groups : \A i \in 1..Len(queue'[g]) : queue'[g][i].step < asked
      BY <1>0 DEF CoreInv, Order
    <2> QED BY <1>a, <1>0, <2>2, <2>3, <2>4, AskOrder
  <1>2. TypeOK'
    BY <1>a, <1>0, <1>1 DEF CoreInv, TypeOK, None
  <1>3. Isolation'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ (group'[x] = None) <=> (inflight'[x] = 0)
                        /\ \A g \in Groups : Count(queue'[g], x) = (IF group'[x] = g THEN inflight'[x] ELSE 0)
                        /\ x \notin known' => pending'[x] = 0 /\ group'[x] = None /\ idle'[x] = 0
      BY DEF Isolation
    <2>1. \A g \in Groups : Count(queue'[g], x) = IF x = r THEN 0 ELSE Count(queue[g], x)
      BY <1>0, CountStrip DEF CoreInv, TypeOK
    <2>2. CASE x = r
      BY <1>a, <2>1, <2>2 DEF CoreInv, TypeOK, None
    <2>3. CASE x # r
      <3>1. /\ group'[x] = group[x] /\ inflight'[x] = inflight[x] /\ pending'[x] = pending[x]
            /\ idle'[x] = idle[x] /\ (x \notin known' => x \notin known)
        BY <1>a, <2>3 DEF CoreInv, TypeOK
      <3> QED BY <2>1, <2>3, <3>1 DEF CoreInv, Isolation
    <2> QED BY <2>2, <2>3
  <1>4. Order'
    <2>1. \A g \in Groups : \A i, j \in 1..Len(queue'[g]) : i < j => queue'[g][i].step < queue'[g][j].step
      BY <1>0 DEF CoreInv, Order
    <2> QED BY <1>1, <2>1 DEF Order
  <1>5. Members'
    <2> SUFFICES ASSUME NEW g \in Groups, NEW i \in 1..Len(queue'[g]), NEW x \in queue'[g][i].members
                 PROVE  x \in known' /\ group'[x] = g
      BY DEF Members
    <2>1. i \in 1..Len(queue[g]) /\ x \in queue[g][i].members /\ x # r
      BY <1>0
    <2>2. x \in known /\ group[x] = g /\ x \in Requests
      <3>1. queue[g][i] \in Flights BY <2>1, ElementOfSeq DEF CoreInv, TypeOK
      <3> QED BY <2>1, <3>1 DEF CoreInv, Members, Flights
    <2> QED BY <1>a, <2>1, <2>2 DEF CoreInv, TypeOK
  <1>6. Depth' /\ Window'
    BY <1>a, <1>0 DEF CoreInv, TypeOK, Depth, Window
  <1>7. FreshInv' /\ IdleInv' /\ Flags'
    BY <1>a DEF CoreInv, TypeOK, FreshInv, IdleInv, Flags
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF CoreInv

-----------------------------------------------------------------------------
(* The ranks end a group's oldest batch.                                   *)

LEMMA CoreFinish ==
  ASSUME CoreInv, NEW s \in 0..step, NEW g \in Groups, Finish(s, g)
  PROVE  CoreInv'
  <1> DEFINE done == Head(queue[g]).members
             ends(r) == r \in done /\ group[r] = g
  <1>0. /\ queue[g] \in Seq(Flights) /\ queue[g] # <<>>
        /\ queue \in [Groups -> Seq(Flights)]
        /\ Head(queue[g]).step = s
        /\ queue' = [queue EXCEPT ![g] = Tail(queue[g])]
        /\ inflight' = [r \in Requests |-> IF ends(r) THEN inflight[r] - 1 ELSE inflight[r]]
        /\ group' = [r \in Requests |-> IF ends(r) /\ inflight[r] = 1 THEN None ELSE group[r]]
        /\ h' = [h EXCEPT !.wrongEnd = @ \/ Head(queue[g]).step # s]
        /\ AskIn(known, pending, group', inflight', queue')
        /\ UNCHANGED <<known, pending, idle, refused, fresh>>
    BY DEF Finish, CoreInv, TypeOK
  <1>1. /\ Tail(queue[g]) \in Seq(Flights)
        /\ Len(Tail(queue[g])) = Len(queue[g]) - 1
        /\ \A i \in 1..Len(Tail(queue[g])) : Tail(queue[g])[i] = queue[g][i + 1]
        /\ Head(queue[g]) = queue[g][1]
        /\ Len(queue[g]) \in Nat /\ Len(queue[g]) >= 1
    BY <1>0, HeadTailProperties, LenProperties, EmptySeq
  <1>q. /\ queue'[g] = Tail(queue[g])
        /\ \A g2 \in Groups \ {g} : queue'[g2] = queue[g2]
        /\ queue' \in [Groups -> Seq(Flights)]
    BY <1>0, <1>1
  <1>2. \A r \in done : r \in known /\ group[r] = g /\ r \in Requests
    <2> SUFFICES ASSUME NEW r \in done PROVE r \in known /\ group[r] = g /\ r \in Requests OBVIOUS
    <2>1. 1 \in 1..Len(queue[g]) /\ queue[g][1] \in Flights BY <1>0, <1>1, ElementOfSeq
    <2> QED BY <1>1, <2>1 DEF CoreInv, Members, Flights
  <1>3. \A r \in Requests : Count(queue[g], r) = (IF r \in done THEN 1 ELSE 0) + Count(Tail(queue[g]), r)
    BY <1>0, CountTail
  <1>4. \A r \in Requests : Count(Tail(queue[g]), r) \in Nat
    BY <1>1, CountType
  <1>6. \A g2 \in Groups : \A i, j \in 1..Len(queue'[g2]) : i < j => queue'[g2][i].step < queue'[g2][j].step
    <2> SUFFICES ASSUME NEW g2 \in Groups, NEW i \in 1..Len(queue'[g2]), NEW j \in 1..Len(queue'[g2]), i < j
                 PROVE  queue'[g2][i].step < queue'[g2][j].step
      OBVIOUS
    <2>1. CASE g2 = g
      <3>1. i + 1 \in 1..Len(queue[g]) /\ j + 1 \in 1..Len(queue[g]) /\ i + 1 < j + 1
        BY <1>1, <1>q, <2>1
      <3>2. queue'[g2][i] = queue[g][i + 1] /\ queue'[g2][j] = queue[g][j + 1]
        BY <1>1, <1>q, <2>1
      <3> QED BY <3>1, <3>2, <2>1 DEF CoreInv, Order
    <2>2. CASE g2 # g
      BY <1>q, <2>2 DEF CoreInv, Order
    <2> QED BY <2>1, <2>2
  <1>7. \A g2 \in Groups : \A i \in 1..Len(queue'[g2]) :
          /\ queue'[g2][i].step < step
          /\ asked # None => queue'[g2][i].step < asked
    <2> SUFFICES ASSUME NEW g2 \in Groups, NEW i \in 1..Len(queue'[g2])
                 PROVE  /\ queue'[g2][i].step < step
                        /\ asked # None => queue'[g2][i].step < asked
      OBVIOUS
    <2>1. CASE g2 = g
      <3>1. i + 1 \in 1..Len(queue[g]) /\ queue'[g2][i] = queue[g][i + 1]
        BY <1>1, <1>q, <2>1
      <3> QED BY <3>1, <2>1 DEF CoreInv, Order
    <2>2. CASE g2 # g
      BY <1>q, <2>2 DEF CoreInv, Order
    <2> QED BY <2>1, <2>2
  <1>9. /\ asked' \in Nat \cup {None} /\ step' \in Nat
        /\ \A g2 \in Groups : \A i \in 1..Len(queue'[g2]) : queue'[g2][i].step < step'
        /\ asked' # None => /\ asked' + 1 = step'
                            /\ \A g2 \in Groups : \A i \in 1..Len(queue'[g2]) : queue'[g2][i].step < asked'
    <2>1. \A g2 \in Groups : \A i \in 1..Len(queue'[g2]) : queue'[g2][i].step < step
      BY <1>7
    <2>2. asked # None => \A g2 \in Groups : \A i \in 1..Len(queue'[g2]) : queue'[g2][i].step < asked
      BY <1>7
    <2> QED BY <1>0, <1>q, <1>6, <2>1, <2>2, AskOrder
  <1>10. \A r \in done : inflight[r] >= 1 /\ Count(Tail(queue[g]), r) = inflight[r] - 1
    <2> SUFFICES ASSUME NEW r \in done
                 PROVE  inflight[r] >= 1 /\ Count(Tail(queue[g]), r) = inflight[r] - 1
      OBVIOUS
    <2>1. r \in Requests /\ group[r] = g BY <1>2
    <2>2. Count(queue[g], r) = inflight[r] BY <2>1 DEF CoreInv, Isolation
    <2>3. Count(queue[g], r) = 1 + Count(Tail(queue[g]), r) BY <1>3, <2>1
    <2>4. Count(Tail(queue[g]), r) \in Nat BY <1>4, <2>1
    <2> QED BY <2>2, <2>3, <2>4
  <1>11. Isolation'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ (group'[x] = None) <=> (inflight'[x] = 0)
                        /\ \A g2 \in Groups : Count(queue'[g2], x) = (IF group'[x] = g2 THEN inflight'[x] ELSE 0)
                        /\ x \notin known' => pending'[x] = 0 /\ group'[x] = None /\ idle'[x] = 0
      BY DEF Isolation
    <2>1. CASE x \in done
      <3>1. group[x] = g /\ x \in known /\ inflight[x] >= 1 BY <1>2, <1>10, <2>1
      <3>2. inflight'[x] = inflight[x] - 1
            /\ group'[x] = (IF inflight[x] = 1 THEN None ELSE g)
        BY <1>0, <2>1, <3>1
      <3>3. Count(queue'[g], x) = inflight[x] - 1 BY <1>q, <1>10, <2>1
      <3>4. \A g2 \in Groups \ {g} : Count(queue'[g2], x) = 0
        BY <1>q, <3>1 DEF CoreInv, Isolation
      <3>5. inflight[x] \in Nat BY DEF CoreInv, TypeOK
      <3>6. g # None BY DEF None
      <3> QED BY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6
    <2>2. CASE x \notin done
      <3>1. Count(queue'[g], x) = Count(queue[g], x) BY <1>q, <1>3, <1>4, <2>2
      <3>2. inflight'[x] = inflight[x] /\ group'[x] = group[x] BY <1>0, <2>2
      <3>3. \A g2 \in Groups \ {g} : Count(queue'[g2], x) = Count(queue[g2], x) BY <1>q
      <3> QED BY <1>0, <3>1, <3>2, <3>3 DEF CoreInv, Isolation
    <2> QED BY <2>1, <2>2
  <1>12. Members'
    <2> SUFFICES ASSUME NEW g2 \in Groups, NEW i \in 1..Len(queue'[g2]), NEW x \in queue'[g2][i].members
                 PROVE  x \in known' /\ group'[x] = g2
      BY DEF Members
    <2>1. CASE g2 = g
      <3>1. i + 1 \in 1..Len(queue[g]) /\ queue'[g][i] = queue[g][i + 1]
            /\ i \in 1..Len(Tail(queue[g])) /\ Tail(queue[g])[i] = queue[g][i + 1]
        BY <1>1, <1>q, <2>1
      <3>2. x \in queue[g][i + 1].members BY <2>1, <3>1
      <3>3. queue[g][i + 1] \in Flights BY <1>0, <3>1, ElementOfSeq
      <3>4. x \in known /\ group[x] = g /\ x \in Requests
        BY <3>1, <3>2, <3>3 DEF CoreInv, Members, Flights
      <3>5. Count(Tail(queue[g]), x) = 0 <=> \A j \in 1..Len(Tail(queue[g])) : x \notin Tail(queue[g])[j].members
        BY <1>1, CountZero
      <3>6. Count(Tail(queue[g]), x) # 0 BY <3>1, <3>2, <3>5
      <3>7. ~(ends(x) /\ inflight[x] = 1) BY <1>10, <3>6
      <3> QED BY <1>0, <2>1, <3>4, <3>7
    <2>2. CASE g2 # g
      <3>1. queue'[g2] = queue[g2] BY <1>q, <2>2
      <3>2. x \in queue[g2][i].members /\ i \in 1..Len(queue[g2]) BY <3>1
      <3>3. queue[g2][i] \in Flights BY <3>2, ElementOfSeq DEF CoreInv, TypeOK
      <3>4. x \in known /\ group[x] = g2 /\ x \in Requests BY <3>2, <3>3 DEF CoreInv, Members, Flights
      <3>5. ~ends(x) BY <2>2, <3>4
      <3> QED BY <1>0, <3>4, <3>5
    <2> QED BY <2>1, <2>2
  <1>13. TypeOK'
    <2>1. inflight' \in [Requests -> Nat]
      BY <1>0, <1>10 DEF CoreInv, TypeOK
    <2>2. group' \in [Requests -> Groups \cup {None}]
      BY <1>0 DEF CoreInv, TypeOK
    <2>3. h' \in [stalled : BOOLEAN, refusedAnswer : BOOLEAN, launched : BOOLEAN,
                  unasked : BOOLEAN, restated : BOOLEAN, wrongEnd : BOOLEAN, dropped : BOOLEAN]
      BY <1>0 DEF CoreInv, TypeOK
    <2> QED BY <1>0, <1>q, <1>9, <2>1, <2>2, <2>3 DEF CoreInv, TypeOK
  <1>14. Depth' /\ Window'
    <2>1. Len(queue'[g]) <= Len(queue[g]) BY <1>1, <1>q
    <2> QED BY <1>0, <1>q, <2>1 DEF CoreInv, Depth, Window, TypeOK
  <1>15. Order'
    BY <1>6, <1>9 DEF Order
  <1>16. FreshInv' /\ IdleInv' /\ Flags'
    BY <1>0 DEF CoreInv, TypeOK, FreshInv, IdleInv, Flags
  <1> QED
    BY <1>11, <1>12, <1>13, <1>14, <1>15, <1>16 DEF CoreInv

-----------------------------------------------------------------------------
(* The package's answer to the open question.                              *)

\* The slot of an answer that names `r`, and what `Check` states of it.
LEMMA AnswerSlot ==
  ASSUME CoreInv, NEW ans, Check(ans), NEW r \in Requests, Mentioned(ans, r)
  PROVE  /\ GroupOf(ans, r) \in Groups
         /\ r \in known
         /\ inflight[r] < CallWindow
         /\ group[r] \in {None, GroupOf(ans, r)}
         /\ pending[r] >= 1
         /\ LaunchesOn(ans, GroupOf(ans, r))
         /\ \A g \in Groups : r \in MembersOn(ans, g) <=> g = GroupOf(ans, r)
  <1> DEFINE t == CHOOSE t \in Slots(ans) : WorkAt(ans, t[1], t[2]).req = r
  <1>1. t \in Slots(ans) /\ WorkAt(ans, t[1], t[2]).req = r
    BY DEF Mentioned
  <1>2. ans \in Seq(BatchRecs) BY DEF Check
  <1>3. t[1] \in 1..Len(ans) /\ t[2] \in 1..Len(ans[t[1]].work)
    BY <1>1 DEF Slots
  <1>4. ans[t[1]] \in BatchRecs BY <1>2, <1>3, ElementOfSeq
  <1>4a. WorkAt(ans, t[1], t[2]) \in Works
    <2>1. ans[t[1]].work \in Seq(Works) BY <1>4 DEF BatchRecs
    <2> QED BY <1>3, <2>1, ElementOfSeq DEF WorkAt
  <1>5. GroupOf(ans, r) = ans[t[1]].group /\ GroupOf(ans, r) \in Groups
    BY <1>4 DEF GroupOf, BatchRecs
  <1>6. /\ r \in known
        /\ inflight[r] < CallWindow
        /\ group[r] \in {None, ans[t[1]].group}
        /\ 1 <= WorkAt(ans, t[1], t[2]).tokens /\ WorkAt(ans, t[1], t[2]).tokens <= pending[r]
    BY <1>1 DEF Check
  <1>6a. pending[r] >= 1
    BY <1>4a, <1>6 DEF Works, CoreInv, TypeOK
  <1>7. LaunchesOn(ans, GroupOf(ans, r))
    <2>0. Len(ans[t[1]].work) \in Nat
      <3>1. ans[t[1]].work \in Seq(Works) BY <1>4 DEF BatchRecs
      <3> QED BY <3>1, LenProperties
    <2>1. t[1] \in 1..Len(ans) /\ ans[t[1]].group = GroupOf(ans, r) /\ Len(ans[t[1]].work) > 0
      BY <1>3, <1>5, <2>0
    <2> QED BY <2>1 DEF LaunchesOn
  <1>8. \A g \in Groups : r \in MembersOn(ans, g) <=> g = GroupOf(ans, r)
    <2> SUFFICES ASSUME NEW g \in Groups PROVE r \in MembersOn(ans, g) <=> g = GroupOf(ans, r)
      OBVIOUS
    <2>1. ASSUME r \in MembersOn(ans, g) PROVE g = GroupOf(ans, r)
      <3>1. PICK u \in Slots(ans) : ans[u[1]].group = g /\ WorkAt(ans, u[1], u[2]).req = r
        BY <2>1 DEF MembersOn
      <3>2. u = t
        BY <1>1, <3>1 DEF Check
      <3> QED BY <1>5, <3>1, <3>2
    <2>2. ASSUME g = GroupOf(ans, r) PROVE r \in MembersOn(ans, g)
      BY <1>1, <1>5, <2>2 DEF MembersOn
    <2> QED BY <2>1, <2>2
  <1> QED BY <1>5, <1>6, <1>6a, <1>7, <1>8

LEMMA CoreAnswer ==
  ASSUME CoreInv, NEW s \in 0..step, NEW ans \in Answers, Answer(s, ans)
  PROVE  CoreInv'
  <1> DEFINE M(r) == Mentioned(ans, r)
             L(g) == LaunchesOn(ans, g)
             B(g) == [step |-> s, members |-> MembersOn(ans, g)]
  <1>0. /\ asked # None /\ s = asked /\ Check(ans)
        /\ asked' = None
        /\ queue' = [g \in Groups |-> IF L(g) THEN Append(queue[g], B(g)) ELSE queue[g]]
        /\ pending' = [r \in Requests |-> IF M(r) THEN 0 ELSE pending[r]]
        /\ group' = [r \in Requests |-> IF M(r) THEN GroupOf(ans, r) ELSE group[r]]
        /\ inflight' = [r \in Requests |-> IF M(r) THEN inflight[r] + 1 ELSE inflight[r]]
        /\ idle' = [r \in Requests |->
                      IF Ready(r) THEN (IF M(r) THEN 0 ELSE IncIdle(idle[r])) ELSE idle[r]]
        /\ fresh' = [r \in Requests |-> IF M(r) THEN FALSE ELSE fresh[r]]
        /\ h'.stalled = (h.stalled \/ \E r \in Requests : Ready(r) /\ ~M(r) /\ IncIdle(idle[r]) > Stall)
        /\ h'.unasked = (h.unasked \/ s # asked)
        /\ h'.restated = (h.restated \/ \E r \in Requests : M(r) /\ ~fresh[r])
        /\ h'.wrongEnd = h.wrongEnd
        /\ h' \in [stalled : BOOLEAN, refusedAnswer : BOOLEAN, launched : BOOLEAN,
                   unasked : BOOLEAN, restated : BOOLEAN, wrongEnd : BOOLEAN, dropped : BOOLEAN]
        /\ UNCHANGED <<known, step, refused>>
    BY DEF Answer, CoreInv, TypeOK
  <1>1. s \in Nat /\ s + 1 = step
        /\ \A g \in Groups : \A i \in 1..Len(queue[g]) : queue[g][i].step < s
    BY <1>0 DEF CoreInv, TypeOK, Order, None
  <1>2. \A g \in Groups : L(g) => Len(queue[g]) < QueueDepth
    <2> SUFFICES ASSUME NEW g \in Groups, L(g) PROVE Len(queue[g]) < QueueDepth OBVIOUS
    <2>1. PICK i \in 1..Len(ans) : ans[i].group = g /\ Len(ans[i].work) > 0
      BY DEF LaunchesOn
    <2> QED BY <1>0, <2>1 DEF Check, FreeIn
  <1>3a. \A g \in Groups : MembersOn(ans, g) \subseteq Requests
    <2> SUFFICES ASSUME NEW g \in Groups PROVE MembersOn(ans, g) \subseteq Requests OBVIOUS
    <2>1. ans \in Seq(BatchRecs) BY <1>0 DEF Check
    <2>2. \A u \in Slots(ans) : WorkAt(ans, u[1], u[2]) \in Works
      <3> SUFFICES ASSUME NEW u \in Slots(ans) PROVE WorkAt(ans, u[1], u[2]) \in Works OBVIOUS
      <3>1. u[1] \in 1..Len(ans) /\ u[2] \in 1..Len(ans[u[1]].work) BY DEF Slots
      <3>2. ans[u[1]] \in BatchRecs BY <2>1, <3>1, ElementOfSeq
      <3>3. ans[u[1]].work \in Seq(Works) BY <3>2 DEF BatchRecs
      <3> QED BY <3>1, <3>3, ElementOfSeq DEF WorkAt
    <2> QED BY <2>2 DEF MembersOn, Works
  <1>3. \A g \in Groups : B(g) \in Flights
    BY <1>1, <1>3a DEF Flights
  <1>4. \A g \in Groups : queue[g] \in Seq(Flights)
    BY DEF CoreInv, TypeOK
  <1>5. \A g \in Groups : L(g) =>
          /\ Append(queue[g], B(g)) \in Seq(Flights)
          /\ Len(Append(queue[g], B(g))) = Len(queue[g]) + 1
          /\ \A i \in 1..Len(queue[g]) : Append(queue[g], B(g))[i] = queue[g][i]
          /\ Append(queue[g], B(g))[Len(queue[g]) + 1] = B(g)
          /\ Len(queue[g]) \in Nat
    BY <1>3, <1>4, AppendProperties, LenProperties
  <1>5a. \A g \in Groups : queue'[g] = IF L(g) THEN Append(queue[g], B(g)) ELSE queue[g]
    BY <1>0
  <1>6. \A g \in Groups, x \in Requests :
          Count(queue'[g], x) = Count(queue[g], x)
                                + (IF L(g) /\ x \in MembersOn(ans, g) THEN 1 ELSE 0)
    <2> SUFFICES ASSUME NEW g \in Groups, NEW x \in Requests
                 PROVE  Count(queue'[g], x) = Count(queue[g], x)
                                + (IF L(g) /\ x \in MembersOn(ans, g) THEN 1 ELSE 0)
      OBVIOUS
    <2>0. Count(queue[g], x) \in Nat BY <1>4, CountType
    <2>1. CASE L(g)
      <3>1. Count(Append(queue[g], B(g)), x) = Count(queue[g], x) + (IF x \in B(g).members THEN 1 ELSE 0)
        BY <1>3, <1>4, CountAppend
      <3> QED BY <1>5a, <2>0, <2>1, <3>1
    <2>2. CASE ~L(g)
      BY <1>5a, <2>0, <2>2
    <2> QED BY <2>1, <2>2
  <1>6a. \A g \in Groups, x \in Requests : Count(queue[g], x) \in Nat
    BY <1>4, CountType
  <1>7. \A x \in Requests : ~M(x) => \A g \in Groups : x \notin MembersOn(ans, g)
    BY DEF MembersOn, Mentioned
  <1>8. TypeOK'
    <2>1. queue' \in [Groups -> Seq(Flights)] BY <1>0, <1>4, <1>5
    <2>2. group' \in [Requests -> Groups \cup {None}]
      <3> SUFFICES ASSUME NEW x \in Requests PROVE group'[x] \in Groups \cup {None}
        BY <1>0
      <3>1. CASE M(x) BY <1>0, <3>1, AnswerSlot
      <3>2. CASE ~M(x) BY <1>0, <3>2 DEF CoreInv, TypeOK
      <3> QED BY <3>1, <3>2
    <2>3. idle' \in [Requests -> Nat] BY <1>0 DEF CoreInv, TypeOK, IncIdle
    <2>4. inflight' \in [Requests -> Nat] /\ pending' \in [Requests -> Nat]
          /\ fresh' \in [Requests -> BOOLEAN]
      BY <1>0 DEF CoreInv, TypeOK
    <2> QED BY <1>0, <2>1, <2>2, <2>3, <2>4 DEF CoreInv, TypeOK, None
  <1>9. Depth'
    <2> SUFFICES ASSUME NEW g \in Groups PROVE Len(queue'[g]) <= QueueDepth BY DEF Depth
    <2>1. CASE L(g) BY <1>2, <1>5, <1>5a, <2>1
    <2>2. CASE ~L(g) BY <1>5a, <2>2 DEF CoreInv, Depth
    <2> QED BY <2>1, <2>2
  <1>10. Window'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE inflight'[x] <= CallWindow BY DEF Window
    <2>1. CASE M(x)
      <3>1. inflight[x] < CallWindow BY <1>0, <2>1, AnswerSlot
      <3> QED BY <1>0, <2>1, <3>1 DEF CoreInv, TypeOK
    <2>2. CASE ~M(x) BY <1>0, <2>2 DEF CoreInv, Window
    <2> QED BY <2>1, <2>2
  <1>11. Isolation'
    <2> SUFFICES ASSUME NEW x \in Requests
                 PROVE  /\ (group'[x] = None) <=> (inflight'[x] = 0)
                        /\ \A g \in Groups : Count(queue'[g], x) = (IF group'[x] = g THEN inflight'[x] ELSE 0)
                        /\ x \notin known' => pending'[x] = 0 /\ group'[x] = None /\ idle'[x] = 0
      BY DEF Isolation
    <2>1. CASE M(x)
      <3>1. /\ GroupOf(ans, x) \in Groups /\ x \in known /\ group[x] \in {None, GroupOf(ans, x)}
            /\ L(GroupOf(ans, x))
            /\ \A g \in Groups : x \in MembersOn(ans, g) <=> g = GroupOf(ans, x)
        BY <1>0, <2>1, AnswerSlot
      <3>2. inflight[x] \in Nat /\ (group[x] = None <=> inflight[x] = 0)
            /\ \A g \in Groups : Count(queue[g], x) = (IF group[x] = g THEN inflight[x] ELSE 0)
        BY DEF CoreInv, TypeOK, Isolation
      <3>3. GroupOf(ans, x) # None BY <3>1 DEF None
      <3>4. \A g \in Groups : Count(queue'[g], x) = (IF GroupOf(ans, x) = g THEN inflight[x] + 1 ELSE 0)
        <4> SUFFICES ASSUME NEW g \in Groups
                     PROVE  Count(queue'[g], x) = (IF GroupOf(ans, x) = g THEN inflight[x] + 1 ELSE 0)
          OBVIOUS
        <4>1. CASE g = GroupOf(ans, x)
          <5>1. Count(queue'[g], x) = Count(queue[g], x) + 1 BY <1>6, <3>1, <4>1
          <5>2. Count(queue[g], x) = inflight[x] BY <3>1, <3>2, <4>1
          <5> QED BY <4>1, <5>1, <5>2
        <4>2. CASE g # GroupOf(ans, x)
          <5>1. Count(queue'[g], x) = Count(queue[g], x) BY <1>6, <1>6a, <3>1, <4>2
          <5>2. Count(queue[g], x) = 0 BY <3>1, <3>2, <4>2 DEF None
          <5> QED BY <4>2, <5>1, <5>2
        <4> QED BY <4>1, <4>2
      <3>5. group'[x] = GroupOf(ans, x) /\ inflight'[x] = inflight[x] + 1 BY <1>0, <2>1
      <3> QED BY <1>0, <3>1, <3>2, <3>3, <3>4, <3>5
    <2>2. CASE ~M(x)
      <3>1. \A g \in Groups : Count(queue'[g], x) = Count(queue[g], x)
        <4> SUFFICES ASSUME NEW g \in Groups PROVE Count(queue'[g], x) = Count(queue[g], x) OBVIOUS
        <4>1. x \notin MembersOn(ans, g) BY <1>7, <2>2
        <4> QED BY <1>6, <1>6a, <4>1
      <3>2. x \notin known => ~Ready(x) BY DEF Ready, ReadyIn
      <3>3. group'[x] = group[x] /\ inflight'[x] = inflight[x] /\ pending'[x] = pending[x]
            /\ (~Ready(x) => idle'[x] = idle[x])
        BY <1>0, <2>2
      <3> QED BY <1>0, <3>1, <3>2, <3>3 DEF CoreInv, Isolation
    <2> QED BY <2>1, <2>2
  <1>12. Order'
    <2>1. \A g \in Groups : \A i, j \in 1..Len(queue'[g]) : i < j => queue'[g][i].step < queue'[g][j].step
      <3> SUFFICES ASSUME NEW g \in Groups, NEW i \in 1..Len(queue'[g]), NEW j \in 1..Len(queue'[g]), i < j
                   PROVE  queue'[g][i].step < queue'[g][j].step
        OBVIOUS
      <3>1. CASE L(g)
        <4>1. CASE j = Len(queue[g]) + 1
          BY <1>1, <1>5, <1>5a, <3>1, <4>1
        <4>2. CASE j # Len(queue[g]) + 1
          BY <1>5, <1>5a, <3>1, <4>2 DEF CoreInv, Order
        <4> QED BY <4>1, <4>2
      <3>2. CASE ~L(g)
        BY <1>5a, <3>2 DEF CoreInv, Order
      <3> QED BY <3>1, <3>2
    <2>2. \A g \in Groups : \A i \in 1..Len(queue'[g]) : queue'[g][i].step < step'
      <3> SUFFICES ASSUME NEW g \in Groups, NEW i \in 1..Len(queue'[g])
                   PROVE  queue'[g][i].step < step'
        OBVIOUS
      <3>1. CASE L(g)
        <4>1. CASE i = Len(queue[g]) + 1
          BY <1>0, <1>1, <1>5, <1>5a, <3>1, <4>1
        <4>2. CASE i # Len(queue[g]) + 1
          BY <1>0, <1>5, <1>5a, <3>1, <4>2 DEF CoreInv, Order
        <4> QED BY <4>1, <4>2
      <3>2. CASE ~L(g)
        BY <1>0, <1>5a, <3>2 DEF CoreInv, Order
      <3> QED BY <3>1, <3>2
    <2> QED BY <1>0, <2>1, <2>2 DEF Order, None
  <1>13. Members'
    <2> SUFFICES ASSUME NEW g \in Groups, NEW i \in 1..Len(queue'[g]), NEW x \in queue'[g][i].members
                 PROVE  x \in known' /\ group'[x] = g
      BY DEF Members
    <2>1. CASE L(g) /\ i = Len(queue[g]) + 1
      <3>1. x \in MembersOn(ans, g) BY <1>5, <1>5a, <2>1
      <3>2. x \in Requests BY <1>3a, <3>1
      <3>3. M(x) BY <3>1, <3>2 DEF MembersOn, Mentioned
      <3>4. g = GroupOf(ans, x) /\ x \in known BY <1>0, <3>1, <3>2, <3>3, AnswerSlot
      <3> QED BY <1>0, <3>2, <3>3, <3>4
    <2>2. CASE ~(L(g) /\ i = Len(queue[g]) + 1)
      <3>1. i \in 1..Len(queue[g]) /\ x \in queue[g][i].members BY <1>5, <1>5a, <2>2
      <3>2. queue[g][i] \in Flights BY <1>4, <3>1, ElementOfSeq
      <3>3. x \in known /\ group[x] = g /\ x \in Requests BY <3>1, <3>2 DEF CoreInv, Members, Flights
      <3>4. M(x) => GroupOf(ans, x) = g
        <4> SUFFICES ASSUME M(x) PROVE GroupOf(ans, x) = g OBVIOUS
        <4>1. group[x] \in {None, GroupOf(ans, x)} BY <1>0, <3>3, AnswerSlot
        <4>2. g # None BY DEF None
        <4> QED BY <3>3, <4>1, <4>2
      <3> QED BY <1>0, <3>3, <3>4
    <2> QED BY <2>1, <2>2
  <1>14. FreshInv'
    BY <1>0 DEF CoreInv, FreshInv
  <1>15. IdleInv'
    <2> SUFFICES ASSUME NEW x \in Requests, idle'[x] > Stall PROVE h'.stalled BY DEF IdleInv
    <2>1. CASE Ready(x) /\ M(x) BY <1>0, <2>1
    <2>2. CASE Ready(x) /\ ~M(x)
      <3>1. idle'[x] = IncIdle(idle[x]) BY <1>0, <2>2
      <3> QED BY <1>0, <2>2, <3>1
    <2>3. CASE ~Ready(x)
      <3>1. idle'[x] = idle[x] BY <1>0, <2>3
      <3> QED BY <1>0, <3>1 DEF CoreInv, IdleInv
    <2> QED BY <2>1, <2>2, <2>3
  <1>16. Flags'
    <2>1. \A x \in Requests : M(x) => fresh[x]
      <3> SUFFICES ASSUME NEW x \in Requests, M(x) PROVE fresh[x] OBVIOUS
      <3>1. pending[x] >= 1 BY <1>0, AnswerSlot
      <3> QED BY <3>1 DEF CoreInv, FreshInv, TypeOK
    <2> QED BY <1>0, <2>1 DEF CoreInv, Flags
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16 DEF CoreInv

-----------------------------------------------------------------------------
(* Assembly.                                                               *)

THEOREM CoreStep == CoreInv /\ [Next]_vars => CoreInv'
  <1> SUFFICES ASSUME CoreInv, [Next]_vars PROVE CoreInv' OBVIOUS
  <1>1. CASE \E r \in Requests, p \in 0..MaxPending : Demand(r, p)
    BY <1>1, CoreDemand
  <1>2. CASE \E r \in Requests : Dropped(r)
    BY <1>2, CoreDropped
  <1>3. CASE Tick
    BY <1>3, CoreTick
  <1>4. CASE \E s \in 0..step, ans \in Answers : Answer(s, ans)
    BY <1>4, CoreAnswer
  <1>5. CASE \E ans \in Answers : PickRefused(ans)
    BY <1>5, CorePickRefused
  <1>6. CASE \E s \in 0..step : PickStale(s)
    BY <1>6, CorePickStale
  <1>7. CASE \E s \in 0..step, g \in Groups : Finish(s, g)
    BY <1>7, CoreFinish
  <1>8. CASE \E s \in 0..step, g \in Groups : FinishStale(s, g)
    BY <1>8, CoreFinishStale
  <1>9. CASE UNCHANGED vars
    BY <1>9, CoreStutter
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF Next

THEOREM CoreInvariant == Spec => []CoreInv
  BY CoreInitInv, CoreStep, PTL DEF Spec

THEOREM CoreSafe == Spec => []Safety
  BY CoreInvariant, CoreInvSafe, PTL
=============================================================================
