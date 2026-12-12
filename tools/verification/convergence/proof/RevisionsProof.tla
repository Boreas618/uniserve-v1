--------------------------- MODULE RevisionsProof ---------------------------
(***************************************************************************)
(* The proof that `Revisions` preserves C1 under `Design` (no hazard) and  *)
(* `Sizes` (`MaxRevision \in Nat`):                                        *)
(*     Spec => [](CurrentConverged /\ CurrentCommitted /\ ServesCurrent)*)
(***************************************************************************)
EXTENDS RevisionsInductive, NaturalsInduction, SequenceTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

(* Every non-empty subset of 1..k has a maximum element.                   *)
LEMMA HasMax ==
  \A k \in Nat : \A S \in SUBSET (1..k) : S # {} => \E m \in S : \A y \in S : y <= m
  <1> DEFINE P(k) == \A S \in SUBSET (1..k) : S # {} => \E m \in S : \A y \in S : y <= m
  <1>1. P(0)
    BY DEF P
  <1>2. \A k \in Nat : P(k) => P(k + 1)
    <2> SUFFICES ASSUME NEW k \in Nat, P(k), NEW S \in SUBSET (1..(k + 1)), S # {}
                 PROVE  \E m \in S : \A y \in S : y <= m
      BY DEF P
    <2>1. CASE (k + 1) \in S
      BY <2>1
    <2>2. CASE (k + 1) \notin S
      <3>1. S \in SUBSET (1..k)
        BY <2>2
      <3> QED
        BY <3>1 DEF P
    <2> QED
      BY <2>1, <2>2
  <1>3. \A k \in Nat : P(k)
    BY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>3 DEF P

LEMMA NewestProp ==
  ASSUME NEW S \in SUBSET (1..MaxRevision), S # {}
  PROVE  Newest(S) \in S /\ \A y \in S : y <= Newest(S)
  <1>1. MaxRevision \in Nat
    BY Assumptions DEF Sizes
  <1>2. \E m \in S : \A y \in S : y <= m
    BY <1>1, HasMax
  <1> QED
    BY <1>2 DEF Newest

(* Helper: RevisionStep fields under Design.                               *)
LEMMA StepRevision ==
  ASSUME NEW x, NEW inp, inp.k \in RevisionInputs
  PROVE  Step(x, inp) = RevisionStep(x, inp)
  <1>1. inp.k \notin {"adopt", "apply", "advance", "commit", "rollback", "threshold", "begin_trial",
                       "done", "promote", "retain", "retire"}
    BY DEF RevisionInputs
  <1> QED
    BY <1>1 DEF Step, Act, RevisionInputs

LEMMA SetRevShape ==
  ASSUME NEW x, DaemonShape(x), NEW n, NEW r
  PROVE  /\ DaemonShape(SetRev(x, n, r))
         /\ SetRev(x, n, r).active = x.active
         /\ SetRev(x, n, r).u = x.u
         /\ SetRev(x, n, r).cur = x.cur
         /\ SetRev(x, n, r).ended = x.ended
         /\ DOMAIN SetRev(x, n, r).revs = DOMAIN x.revs \cup {n}
         /\ \A m \in DOMAIN x.revs \cup {n} :
              SetRev(x, n, r).revs[m] = IF m = n THEN r ELSE x.revs[m]
  BY DEF DaemonShape, SetRev

(* A daemon state with one of the fields the revisions change replaced keeps its shape and its  *)
(* other fields: the record is written out field by field, so no prover has to find it.        *)
LEMMA ShapeRevs ==
  ASSUME NEW x, DaemonShape(x), NEW v
  PROVE  /\ DaemonShape([x EXCEPT !.revs = v])
         /\ [x EXCEPT !.revs = v].revs = v
         /\ [x EXCEPT !.revs = v].active = x.active
         /\ [x EXCEPT !.revs = v].u = x.u
         /\ [x EXCEPT !.revs = v].cur = x.cur
         /\ [x EXCEPT !.revs = v].ended = x.ended
  <1>1. [x EXCEPT !.revs = v] =
          [active |-> x.active, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
           retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur,
           revs |-> v, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
           retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]
    BY DEF DaemonShape
  <1> QED
    BY <1>1 DEF DaemonShape

LEMMA ShapeCur ==
  ASSUME NEW x, DaemonShape(x), NEW v
  PROVE  /\ DaemonShape([x EXCEPT !.cur = v])
         /\ [x EXCEPT !.cur = v].cur = v
         /\ [x EXCEPT !.cur = v].revs = x.revs
         /\ [x EXCEPT !.cur = v].active = x.active
         /\ [x EXCEPT !.cur = v].u = x.u
         /\ [x EXCEPT !.cur = v].ended = x.ended
  <1>1. [x EXCEPT !.cur = v] =
          [active |-> x.active, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
           retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> v,
           revs |-> x.revs, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
           retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]
    BY DEF DaemonShape
  <1> QED
    BY <1>1 DEF DaemonShape

LEMMA ShapeFlight ==
  ASSUME NEW x, DaemonShape(x), NEW a, NEW v, NEW e
  PROVE  /\ DaemonShape([x EXCEPT !.active = a, !.u = v])
         /\ [x EXCEPT !.active = a, !.u = v].active = a
         /\ [x EXCEPT !.active = a, !.u = v].u = v
         /\ [x EXCEPT !.active = a, !.u = v].cur = x.cur
         /\ [x EXCEPT !.active = a, !.u = v].revs = x.revs
         /\ [x EXCEPT !.active = a, !.u = v].ended = x.ended
         /\ DaemonShape([x EXCEPT !.ended = e, !.active = a, !.u = v])
         /\ [x EXCEPT !.ended = e, !.active = a, !.u = v].active = a
         /\ [x EXCEPT !.ended = e, !.active = a, !.u = v].u = v
         /\ [x EXCEPT !.ended = e, !.active = a, !.u = v].cur = x.cur
         /\ [x EXCEPT !.ended = e, !.active = a, !.u = v].revs = x.revs
         /\ [x EXCEPT !.ended = e, !.active = a, !.u = v].ended = e
  (* The two replacements one at a time: the record after the first is written out, so the     *)
  (* second replaces a field of a record the prover already holds field by field.              *)
  <1> DEFINE y == [x EXCEPT !.active = a]
  <1>0. y = [active |-> a, u |-> x.u, ended |-> x.ended, unavailable |-> x.unavailable,
             retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur,
             revs |-> x.revs, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
             retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]
    BY DEF DaemonShape
  <1>1. [x EXCEPT !.active = a, !.u = v] =
          [active |-> a, u |-> v, ended |-> x.ended, unavailable |-> x.unavailable,
           retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur,
           revs |-> x.revs, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
           retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]
    <2>1. [x EXCEPT !.active = a, !.u = v] = [y EXCEPT !.u = v]
      OBVIOUS
    <2> QED
      BY <1>0, <2>1
  <1>2. [x EXCEPT !.ended = e, !.active = a, !.u = v] =
          [active |-> a, u |-> v, ended |-> e, unavailable |-> x.unavailable,
           retire |-> x.retire, held |-> x.held, recs |-> x.recs, trial |-> x.trial, cur |-> x.cur,
           revs |-> x.revs, asked |-> x.asked, ticket |-> x.ticket, cont |-> x.cont,
           retention |-> x.retention, retirement |-> x.retirement, refusals |-> x.refusals]
    BY DEF DaemonShape
  <1> QED
    BY <1>1, <1>2 DEF DaemonShape

LEMMA PruneProps ==
  ASSUME NEW x, DaemonShape(x)
  PROVE  /\ DaemonShape(Prune(x))
         /\ Prune(x).active = x.active
         /\ Prune(x).u = x.u
         /\ Prune(x).cur = x.cur
         /\ Prune(x).ended = x.ended
         /\ DOMAIN Prune(x).revs \subseteq DOMAIN x.revs
         /\ \A m \in DOMAIN Prune(x).revs : Prune(x).revs[m] = x.revs[m]
         /\ x.cur \in DOMAIN x.revs => x.cur \in DOMAIN Prune(x).revs
  <1> DEFINE ns == Sorted(DOMAIN x.revs)
             old == {ns[i] : i \in 1..(Len(ns) - Kept)}
             gone == {n \in old : n # x.cur /\ x.revs[n].result # "converging"}
             nr == [n \in DOMAIN x.revs \ gone |-> x.revs[n]]
  <1>1. Prune(x) = [x EXCEPT !.revs = nr]
    BY DEF Prune
  <1>2. x.cur \notin gone
    OBVIOUS
  <1> QED
    BY <1>1, <1>2, ShapeRevs

-----------------------------------------------------------------------------
THEOREM InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. MaxRevision \in Nat
    BY Assumptions DEF Sizes
  <1>2. TypeInv
    <2>1. TypeOK
      BY <1>1 DEF Init, TypeOK
    <2>2. DaemonShape(d) /\ d.active = FALSE /\ d.cur = 0 /\ DOMAIN d.revs = {} /\ d.ended = << >>
      BY DEF Init, InitDaemon, DaemonShape
    <2>3. d.ended \in Seq((0..MaxRevision) \X EndPhases)
      BY <2>2, EmptySeq
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>3. CurrentConverged /\ CommittedEnds /\ ServesCurrent /\ FlightInv /\ FailedInv
    BY DEF Init, InitDaemon, CurrentConverged, CommittedEnds, ServesCurrent, FlightInv, FailedInv, UpdateFailed,
           UpdateEnded
  <1> QED
    BY <1>2, <1>3 DEF IndInv

THEOREM InvSafe == IndInv => TypeOK /\ CurrentConverged /\ CurrentCommitted /\ ServesCurrent
  <1> SUFFICES ASSUME IndInv PROVE TypeOK /\ CurrentConverged /\ CurrentCommitted /\ ServesCurrent
    OBVIOUS
  <1>1. d.cur \in 0..MaxRevision
    BY DEF IndInv, TypeInv
  <1>2. CurrentCommitted
    BY <1>1 DEF IndInv, CommittedEnds, FailedInv, CurrentCommitted
  <1> QED
    BY <1>2 DEF IndInv, TypeInv

-----------------------------------------------------------------------------
LEMMA StepBegin ==
  ASSUME IndInv, Begin
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF Begin
  <1> USE <1>f0
  <1> DEFINE nxt == IF DOMAIN d.revs = {} THEN d.cur + 1 ELSE Newest(DOMAIN d.revs) + 1
             inp == [k |-> "begin", rev |-> nxt]
  <1>1. leader /\ Converging = {} /\ nxt <= MaxRevision
        /\ d' = Step(d, inp) /\ serves' = serves /\ leader' = leader
    BY DEF Begin
  <1>2. nxt \in 1..MaxRevision /\ nxt \notin DOMAIN d.revs /\ nxt # d.cur
    <2>1. CASE DOMAIN d.revs = {}
      <3>1. d.cur = 0
        BY <2>1 DEF CurrentConverged
      <3> QED
        BY <2>1, <3>1, <1>1
    <2>2. CASE DOMAIN d.revs # {}
      <3>1. Newest(DOMAIN d.revs) \in DOMAIN d.revs /\ \A y \in DOMAIN d.revs : y <= Newest(DOMAIN d.revs)
        BY <2>2, NewestProp
      <3>2. Newest(DOMAIN d.revs) \in 1..MaxRevision
        BY <3>1
      <3>3. nxt \in 1..MaxRevision /\ nxt \notin DOMAIN d.revs
        BY <2>2, <3>1, <3>2, <1>1
      <3>4. d.cur # 0 => d.cur \in DOMAIN d.revs
        BY DEF CurrentConverged
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>1, <2>2
  <1>3. d' = SetRev(d, nxt, [result |-> "converging"])
    <2>1. inp.k \in RevisionInputs
      BY DEF RevisionInputs
    <2>2. Step(d, inp) = RevisionStep(d, inp)
      BY <2>1, StepRevision
    <2> QED
      BY <1>1, <2>2 DEF RevisionStep
  <1>4. /\ DaemonShape(d') /\ d'.active = d.active /\ d'.u = d.u /\ d'.cur = d.cur /\ d'.ended = d.ended
        /\ DOMAIN d'.revs = DOMAIN d.revs \cup {nxt}
        /\ \A m \in DOMAIN d'.revs : d'.revs[m] = IF m = nxt THEN [result |-> "converging"] ELSE d.revs[m]
    BY <1>3, SetRevShape
  <1>5. TypeInv'
    BY <1>1, <1>2, <1>4 DEF RevResults
  <1>6. CurrentConverged'
    BY <1>2, <1>4 DEF CurrentConverged
  <1>7. CommittedEnds'
    BY <1>4 DEF CommittedEnds, UpdateFailed, UpdateEnded
  <1>8. ServesCurrent'
    BY <1>1, <1>4 DEF ServesCurrent
  <1>9. FlightInv'
    BY <1>4 DEF FlightInv
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>1, <1>4 DEF Begin
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>ff

LEMMA StepMoves ==
  ASSUME IndInv, NEW phase \in {"trial", "committed"}, Moves(phase)
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF Moves
  <1> USE <1>f0
  <1> DEFINE n == CHOOSE x \in Converging : TRUE
  <1>1. /\ leader /\ Converging # {}
        /\ d' = [d EXCEPT !.active = TRUE, !.u = [NoUpdate EXCEPT !.n = n, !.phase = phase]]
        /\ serves' = serves /\ leader' = leader
    BY DEF Moves
  <1>2. n \in DOMAIN d.revs /\ n \in 1..MaxRevision /\ d.revs[n].result = "converging"
    BY <1>1 DEF Converging
  <1>3. n # d.cur
    BY <1>2 DEF CurrentConverged
  <1>4. [NoUpdate EXCEPT !.n = n, !.phase = phase].n = n
        /\ [NoUpdate EXCEPT !.n = n, !.phase = phase].phase = phase
    BY DEF NoUpdate
  <1>5. /\ DaemonShape(d') /\ d'.active = TRUE /\ d'.u.n = n /\ d'.u.phase = phase
        /\ d'.cur = d.cur /\ d'.revs = d.revs /\ d'.ended = d.ended
    BY <1>1, <1>4, ShapeFlight
  <1>6. TypeInv'
    BY <1>1, <1>5
  <1>7. FlightInv'
    BY <1>2, <1>3, <1>5 DEF FlightInv
  <1>8. CurrentConverged' /\ CommittedEnds' /\ ServesCurrent'
    BY <1>1, <1>5 DEF CurrentConverged, CommittedEnds, UpdateFailed, UpdateEnded, ServesCurrent
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>5 DEF Moves
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>6, <1>7, <1>8, <1>ff

LEMMA StepEnds ==
  ASSUME IndInv, NEW phase \in EndPhases, Ends(phase)
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1> DEFINE n == IF d.active THEN d.u.n ELSE CHOOSE x \in Converging : TRUE
  <1>1. /\ leader /\ (d.active \/ Converging # {})
        /\ (d.active /\ d.u.phase = "committed" => phase = "committed")
        /\ d' = [d EXCEPT !.ended = Append(@, <<n, phase>>), !.active = FALSE, !.u = NoUpdate]
        /\ serves' = serves /\ leader' = leader
        /\ failed' = IF phase = "committed" THEN failed ELSE failed \cup {n}
    <2>1. KeepEnds(Append(d.ended, <<n, phase>>)) = Append(d.ended, <<n, phase>>)
      BY DEF KeepEnds
    <2> QED
      BY <2>1 DEF Ends
  <1>2. n \in 1..MaxRevision
    <2>1. CASE d.active
      BY <2>1 DEF FlightInv
    <2>2. CASE ~d.active
      BY <2>2, <1>1 DEF Converging
    <2> QED
      BY <2>1, <2>2
  \* The update of `current` that ends commits.
  <1>3. n = d.cur /\ d.cur # 0 => phase = "committed"
    <2>1. CASE d.active
      BY <2>1, <1>1 DEF FlightInv
    <2>2. CASE ~d.active
      <3>1. n \in DOMAIN d.revs /\ d.revs[n].result = "converging"
        BY <2>2, <1>1 DEF Converging
      <3> QED
        BY <3>1 DEF CurrentConverged
    <2> QED
      BY <2>1, <2>2
  <1>4. /\ DaemonShape(d') /\ d'.active = FALSE /\ d'.cur = d.cur /\ d'.revs = d.revs
        /\ d'.ended = Append(d.ended, <<n, phase>>)
    BY <1>1, ShapeFlight
  <1>5. <<n, phase>> \in (0..MaxRevision) \X EndPhases
    BY <1>2
  <1>6. /\ d'.ended \in Seq((0..MaxRevision) \X EndPhases)
        /\ DOMAIN d'.ended = 1..(Len(d.ended) + 1)
        /\ \A k \in 1..Len(d.ended) : d'.ended[k] = d.ended[k]
        /\ d'.ended[Len(d.ended) + 1] = <<n, phase>>
    <2>1. Append(d.ended, <<n, phase>>) \in Seq((0..MaxRevision) \X EndPhases)
          /\ Len(Append(d.ended, <<n, phase>>)) = Len(d.ended) + 1
          /\ \A k \in 1..Len(d.ended) : Append(d.ended, <<n, phase>>)[k] = d.ended[k]
          /\ Append(d.ended, <<n, phase>>)[Len(d.ended) + 1] = <<n, phase>>
      BY <1>5, AppendProperties
    <2>2. DOMAIN Append(d.ended, <<n, phase>>) = 1..(Len(d.ended) + 1)
      BY <2>1, LenProperties
    <2> QED
      BY <1>4, <2>1, <2>2
  <1>7. TypeInv'
    BY <1>1, <1>2, <1>4, <1>6
  <1>8. CurrentConverged' /\ ServesCurrent' /\ FlightInv'
    BY <1>1, <1>4 DEF CurrentConverged, ServesCurrent, FlightInv
  <1>9. CommittedEnds'
    <2> SUFFICES ASSUME d'.cur # 0, UpdateFailed(d', d'.cur) PROVE FALSE
      BY DEF CommittedEnds
    <2>1. \E k \in DOMAIN d'.ended : d'.ended[k] = <<d.cur, "rolled_back">> \/ d'.ended[k] = <<d.cur, "abandoned">>
      BY <1>4 DEF UpdateFailed, UpdateEnded
    <2>2. PICK k \in DOMAIN d'.ended : d'.ended[k] = <<d.cur, "rolled_back">> \/ d'.ended[k] = <<d.cur, "abandoned">>
      BY <2>1
    <2>3. Len(d.ended) \in Nat /\ DOMAIN d.ended = 1..Len(d.ended)
      BY LenProperties
    <2>4. CASE k = Len(d.ended) + 1
      <3>1. n = d.cur /\ (phase = "rolled_back" \/ phase = "abandoned")
        BY <2>2, <2>4, <1>6
      <3> QED
        BY <3>1, <1>3, <1>4
    <2>5. CASE k \in 1..Len(d.ended)
      <3>1. d.ended[k] = <<d.cur, "rolled_back">> \/ d.ended[k] = <<d.cur, "abandoned">>
        BY <2>2, <2>5, <1>6
      <3>2. UpdateFailed(d, d.cur)
        BY <3>1, <2>3, <2>5 DEF UpdateFailed, UpdateEnded
      <3> QED
        BY <3>2, <1>4 DEF CommittedEnds
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, <1>6
  <1>10. FailedInv'
    <2> SUFFICES ASSUME NEW m \in 1..MaxRevision
                 PROVE  m \in failed' <=> UpdateFailed(d', m)
      BY <1>1, <1>2 DEF FailedInv
    <2>1. Len(d.ended) \in Nat /\ DOMAIN d.ended = 1..Len(d.ended)
      BY LenProperties
    <2>2. UpdateFailed(d', m) <=> UpdateFailed(d, m) \/ (m = n /\ phase \in {"rolled_back", "abandoned"})
      BY <1>4, <1>6, <2>1 DEF UpdateFailed, UpdateEnded
    <2> QED
      BY <1>1, <2>2 DEF FailedInv, IndInv, EndPhases
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10

LEMMA StepConverge ==
  ASSUME IndInv, Converge
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF Converge
  <1> USE <1>f0
  <1> DEFINE n == CHOOSE x \in Converging : TRUE
             inp == [k |-> "converged", rev |-> n]
  <1>1. leader /\ Converging # {} /\ Allowed(d, inp) /\ d' = Step(d, inp)
        /\ serves' = n /\ leader' = leader
    BY DEF Converge
  <1>2. /\ n \in DOMAIN d.revs /\ n \in 1..MaxRevision /\ ~UpdateFailed(d, n)
        /\ (~InFlight(d, n) \/ d.u.phase = "committed")
    BY <1>1 DEF Converging, Allowed, ConvergeAllowed
  <1> DEFINE d0 == SetRev(d, n, [d.revs[n] EXCEPT !.result = "converged"])
             d1 == [d0 EXCEPT !.cur = n]
  <1>3. d' = Prune(d1)
    <2>1. inp.k \in RevisionInputs
      BY DEF RevisionInputs
    <2>2. Step(d, inp) = RevisionStep(d, inp)
      BY <2>1, StepRevision
    <2> QED
      BY <1>1, <2>2 DEF RevisionStep
  <1>4. /\ DaemonShape(d0) /\ d0.active = d.active /\ d0.u = d.u /\ d0.ended = d.ended
        /\ DOMAIN d0.revs = DOMAIN d.revs
        /\ \A m \in DOMAIN d.revs :
             d0.revs[m] = IF m = n THEN [d.revs[n] EXCEPT !.result = "converged"] ELSE d.revs[m]
    BY <1>2, SetRevShape
  <1>5. /\ DaemonShape(d1) /\ d1.active = d.active /\ d1.u = d.u /\ d1.cur = n /\ d1.ended = d.ended
        /\ d1.revs = d0.revs
    BY <1>4, ShapeCur
  <1>6. /\ DaemonShape(d') /\ d'.active = d.active /\ d'.u = d.u /\ d'.cur = n /\ d'.ended = d.ended
        /\ DOMAIN d'.revs \subseteq DOMAIN d.revs
        /\ \A m \in DOMAIN d'.revs : d'.revs[m] = d0.revs[m]
        /\ n \in DOMAIN d'.revs
    BY <1>2, <1>3, <1>4, <1>5, PruneProps
  <1>7. [d.revs[n] EXCEPT !.result = "converged"] \in [result : RevResults]
        /\ [d.revs[n] EXCEPT !.result = "converged"].result = "converged"
    BY <1>2 DEF RevResults
  <1>8. TypeInv'
    BY <1>1, <1>2, <1>4, <1>6, <1>7
  <1>9. CurrentConverged'
    BY <1>2, <1>4, <1>6, <1>7 DEF CurrentConverged
  <1>10. CommittedEnds'
    BY <1>2, <1>6 DEF CommittedEnds, UpdateFailed, UpdateEnded
  <1>11. ServesCurrent'
    BY <1>1, <1>6 DEF ServesCurrent
  <1>12. FlightInv'
    BY <1>2, <1>6 DEF FlightInv, InFlight
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>6 DEF Converge
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>ff

LEMMA StepEnd ==
  ASSUME IndInv, End
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF End
  <1> USE <1>f0
  <1> DEFINE n == CHOOSE x \in Converging : TRUE
             inp == [k |-> "ended", rev |-> n, outcome |-> "rolled_back"]
  <1>1. leader /\ Converging # {} /\ d' = Step(d, inp) /\ serves' = serves /\ leader' = leader
    BY DEF End
  <1>2. n \in DOMAIN d.revs /\ d.revs[n].result = "converging" /\ n # d.cur
    BY <1>1 DEF Converging, CurrentConverged
  <1>3. d' = SetRev(d, n, [d.revs[n] EXCEPT !.result = "rolled_back"])
    <2>1. inp.k \in RevisionInputs
      BY DEF RevisionInputs
    <2>2. Step(d, inp) = RevisionStep(d, inp)
      BY <2>1, StepRevision
    <2> QED
      BY <1>1, <2>2 DEF RevisionStep
  <1>4. /\ DaemonShape(d') /\ d'.active = d.active /\ d'.u = d.u /\ d'.cur = d.cur /\ d'.ended = d.ended
        /\ DOMAIN d'.revs = DOMAIN d.revs
        /\ \A m \in DOMAIN d.revs :
             d'.revs[m] = IF m = n THEN [d.revs[n] EXCEPT !.result = "rolled_back"] ELSE d.revs[m]
    BY <1>2, <1>3, SetRevShape
  <1>5. [d.revs[n] EXCEPT !.result = "rolled_back"] \in [result : RevResults]
    BY <1>2 DEF RevResults
  <1>6. TypeInv'
    BY <1>1, <1>4, <1>5
  <1>7. CurrentConverged' /\ CommittedEnds' /\ ServesCurrent'
    BY <1>1, <1>2, <1>4 DEF CurrentConverged, CommittedEnds, UpdateFailed, UpdateEnded, ServesCurrent
  <1>8. FlightInv'
    BY <1>4 DEF FlightInv
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>4 DEF End
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>6, <1>7, <1>8, <1>ff

LEMMA StepDiscard ==
  ASSUME IndInv, NEW n \in 1..MaxRevision, Discard(n)
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF Discard
  <1> USE <1>f0
  <1>1. n \in DOMAIN d.revs /\ n # d.cur /\ n \notin Converging
        /\ d' = [d EXCEPT !.revs = [x \in DOMAIN @ \ {n} |-> @[x]]]
        /\ serves' = serves /\ leader' = leader
    BY DEF Discard
  <1>2. /\ DaemonShape(d') /\ d'.active = d.active /\ d'.u = d.u /\ d'.cur = d.cur /\ d'.ended = d.ended
        /\ DOMAIN d'.revs = DOMAIN d.revs \ {n}
        /\ \A m \in DOMAIN d'.revs : d'.revs[m] = d.revs[m]
    BY <1>1 DEF DaemonShape
  <1>3. TypeInv'
    BY <1>1, <1>2
  <1>4. CurrentConverged' /\ CommittedEnds' /\ ServesCurrent'
    BY <1>1, <1>2 DEF CurrentConverged, CommittedEnds, UpdateFailed, UpdateEnded, ServesCurrent
  <1>5. FlightInv'
    BY <1>2 DEF FlightInv
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>2 DEF Discard
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>3, <1>4, <1>5, <1>ff

LEMMA StepCrash ==
  ASSUME IndInv, Crash
  PROVE  IndInv'
  BY DEF Crash, IndInv, TypeInv, TypeOK, FlightInv, CurrentConverged, CommittedEnds, ServesCurrent, FailedInv,
         UpdateFailed, UpdateEnded

LEMMA StepRestart ==
  ASSUME IndInv, Restart
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>f0. failed' = failed
    BY DEF Restart
  <1> USE <1>f0
  <1> DEFINE abInp == [k |-> "abandon"]
             d1a == Step(d, abInp)
             d1 == [d1a EXCEPT !.active = FALSE, !.u = NoUpdate]
  <1>1. ~leader /\ leader' = TRUE
        /\ IF d.cur = 0 THEN d' = d1 /\ serves' = 0
           ELSE LET n == d1.cur
                    inp == [k |-> "start", rev |-> n]
                IN Allowed(d1, inp) /\ d' = Step(d1, inp) /\ serves' = n
    BY DEF Restart
  <1>2. d1a = [d EXCEPT !.revs = [m \in DOMAIN d.revs |->
                                   IF d.revs[m].result = "converging"
                                   THEN [d.revs[m] EXCEPT !.result = "abandoned"]
                                   ELSE d.revs[m]]]
    <2>1. abInp.k \in RevisionInputs
      BY DEF RevisionInputs
    <2>2. Step(d, abInp) = RevisionStep(d, abInp)
      BY <2>1, StepRevision
    <2> QED
      BY <2>2 DEF RevisionStep
  <1>3a. /\ DaemonShape(d1a) /\ d1a.cur = d.cur /\ d1a.ended = d.ended
         /\ DOMAIN d1a.revs = DOMAIN d.revs
         /\ \A m \in DOMAIN d.revs :
              d1a.revs[m] = IF d.revs[m].result = "converging"
                            THEN [d.revs[m] EXCEPT !.result = "abandoned"]
                            ELSE d.revs[m]
    BY <1>2, ShapeRevs
  <1>3. /\ DaemonShape(d1) /\ d1.active = FALSE /\ d1.cur = d.cur /\ d1.ended = d.ended
        /\ DOMAIN d1.revs = DOMAIN d.revs
        /\ \A m \in DOMAIN d.revs :
             d1.revs[m] = IF d.revs[m].result = "converging"
                          THEN [d.revs[m] EXCEPT !.result = "abandoned"]
                          ELSE d.revs[m]
    BY <1>3a, ShapeFlight
  <1>4. d' = d1 /\ serves' = d.cur
    <2>1. CASE d.cur = 0
      BY <2>1, <1>1
    <2>2. CASE d.cur # 0
      <3> DEFINE inp == [k |-> "start", rev |-> d1.cur]
      <3>1. inp.k \in RevisionInputs
        BY DEF RevisionInputs
      <3>2. Step(d1, inp) = RevisionStep(d1, inp)
        BY <3>1, StepRevision
      <3>3. RevisionStep(d1, inp) = d1
        BY DEF RevisionStep
      <3> QED
        BY <2>2, <1>1, <1>3, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1>5. \A m \in DOMAIN d.revs : d1.revs[m] \in [result : RevResults]
    BY <1>3 DEF RevResults
  <1>6. TypeInv'
    BY <1>1, <1>3, <1>4, <1>5
  <1>7. CurrentConverged'
    BY <1>3, <1>4 DEF CurrentConverged
  <1>8. CommittedEnds'
    BY <1>3, <1>4 DEF CommittedEnds, UpdateFailed, UpdateEnded
  <1>9. ServesCurrent'
    BY <1>1, <1>3, <1>4 DEF ServesCurrent
  <1>10. FlightInv'
    BY <1>3, <1>4 DEF FlightInv
  <1>f. failed' = failed /\ d'.ended = d.ended
    BY <1>3, <1>4 DEF Restart
  <1>ff. FailedInv'
    BY <1>f DEF FailedInv, UpdateFailed, UpdateEnded
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10, <1>ff

LEMMA StepRecover ==
  ASSUME IndInv, Recover
  PROVE  IndInv'
  <1> USE Assumptions DEF Design, Sizes, IndInv, TypeInv, TypeOK
  <1>1. /\ leader /\ ~d.active
        /\ d' = [d EXCEPT !.ended = Append(@, <<0, "committed">>)]
        /\ serves' = serves /\ leader' = leader /\ failed' = failed
    <2>1. KeepEnds(Append(d.ended, <<0, "committed">>)) = Append(d.ended, <<0, "committed">>)
      BY DEF KeepEnds
    <2> QED
      BY <2>1 DEF Recover
  <1>2. /\ DaemonShape(d') /\ d'.active = d.active /\ d'.u = d.u /\ d'.cur = d.cur /\ d'.revs = d.revs
        /\ d'.ended = Append(d.ended, <<0, "committed">>)
    BY <1>1 DEF DaemonShape
  <1>3. /\ d'.ended \in Seq((0..MaxRevision) \X EndPhases)
        /\ Len(d.ended) \in Nat /\ DOMAIN d.ended = 1..Len(d.ended)
        /\ DOMAIN d'.ended = 1..(Len(d.ended) + 1)
        /\ \A k \in 1..Len(d.ended) : d'.ended[k] = d.ended[k]
        /\ d'.ended[Len(d.ended) + 1] = <<0, "committed">>
    <2>1. <<0, "committed">> \in (0..MaxRevision) \X EndPhases
      BY DEF EndPhases
    <2> QED
      BY <1>2, <2>1, AppendProperties, LenProperties
  <1>4. \A m : UpdateFailed(d', m) <=> UpdateFailed(d, m)
    BY <1>3 DEF UpdateFailed, UpdateEnded
  <1>5. TypeInv'
    BY <1>1, <1>2, <1>3
  <1>6. CurrentConverged' /\ CommittedEnds' /\ ServesCurrent' /\ FlightInv' /\ FailedInv'
    BY <1>1, <1>2, <1>4 DEF CurrentConverged, CommittedEnds, ServesCurrent, FlightInv, FailedInv
  <1> QED
    BY <1>5, <1>6

LEMMA Stutter ==
  ASSUME IndInv, UNCHANGED vars
  PROVE  IndInv'
  BY DEF vars, IndInv, TypeInv, TypeOK, FlightInv, DaemonShape, CurrentConverged, CommittedEnds,
         UpdateFailed, UpdateEnded, ServesCurrent, FailedInv

THEOREM IndStep == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
    OBVIOUS
  <1>1. CASE Begin
    BY <1>1, StepBegin
  <1>2. CASE Converge
    BY <1>2, StepConverge
  <1>3. CASE End
    BY <1>3, StepEnd
  <1>4. CASE Crash
    BY <1>4, StepCrash
  <1>5. CASE Restart
    BY <1>5, StepRestart
  <1>6. CASE \E phase \in {"committed", "rolled_back", "abandoned"} : Ends(phase)
    BY <1>6, StepEnds DEF EndPhases
  <1>7. CASE \E n \in 1..MaxRevision : Discard(n)
    BY <1>7, StepDiscard
  <1>8. CASE UNCHANGED vars
    BY <1>8, Stutter
  <1>9. CASE \E phase \in {"trial", "committed"} : Moves(phase)
    BY <1>9, StepMoves
  <1>10. CASE Recover
    BY <1>10, StepRecover
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF Next

THEOREM Invariant == Spec => []IndInv
  <1>1. Init => IndInv
    BY InitInv
  <1>2. IndInv /\ [Next]_vars => IndInv'
    BY IndStep
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

THEOREM Safe == Spec => [](CurrentConverged /\ CurrentCommitted /\ ServesCurrent)
  <1>1. IndInv => CurrentConverged /\ CurrentCommitted /\ ServesCurrent
    BY InvSafe
  <1> QED
    BY <1>1, Invariant, PTL

-----------------------------------------------------------------------------
(* A change ends unconverged only while no other committed update is in    *)
(* flight (`WaitsForCommitted`): only `End` turns a converging revision to  *)
(* rolled back, and it is allowed only then (`EndAllowed`).                 *)

LEMMA StepWaits ==
  ASSUME TypeInv, [Next]_vars
  PROVE  \A n \in DOMAIN d.revs :
           (d.revs[n].result = "converging" /\ n \in DOMAIN d'.revs /\ d'.revs[n].result = "rolled_back")
              => ~(d.active /\ d.u.n # n /\ d.u.phase = "committed")
  <1> USE Assumptions DEF Design, Sizes
  <1> SUFFICES ASSUME NEW n \in DOMAIN d.revs, d.revs[n].result = "converging", n \in DOMAIN d'.revs,
                      d'.revs[n].result = "rolled_back"
               PROVE  ~(d.active /\ d.u.n # n /\ d.u.phase = "committed")
    OBVIOUS
  <1>1. CASE End
    <2> DEFINE m == CHOOSE x \in Converging : TRUE
               inp == [k |-> "ended", rev |-> m, outcome |-> "rolled_back"]
    <2>1. Allowed(d, inp) /\ d' = Step(d, inp) /\ Converging # {}
      BY <1>1 DEF End
    <2>2. m \in DOMAIN d.revs /\ EndAllowed(d, m)
      BY <2>1 DEF Allowed, Converging
    <2>3. d' = SetRev(d, m, [d.revs[m] EXCEPT !.result = "rolled_back"])
      <3>1. Step(d, inp) = RevisionStep(d, inp)
        BY StepRevision DEF RevisionInputs
      <3> QED
        BY <2>1, <3>1 DEF RevisionStep
    <2>4. DOMAIN d'.revs = DOMAIN d.revs
          /\ \A x \in DOMAIN d.revs : d'.revs[x] = IF x = m THEN [d.revs[m] EXCEPT !.result = "rolled_back"]
                                                     ELSE d.revs[x]
      BY <2>2, <2>3, SetRevShape DEF TypeInv
    <2>5. n = m
      BY <2>4
    <2> QED
      BY <2>2, <2>5 DEF EndAllowed
  <1>2. CASE ~End
    <2>1. CASE Restart
      <3> DEFINE d1a == Step(d, [k |-> "abandon"])
                 d1 == [d1a EXCEPT !.active = FALSE, !.u = NoUpdate]
      <3>1. d1a = [d EXCEPT !.revs = [x \in DOMAIN d.revs |->
                                       IF d.revs[x].result = "converging"
                                       THEN [d.revs[x] EXCEPT !.result = "abandoned"]
                                       ELSE d.revs[x]]]
        BY StepRevision DEF RevisionInputs, RevisionStep
      <3>2. DOMAIN d1.revs = DOMAIN d.revs
            /\ \A x \in DOMAIN d.revs : d1.revs[x] = IF d.revs[x].result = "converging"
                                                    THEN [d.revs[x] EXCEPT !.result = "abandoned"]
                                                    ELSE d.revs[x]
        BY <3>1, ShapeRevs, ShapeFlight DEF TypeInv
      <3>3. d' = d1
        <4>1. d.cur # 0 => Step(d1, [k |-> "start", rev |-> d1.cur]) = d1
          BY StepRevision DEF RevisionInputs, RevisionStep
        <4> QED
          BY <2>1, <4>1 DEF Restart
      <3>4. d.revs[n] \in [result : RevResults]
        BY DEF TypeInv
      <3> QED
        BY <3>2, <3>3, <3>4
    <2>2. CASE ~Restart
      <3>1. d'.revs[n].result # "rolled_back"
        <4>1. CASE Converge
          <5> DEFINE m == CHOOSE x \in Converging : TRUE
                     d0 == SetRev(d, m, [d.revs[m] EXCEPT !.result = "converged"])
          <5>1. d' = Prune([d0 EXCEPT !.cur = m]) /\ Converging # {} /\ m \in DOMAIN d.revs
            BY <4>1, StepRevision DEF Converge, RevisionInputs, RevisionStep, Converging
          <5>2. DOMAIN d0.revs = DOMAIN d.revs
                /\ \A x \in DOMAIN d.revs : d0.revs[x] = IF x = m THEN [d.revs[m] EXCEPT !.result = "converged"]
                                                        ELSE d.revs[x]
            BY <5>1, SetRevShape DEF TypeInv
          <5>2a. DaemonShape(d0)
            BY SetRevShape DEF TypeInv
          <5>2b. DaemonShape([d0 EXCEPT !.cur = m]) /\ [d0 EXCEPT !.cur = m].revs = d0.revs
            BY <5>2a, ShapeCur
          <5>3. \A x \in DOMAIN d'.revs : d'.revs[x] = d0.revs[x]
            BY <5>1, <5>2b, PruneProps
          <5>4. d.revs[n] \in [result : RevResults]
            BY DEF TypeInv
          <5> QED
            BY <5>2, <5>3, <5>4
        <4>2. CASE Begin
          <5> DEFINE nx == IF DOMAIN d.revs = {} THEN d.cur + 1 ELSE Newest(DOMAIN d.revs) + 1
          <5>1. d' = SetRev(d, nx, [result |-> "converging"])
            BY <4>2, StepRevision DEF Begin, RevisionInputs, RevisionStep
          <5> QED
            BY <5>1, SetRevShape DEF TypeInv
        <4>3. CASE ~Converge /\ ~Begin
          <5>0. DaemonShape(d)
            BY DEF TypeInv
          <5>1. d'.revs = d.revs \/ \E x \in 1..MaxRevision : Discard(x)
            <6>1. CASE \E ph \in {"trial", "committed"} : Moves(ph)
              BY <6>1, <5>0 DEF Moves, DaemonShape
            <6>2. CASE \E ph \in {"committed", "rolled_back", "abandoned"} : Ends(ph)
              BY <6>2, <5>0 DEF Ends, DaemonShape
            <6>3. CASE Recover
              BY <6>3, <5>0 DEF Recover, DaemonShape
            <6>4. CASE Crash \/ UNCHANGED vars
              BY <6>4 DEF Crash, vars
            <6>5. CASE \E x \in 1..MaxRevision : Discard(x)
              BY <6>5
            <6> QED
              BY <4>3, <1>2, <2>2, <6>1, <6>2, <6>3, <6>4, <6>5 DEF Next
          <5>2. CASE \E x \in 1..MaxRevision : Discard(x)
            <6>1. PICK x \in 1..MaxRevision : Discard(x)
              BY <5>2
            <6> QED
              BY <6>1 DEF Discard, TypeInv, DaemonShape
          <5> QED
            BY <5>1, <5>2
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>1
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2

THEOREM WaitsHolds == Spec => WaitsForCommitted
  <1>1. IndInv /\ [Next]_vars
          => [\A n \in DOMAIN d.revs :
                (d.revs[n].result = "converging" /\ n \in DOMAIN d'.revs /\ d'.revs[n].result = "rolled_back")
                   => ~(d.active /\ d.u.n # n /\ d.u.phase = "committed")]_vars
    BY StepWaits DEF IndInv
  <1> QED
    BY <1>1, Invariant, PTL DEF Spec, WaitsForCommitted
=============================================================================
