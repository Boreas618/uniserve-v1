----------------------------- MODULE DeviceStep -----------------------------
(***************************************************************************)
(* Unbounded TLAPS inductive step (`IndInv /\ [Next]_vars => IndInv'`) and *)
(* main safety theorem (`THEOREM Safe == Spec => []Safety`) for            *)
(* `Device.tla` under `Design /\ Sizes`.                                   *)
(***************************************************************************)
EXTENDS DeviceInductive

(***************************************************************************)
(* Small reusable frame lemmas for sequence and stream-append steps.       *)
(***************************************************************************)

LEMMA AppendProps ==
    ASSUME NEW S, NEW seq \in Seq(S), NEW x \in S
    PROVE  /\ Len(seq) \in Nat
           /\ Append(seq, x) \in Seq(S)
           /\ Len(Append(seq, x)) = Len(seq) + 1
           /\ \A i \in 1..Len(seq) : Append(seq, x)[i] = seq[i]
           /\ Append(seq, x)[Len(seq) + 1] = x
    BY AppendProperties, LenProperties

LEMMA StreamAppendProps ==
    ASSUME NEW it \in [Streams -> Seq(Item)], NEW s \in Streams, NEW ni \in Item,
           NEW it2, it2 = [it EXCEPT ![s] = Append(@, ni)]
    PROVE  /\ it2 \in [Streams -> Seq(Item)]
           /\ Len(it[s]) \in Nat
           /\ Len(it2[s]) = Len(it[s]) + 1
           /\ it2[s][Len(it[s]) + 1] = ni
           /\ \A t \in Streams : t # s => it2[t] = it[t]
           /\ \A t \in Streams : Len(it[t]) \in Nat /\ Len(it2[t]) \in Nat /\ Len(it[t]) <= Len(it2[t])
           /\ \A t \in Streams : \A i \in 1..Len(it[t]) : it2[t][i] = it[t][i]
    <1>1. it[s] \in Seq(Item)
        OBVIOUS
    <1>2. /\ Len(it[s]) \in Nat
          /\ Append(it[s], ni) \in Seq(Item)
          /\ Len(Append(it[s], ni)) = Len(it[s]) + 1
          /\ \A i \in 1..Len(it[s]) : Append(it[s], ni)[i] = it[s][i]
          /\ Append(it[s], ni)[Len(it[s]) + 1] = ni
        BY <1>1, AppendProps
    <1>3. /\ it2 \in [Streams -> Seq(Item)]
          /\ it2[s] = Append(it[s], ni)
          /\ \A t \in Streams : t # s => it2[t] = it[t]
        BY <1>2
    <1>4. \A t \in Streams : Len(it[t]) \in Nat /\ Len(it2[t]) \in Nat
        BY <1>3, LenProperties
    <1> QED
        BY <1>2, <1>3, <1>4

LEMMA StreamAppendPreserves ==
    ASSUME IndInv,
           NEW s \in Streams, NEW ni \in Item,
           NEW it2, it2 = [items EXCEPT ![s] = Append(@, ni)]
    PROVE  /\ \A u \in UseIds :
                  /\ uses[u].pos < Len(it2[uses[u].stream])
                  /\ it2[uses[u].stream][uses[u].pos + 1] = [kind |-> "use", id |-> u]
                  /\ \A e \in uses[u].entries : EntryStream[e] = uses[u].stream
           /\ \A p \in PointIds :
                  /\ points[p].pos < Len(it2[points[p].stream])
                  /\ it2[points[p].stream][points[p].pos + 1] = [kind |-> "record", id |-> p]
                  /\ points[p].cover[points[p].stream] = points[p].pos
           /\ \A st \in Streams : \A i \in 1..passed[st] :
                  it2[st][i] = items[st][i]
    <1>1. /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(it2[t]) \in Nat
                                /\ Len(items[t]) <= Len(it2[t])
          /\ \A t \in Streams : \A i \in 1..Len(items[t]) : it2[t][i] = items[t][i]
        BY StreamAppendProps DEF IndInv, TypeOK
    <1>2. \A u \in UseIds :
              /\ uses[u].pos < Len(it2[uses[u].stream])
              /\ it2[uses[u].stream][uses[u].pos + 1] = [kind |-> "use", id |-> u]
              /\ \A e \in uses[u].entries : EntryStream[e] = uses[u].stream
        <2> SUFFICES ASSUME NEW u \in UseIds
                     PROVE  /\ uses[u].pos < Len(it2[uses[u].stream])
                            /\ it2[uses[u].stream][uses[u].pos + 1] = [kind |-> "use", id |-> u]
                            /\ \A e \in uses[u].entries : EntryStream[e] = uses[u].stream
            OBVIOUS
        <2>1. uses[u].stream \in Streams /\ uses[u].pos \in Nat
              /\ uses[u].pos < Len(items[uses[u].stream])
            BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
        <2>2. uses[u].pos + 1 \in 1..Len(items[uses[u].stream])
            BY <1>1, <2>1
        <2> QED
            BY <1>1, <2>1, <2>2 DEF IndInv, UsesPlaced
    <1>3. \A p \in PointIds :
              /\ points[p].pos < Len(it2[points[p].stream])
              /\ it2[points[p].stream][points[p].pos + 1] = [kind |-> "record", id |-> p]
              /\ points[p].cover[points[p].stream] = points[p].pos
        <2> SUFFICES ASSUME NEW p \in PointIds
                     PROVE  /\ points[p].pos < Len(it2[points[p].stream])
                            /\ it2[points[p].stream][points[p].pos + 1] = [kind |-> "record", id |-> p]
                            /\ points[p].cover[points[p].stream] = points[p].pos
            OBVIOUS
        <2>1. points[p].stream \in Streams /\ points[p].pos \in Nat
              /\ points[p].pos < Len(items[points[p].stream])
            BY DEF IndInv, TypeOK, PointsPlaced, Point, PointIds
        <2>2. points[p].pos + 1 \in 1..Len(items[points[p].stream])
            BY <1>1, <2>1
        <2> QED
            BY <1>1, <2>1, <2>2 DEF IndInv, PointsPlaced
    <1>4. \A st \in Streams : \A i \in 1..passed[st] : it2[st][i] = items[st][i]
        <2> SUFFICES ASSUME NEW st \in Streams, NEW i \in 1..passed[st]
                     PROVE  it2[st][i] = items[st][i]
            OBVIOUS
        <2>1. passed[st] \in Nat /\ passed[st] <= Len(items[st])
            BY DEF IndInv, TypeOK
        <2>2. i \in 1..Len(items[st])
            BY <1>1, <2>1
        <2> QED
            BY <1>1, <2>2
    <1> QED
        BY <1>2, <1>3, <1>4

(***************************************************************************)
(* Action Lemmas (17 actions of `Device.tla`).                             *)
(***************************************************************************)

LEMMA StepLose ==
    ASSUME IndInv, NEW s \in Streams, Lose(s)
    PROVE  IndInv'
    <1>1. TypeOK' /\ ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced'
        BY DEF IndInv, TypeOK, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced,
               UseIds, PointIds, LeaseIds, Lose, tables
    <1>2. RangesValid' /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed'
        BY DEF IndInv, RangesValid, CoversRecorded, Horizons, WaitsPassed, CoversPassed,
               PointIds, PointPassed, IsWaitMax, Lose, tables
    <1>3. Truth' /\ Ordered' /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
        BY DEF IndInv, Truth, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
               UseIds, LeaseIds, UsePassed, Ended, Conflict, Lose, tables
    <1>4. TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, Ended, IsTblAt, Lose, tables
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepObserve ==
    ASSUME IndInv, NEW p \in PointIds, Observe(p)
    PROVE  IndInv'
    <1>1. TypeOK'
        BY DEF IndInv, TypeOK, Observe, tables, Point, PointIds, Max
    <1>2. Truth'
        <2> SUFFICES ASSUME NEW t \in Streams PROVE observed'[t] <= passed'[t]
            BY DEF Truth
        <2>1. points[p].cover[t] <= passed[t]
            BY DEF IndInv, CoversPassed, Observe
        <2>2. observed[t] <= passed[t] /\ observed[t] \in Nat /\ passed[t] \in Nat
              /\ points[p].cover[t] \in Nat
            BY DEF IndInv, TypeOK, Truth, Point, PointIds
        <2> QED
            BY <2>1, <2>2 DEF Observe, Max
    <1>3. \A u \in UseIds : Ended(u) => Ended(u)'
        <2> SUFFICES ASSUME NEW u \in UseIds, Ended(u) PROVE Ended(u)'
            OBVIOUS
        <2>1. uses[u].stream \in Streams /\ uses[u].pos \in Nat
              /\ observed[uses[u].stream] \in Nat
              /\ points[p].cover[uses[u].stream] \in Nat
            BY DEF IndInv, TypeOK, Use, UseIds, Point, PointIds
        <2>2. observed'[uses[u].stream] \in Nat
              /\ observed[uses[u].stream] <= observed'[uses[u].stream]
            BY <2>1 DEF Observe, Max
        <2> QED
            BY <2>1, <2>2 DEF Ended, Observe
    <1>4. CompletionRule' /\ LeaseRule' /\ EntriesSafe'
        BY <1>3 DEF IndInv, CompletionRule, LeaseRule, EntriesSafe, Observe, tables,
                    UseIds, LeaseIds, IsTblAt
    <1>5. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               UseIds, PointIds, LeaseIds, Observe, tables
    <1>6. CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed'
        BY DEF IndInv, CoversRecorded, Horizons, WaitsPassed, CoversPassed,
               PointIds, PointPassed, IsWaitMax, Observe, tables
    <1>7. Ordered' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, NoStaleEntry,
               UseIds, UsePassed, Conflict, IsTblAt, Observe, tables
    <1> QED
        BY <1>1, <1>2, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepReport ==
    ASSUME IndInv, NEW r \in Ranks, NEW n \in 1..MaxBatch, Report(r, n)
    PROVE  IndInv'
    <1>1. ~("UnawaitedWork" \in Hazards) /\ ~("UnawaitedMove" \in Hazards)
          /\ ~("FailedNotLost" \in Hazards)
        BY Assumptions DEF Design
    <1>2. TypeOK'
        BY Assumptions DEF IndInv, TypeOK, Report, tables, Sizes
    <1>3. CompletionRule'
        <2> SUFFICES ASSUME NEW u \in UseIds, uses[u].rank # NoRank,
                            uses[u].batch <= reported'[uses[u].rank]
                     PROVE  Ended(u)'
            BY DEF CompletionRule, Report, UseIds
        <2>1. CASE uses[u].rank = r
            <3>1. CASE uses[u].batch <= reported[r]
                BY <2>1, <3>1 DEF IndInv, CompletionRule, Report, Ended
            <3>2. CASE ~(uses[u].batch <= reported[r])
                <4>1. uses[u].batch \in Nat /\ reported[r] \in Nat /\ n \in Nat
                      /\ reported'[r] = n
                    BY Assumptions DEF IndInv, TypeOK, Use, UseIds, Report, Sizes
                <4>2. reported[r] < uses[u].batch /\ uses[u].batch <= n
                    BY <2>1, <3>2, <4>1
                <4> QED
                    BY <1>1, <2>1, <4>2 DEF Report, Ended
            <3> QED
                BY <3>1, <3>2
        <2>2. CASE uses[u].rank # r
            <3>1. uses[u].rank \in Ranks /\ reported'[uses[u].rank] = reported[uses[u].rank]
                BY <2>2 DEF IndInv, TypeOK, Use, UseIds, Report
            <3> QED
                BY <3>1 DEF IndInv, CompletionRule, Report, Ended
        <2> QED
            BY <2>1, <2>2
    <1>4. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               UseIds, PointIds, LeaseIds, Report, tables
    <1>5. CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               PointIds, PointPassed, IsWaitMax, Report, tables
    <1>6. Ordered' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
        BY DEF IndInv, Ordered, LeaseRule, Sourced, StreamOrdered,
               UseIds, LeaseIds, UsePassed, Ended, Conflict, Report, tables
    <1>7. TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, Ended, IsTblAt, Report, tables
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepGrant ==
    ASSUME IndInv, NEW x \in Ranges, Grant(x)
    PROVE  IndInv'
    <1>1. DEFINE nl == [range |-> x, epoch |-> epoch[x], live |-> TRUE]
    <1>2. nl \in Lease
        BY DEF IndInv, TypeOK, Grant, Lease, nl
    <1>3. /\ Len(leases) \in Nat
          /\ leases' \in Seq(Lease) /\ Len(leases') = Len(leases) + 1
          /\ \A i \in LeaseIds : leases'[i] = leases[i]
          /\ leases'[Len(leases) + 1] = nl
        BY <1>2, AppendProps DEF IndInv, TypeOK, Grant, LeaseIds, nl
    <1>4. TypeOK'
        BY <1>3 DEF IndInv, TypeOK, Grant, tables
    <1>5. UsesValid'
        BY <1>3 DEF IndInv, UsesValid, Grant, UseIds, LeaseIds
    <1>6. LeaseRule'
        <2>1. \A u \in UseIds :
                uses[u].range \in Direct =>
                    /\ uses[u].lease \in LeaseIds'
                    /\ leases'[uses[u].lease].range = uses[u].range
                    /\ leases'[uses[u].lease].epoch = uses[u].epoch
                    /\ Ended(u)' \/ leases'[uses[u].lease].live
            BY <1>3 DEF IndInv, LeaseRule, Grant, UseIds, LeaseIds, Ended
        <2>2. \A l \in LeaseIds' :
                leases'[l].live =>
                    /\ mapping'[leases'[l].range] # "free"
                    /\ epoch'[leases'[l].range] = leases'[l].epoch
            <3> SUFFICES ASSUME NEW l \in LeaseIds', leases'[l].live
                         PROVE  mapping'[leases'[l].range] # "free"
                                /\ epoch'[leases'[l].range] = leases'[l].epoch
                OBVIOUS
            <3>1. CASE l \in LeaseIds
                BY <1>3, <3>1 DEF IndInv, LeaseRule, Grant
            <3>2. CASE l = Len(leases) + 1
                BY <1>3, <3>2 DEF Grant, nl
            <3> QED
                BY <1>3, <3>1, <3>2 DEF LeaseIds
        <2> QED
            BY <2>1, <2>2 DEF LeaseRule, Grant, UseIds
    <1>7. ItemsNamed' /\ UsesPlaced' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, PointPassed, IsWaitMax, Grant, tables
    <1>8. Ordered' /\ CompletionRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Grant, tables
    <1> QED
        BY <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv

LEMMA StepReturn ==
    ASSUME IndInv, NEW l \in LeaseIds, Return(l)
    PROVE  IndInv'
    <1>1. ~("EarlyReturn" \in Hazards)
        BY Assumptions DEF Design
    <1>2. leases' \in Seq(Lease) /\ Len(leases') = Len(leases)
          /\ \A k \in LeaseIds :
               /\ leases'[k].range = leases[k].range
               /\ leases'[k].epoch = leases[k].epoch
               /\ (k # l => leases'[k].live = leases[k].live)
          /\ ~leases'[l].live
        BY DEF IndInv, TypeOK, Return, Lease, LeaseIds
    <1>3. TypeOK' /\ UsesValid'
        BY <1>2 DEF IndInv, TypeOK, UsesValid, Return, tables, UseIds, LeaseIds
    <1>4. LeaseRule'
        <2>1. \A u \in UseIds :
                uses[u].range \in Direct =>
                    /\ uses[u].lease \in LeaseIds'
                    /\ leases'[uses[u].lease].range = uses[u].range
                    /\ leases'[uses[u].lease].epoch = uses[u].epoch
                    /\ Ended(u)' \/ leases'[uses[u].lease].live
            <3> SUFFICES ASSUME NEW u \in UseIds, uses[u].range \in Direct
                         PROVE  /\ uses[u].lease \in LeaseIds'
                                /\ leases'[uses[u].lease].range = uses[u].range
                                /\ leases'[uses[u].lease].epoch = uses[u].epoch
                                /\ Ended(u)' \/ leases'[uses[u].lease].live
                OBVIOUS
            <3>1. CASE uses[u].lease = l
                BY <1>1, <1>2, <3>1 DEF IndInv, LeaseRule, Return, Ended, LeaseIds
            <3>2. CASE uses[u].lease # l
                BY <1>2, <3>2 DEF IndInv, LeaseRule, Return, Ended, LeaseIds
            <3> QED
                BY <3>1, <3>2
        <2>2. \A k \in LeaseIds' :
                leases'[k].live =>
                    /\ mapping'[leases'[k].range] # "free"
                    /\ epoch'[leases'[k].range] = leases'[k].epoch
            BY <1>2 DEF IndInv, LeaseRule, Return, LeaseIds
        <2> QED
            BY <2>1, <2>2 DEF LeaseRule, Return, UseIds
    <1>5. ItemsNamed' /\ UsesPlaced' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, PointPassed, IsWaitMax, Return, tables
    <1>6. Ordered' /\ CompletionRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Return, tables
    <1> QED
        BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepMap ==
    ASSUME IndInv, NEW x \in Ranges, Map(x)
    PROVE  IndInv'
    <1>1. ~("ReissueLive" \in Hazards)
        BY Assumptions DEF Design
    <1>2. mapping[x] = "free" /\ x \in Direct /\ x \notin Pages
        BY <1>1 DEF Map, Pages
    <1>3. TypeOK' /\ RangesValid'
        BY <1>2, Assumptions DEF IndInv, TypeOK, RangesValid, Map, tables, Sizes, Pages
    <1>4. LeaseRule'
        <2>1. \A l \in LeaseIds : leases[l].live => leases[l].range # x
            BY <1>2 DEF IndInv, LeaseRule
        <2> QED
            BY <2>1, Assumptions DEF IndInv, TypeOK, LeaseRule, Map, Sizes, UseIds, LeaseIds, Lease, Ended
    <1>5. Sourced'
        BY DEF IndInv, TypeOK, Sourced, Map, UseIds
    <1>6. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Map, tables
    <1>7. Ordered' /\ CompletionRule' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Map, tables
    <1> QED
        BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA StepPlace ==
    ASSUME IndInv, NEW x \in Ranges, Place(x)
    PROVE  IndInv'
    <1>1. ~("StaleContents" \in Hazards)
        BY Assumptions DEF Design
    <1>2. x \in Pages /\ x \notin Direct
        BY DEF Place, Pages
    <1>3. TypeOK' /\ Sourced'
        BY <1>1, Assumptions DEF IndInv, TypeOK, Sourced, Place, tables, Sizes, UseIds
    <1>4. LeaseRule'
        <2>1. \A l \in LeaseIds : leases[l].range # x
            BY <1>2 DEF IndInv, TypeOK, Lease, LeaseIds
        <2> QED
            BY <2>1, Assumptions DEF IndInv, TypeOK, LeaseRule, Place, Sizes, UseIds, LeaseIds, Lease, Ended
    <1>5. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Place, tables
    <1>6. Ordered' /\ CompletionRule' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Place, tables
    <1> QED
        BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepRelease ==
    ASSUME IndInv, NEW x \in Ranges, Release(x)
    PROVE  IndInv'
    <1>1. x \notin Pages
        BY DEF Release, Pages
    <1>2. TypeOK' /\ RangesValid' /\ LeaseRule'
        BY <1>1, Assumptions DEF IndInv, TypeOK, RangesValid, LeaseRule, Release, tables,
                                 Sizes, Pages, UseIds, LeaseIds, Lease, Ended
    <1>3. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Release, tables
    <1>4. Ordered' /\ CompletionRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Release, tables
    <1> QED
        BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepUnmap ==
    ASSUME IndInv, NEW x \in Ranges, Unmap(x)
    PROVE  IndInv'
    <1>1. ~("ReleaseOnMessage" \in Hazards)
        BY Assumptions DEF Design
    <1>2. x \notin Pages
        BY DEF Unmap, Pages
    <1>3. TypeOK' /\ RangesValid'
        BY <1>2, Assumptions DEF IndInv, TypeOK, RangesValid, Unmap, tables, Pages
    <1>4. LeaseRule'
        BY <1>1, Assumptions DEF IndInv, TypeOK, LeaseRule, Unmap, Sizes, UseIds, LeaseIds, Lease, Ended
    <1>5. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Unmap, tables
    <1>6. Ordered' /\ CompletionRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, UsePassed, Ended, Conflict, IsTblAt, Unmap, tables
    <1> QED
        BY <1>3, <1>4, <1>5, <1>6 DEF IndInv

LEMMA StepRemap ==
    ASSUME IndInv, NEW x \in Ranges, Remap(x)
    PROVE  IndInv'
    <1>1. Len(uses) \in Nat
        BY LenProperties DEF IndInv, TypeOK
    <1>2. TypeOK'
        BY <1>1 DEF IndInv, TypeOK, Remap, tables
    <1>3. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Remap, tables
    <1>4. Ordered' /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
               UseIds, LeaseIds, UsePassed, Ended, Conflict, IsTblAt, Remap, tables
    <1> QED
        BY <1>2, <1>3, <1>4 DEF IndInv

LEMMA StepGiveBack ==
    ASSUME IndInv, NEW u \in Units, GiveBack(u)
    PROVE  IndInv'
    <1>1. ~("GiveBackUncleared" \in Hazards) /\ ~("UnmapEarly" \in Hazards)
        BY Assumptions DEF Design
    <1>2. TypeOK' /\ TblHeld'
        BY <1>1 DEF IndInv, TypeOK, TblHeld, GiveBack, Slot
    <1>3. EntriesSafe'
        <2> SUFFICES ASSUME NEW a \in UseIds, NEW e \in uses[a].entries, NEW slot \in Slot,
                            ~Ended(a),
                            IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot),
                            slot.unit # NoUnit
                     PROVE  /\ held'[slot.unit]
                            /\ grown[slot.unit] = slot.grown
                            /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
            BY DEF EntriesSafe, GiveBack, UseIds, Ended
        <2>1. /\ held[slot.unit]
              /\ grown[slot.unit] = slot.grown
              /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
            BY DEF IndInv, EntriesSafe
        <2>2. slot.unit # u
            <3>1. ASSUME slot.unit = u PROVE FALSE
                <4>1. e \in Entries
                    BY DEF IndInv, TypeOK, Use, UseIds
                <4>2. tbl[e].unit # u
                    BY <1>1, <4>1 DEF GiveBack
                <4>3. tbl[e] # slot
                    BY <3>1, <4>2
                <4>4. a <= stamp[u]
                    BY <2>1, <3>1, <4>3
                <4>5. uses[a].entries # {}
                    OBVIOUS
                <4>6. Ended(a)
                    BY <1>1, <4>4, <4>5 DEF GiveBack
                <4> QED
                    BY <4>6
            <3> QED
                BY <3>1
        <2> QED
            BY <2>1, <2>2 DEF IndInv, TypeOK, GiveBack, Slot
    <1>4. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, GiveBack
    <1>5. Ordered' /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, NoStaleEntry,
               UseIds, LeaseIds, UsePassed, Ended, Conflict, IsTblAt, GiveBack
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepGrow ==
    ASSUME IndInv, NEW u \in Units, Grow(u)
    PROVE  IndInv'
    <1>1. ~("GrowReissue" \in Hazards)
        BY Assumptions DEF Design
    <1>2. TypeOK' /\ TblHeld'
        BY <1>1, Assumptions DEF IndInv, TypeOK, TblHeld, Grow, Sizes, Slot
    <1>3. EntriesSafe'
        <2> SUFFICES ASSUME NEW a \in UseIds, NEW e \in uses[a].entries, NEW slot \in Slot,
                            ~Ended(a),
                            IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot),
                            slot.unit # NoUnit
                     PROVE  /\ held'[slot.unit]
                            /\ grown'[slot.unit] = slot.grown
                            /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
            BY DEF EntriesSafe, Grow, UseIds, Ended
        <2>1. /\ held[slot.unit]
              /\ grown[slot.unit] = slot.grown
              /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
            BY DEF IndInv, EntriesSafe
        <2>2. slot.unit # u
            BY <2>1 DEF Grow
        <2> QED
            BY <2>1, <2>2 DEF IndInv, TypeOK, Grow, Slot
    <1>4. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
          /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed' /\ Truth'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               UseIds, PointIds, LeaseIds, PointPassed, IsWaitMax, Grow
    <1>5. Ordered' /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
          /\ TblCurrent' /\ DtblPassed' /\ NoStaleEntry'
        BY DEF IndInv, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
               TblCurrent, DtblPassed, NoStaleEntry,
               UseIds, LeaseIds, UsePassed, Ended, Conflict, IsTblAt, Grow
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA StepRecord ==
    ASSUME IndInv, NEW s \in Streams, Record(s)
    PROVE  IndInv'
    <1>1. DEFINE np == [stream |-> s, pos |-> Len(items[s]),
                        cover |-> [t \in Streams |->
                                     IF t = s THEN Len(items[s]) ELSE horizon[s][t]]]
                 ni == [kind |-> "record", id |-> Len(points) + 1]
    <1>2. Len(items[s]) \in Nat /\ Len(points) \in Nat /\ np \in Point /\ ni \in Item
        BY LenProperties DEF IndInv, TypeOK, Point, Item, np, ni
    <1>3a. /\ points' \in Seq(Point) /\ Len(points') = Len(points) + 1
           /\ \A q \in PointIds : points'[q] = points[q]
           /\ points'[Len(points) + 1] = np
        <2>1. points' = Append(points, np)
            BY DEF Record, np
        <2> QED
            BY <1>2, <2>1, AppendProps DEF IndInv, TypeOK, PointIds
    <1>3b. /\ items' \in [Streams -> Seq(Item)]
           /\ Len(items'[s]) = Len(items[s]) + 1
           /\ items'[s][Len(items[s]) + 1] = ni
           /\ \A t \in Streams : t # s => items'[t] = items[t]
           /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(items'[t]) \in Nat
                                 /\ Len(items[t]) <= Len(items'[t])
           /\ \A t \in Streams : \A i \in 1..Len(items[t]) : items'[t][i] = items[t][i]
        BY <1>2, StreamAppendProps DEF IndInv, TypeOK, Record, ni
    <1>3. /\ points' \in Seq(Point) /\ Len(points') = Len(points) + 1
          /\ \A q \in PointIds : points'[q] = points[q]
          /\ points'[Len(points) + 1] = np
          /\ items' \in [Streams -> Seq(Item)]
          /\ Len(items'[s]) = Len(items[s]) + 1
          /\ items'[s][Len(items[s]) + 1] = ni
          /\ \A t \in Streams : t # s => items'[t] = items[t]
          /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(items'[t]) \in Nat
                                /\ Len(items[t]) <= Len(items'[t])
          /\ \A t \in Streams : \A i \in 1..Len(items[t]) : items'[t][i] = items[t][i]
        BY <1>3a, <1>3b
    <1>4. TypeOK'
        BY <1>3 DEF IndInv, TypeOK, Record, tables
    <1>5. ItemsNamed'
        BY <1>2, <1>3 DEF IndInv, TypeOK, ItemsNamed, Record, tables, UseIds, PointIds, np, ni
    <1>6. UsesPlaced' /\ UsesValid' /\ RangesValid' /\ CompletionRule' /\ LeaseRule'
          /\ Sourced' /\ StreamOrdered' /\ TblHeld' /\ NoStaleEntry'
        <2>1. UsesPlaced'
            BY <1>2, StreamAppendPreserves DEF UsesPlaced, UseIds, Record, ni
        <2>2. UsesValid' /\ RangesValid' /\ CompletionRule' /\ LeaseRule'
              /\ Sourced' /\ StreamOrdered' /\ TblHeld' /\ NoStaleEntry'
            BY DEF IndInv, UsesValid, RangesValid, CompletionRule, LeaseRule,
                   Sourced, StreamOrdered, TblHeld, NoStaleEntry, Record, tables,
                   UseIds, LeaseIds, Ended
        <2> QED
            BY <2>1, <2>2
    <1>7. PointsPlaced'
        <2> SUFFICES ASSUME NEW p \in PointIds'
                     PROVE  /\ points'[p].pos < Len(items'[points'[p].stream])
                            /\ items'[points'[p].stream][points'[p].pos + 1] = [kind |-> "record", id |-> p]
                            /\ points'[p].cover[points'[p].stream] = points'[p].pos
            BY DEF PointsPlaced
        <2>1. CASE p \in PointIds
            BY <1>2, <1>3, <2>1, StreamAppendPreserves DEF Record, ni
        <2>2. CASE p = Len(points) + 1
            BY <1>2, <1>3, <2>2 DEF np, ni
        <2> QED
            BY <1>2, <1>3, <2>1, <2>2 DEF PointIds
    <1>8. CoversRecorded'
        <2> SUFFICES ASSUME NEW p \in PointIds', NEW t \in Streams, t # points'[p].stream
                     PROVE  IsWaitMax(items', points', points'[p].stream, points'[p].pos, t, points'[p].cover[t])
            BY DEF CoversRecorded
        <2>1. CASE p \in PointIds
            <3>1. points[p].stream \in Streams /\ points[p].pos \in Nat
                  /\ points[p].pos < Len(items[points[p].stream])
                BY <2>1 DEF IndInv, TypeOK, PointsPlaced, Point, PointIds
            <3>2. \A k \in 1..points[p].pos :
                      items'[points[p].stream][k] = items[points[p].stream][k]
                      /\ (items[points[p].stream][k].kind = "wait" =>
                            items[points[p].stream][k].id \in PointIds)
                BY <1>3, <3>1 DEF IndInv, ItemsNamed
            <3> QED
                BY <1>3, <2>1, <3>1, <3>2 DEF IndInv, CoversRecorded, IsWaitMax
        <2>2. CASE p = Len(points) + 1
            <3>1. \A k \in 1..Len(items[s]) :
                      items'[s][k] = items[s][k]
                      /\ (items[s][k].kind = "wait" => items[s][k].id \in PointIds)
                BY <1>3 DEF IndInv, ItemsNamed
            <3> QED
                BY <1>3, <2>2, <3>1 DEF IndInv, Horizons, IsWaitMax, np
        <2> QED
            BY <1>2, <1>3, <2>1, <2>2 DEF PointIds
    <1>9. Horizons'
        <2> SUFFICES ASSUME NEW u \in Streams, NEW t \in Streams
                     PROVE  IsWaitMax(items', points', u, Len(items'[u]), t, horizon[u][t])
            BY DEF Horizons, Record
        <2>1. \A k \in 1..Len(items[u]) :
                  items'[u][k] = items[u][k]
                  /\ (items[u][k].kind = "wait" => items[u][k].id \in PointIds)
            BY <1>3 DEF IndInv, ItemsNamed
        <2>2. CASE u = s
            BY <1>2, <1>3, <2>1, <2>2 DEF IndInv, Horizons, IsWaitMax, ni
        <2>3. CASE u # s
            BY <1>3, <2>1, <2>3 DEF IndInv, Horizons, IsWaitMax
        <2> QED
            BY <2>2, <2>3
    <1>10. WaitsPassed' /\ CoversPassed' /\ Truth' /\ Ordered'
        <2>1. WaitsPassed'
            <3> SUFFICES ASSUME NEW st \in Streams, NEW i \in 1..passed'[st], items'[st][i].kind = "wait"
                         PROVE  points'[items'[st][i].id].pos < passed'[points'[items'[st][i].id].stream]
                BY DEF WaitsPassed, PointPassed
            <3>1. items'[st][i] = items[st][i]
                BY <1>2, StreamAppendPreserves DEF Record, ni
            <3>2. items[st][i].id \in PointIds /\ PointPassed(items[st][i].id)
                BY <3>1 DEF IndInv, TypeOK, ItemsNamed, WaitsPassed, Record
            <3> QED
                BY <1>3, <3>1, <3>2 DEF PointPassed, Record
        <2>2. CoversPassed'
            <3> SUFFICES ASSUME NEW p \in PointIds', NEW t \in Streams, PointPassed(p)'
                         PROVE  points'[p].cover[t] <= passed'[t]
                BY DEF CoversPassed
            <3>1. p \in PointIds
                BY <1>2, <1>3 DEF IndInv, TypeOK, PointPassed, PointIds, Record, np
            <3> QED
                BY <1>3, <3>1 DEF IndInv, CoversPassed, PointPassed, Record
        <2>3. Truth'
            BY DEF IndInv, Truth, Record
        <2>4. Ordered'
            <3> SUFFICES ASSUME NEW a \in UseIds, NEW b \in UseIds, a < b, Conflict(a, b)
                         PROVE  \/ UsePassed(a)
                                \/ \E k \in 1..uses[b].pos :
                                       /\ items'[uses[b].stream][k].kind = "wait"
                                       /\ uses[a].pos < points'[items'[uses[b].stream][k].id].cover[uses[a].stream]
                BY DEF Ordered, Record, UseIds, Conflict, UsePassed
            <3>1. CASE UsePassed(a)
                BY <3>1
            <3>2. CASE ~UsePassed(a)
                <4>1. PICK k \in 1..uses[b].pos :
                          /\ items[uses[b].stream][k].kind = "wait"
                          /\ uses[a].pos < points[items[uses[b].stream][k].id].cover[uses[a].stream]
                    BY <3>2 DEF IndInv, Ordered
                <4>2. uses[b].stream \in Streams /\ uses[b].pos \in Nat
                      /\ uses[b].pos < Len(items[uses[b].stream])
                    BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
                <4>3. items'[uses[b].stream][k] = items[uses[b].stream][k]
                      /\ items[uses[b].stream][k].id \in PointIds
                    BY <1>3, <4>1, <4>2 DEF IndInv, ItemsNamed
                <4> QED
                    BY <1>3, <4>1, <4>3
            <3> QED
                BY <3>1, <3>2
        <2> QED
            BY <2>1, <2>2, <2>3, <2>4
    <1>11. TblCurrent' /\ DtblPassed' /\ EntriesSafe'
        <2>1. TblCurrent'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, Len(items'[EntryStream[e]]), tbl[e])
                BY DEF TblCurrent, Record, tables
            <3>1. EntryStream[e] \in Streams
                BY Assumptions DEF Sizes
            <3>2. CASE EntryStream[e] = s
                BY <1>2, <1>3, <3>1, <3>2 DEF IndInv, TblCurrent, IsTblAt, ni
            <3>3. CASE EntryStream[e] # s
                BY <1>3, <3>1, <3>3 DEF IndInv, TblCurrent, IsTblAt
            <3> QED
                BY <3>2, <3>3
        <2>2. DtblPassed'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, passed[EntryStream[e]], dtbl[e])
                BY DEF DtblPassed, Record, tables
            <3>1. EntryStream[e] \in Streams /\ passed[EntryStream[e]] \in Nat
                  /\ passed[EntryStream[e]] <= Len(items[EntryStream[e]])
                BY Assumptions DEF IndInv, TypeOK, Sizes
            <3>2. \A k \in 1..passed[EntryStream[e]] :
                      items'[EntryStream[e]][k] = items[EntryStream[e]][k]
                BY <1>3, <3>1
            <3> QED
                BY <3>2 DEF IndInv, DtblPassed, IsTblAt
        <2>3. EntriesSafe'
            <3> SUFFICES ASSUME NEW a \in UseIds, NEW e \in uses[a].entries, NEW slot \in Slot,
                                ~Ended(a),
                                IsTblAt(items', twrites, uses[a].stream, e, uses[a].pos, slot),
                                slot.unit # NoUnit
                         PROVE  /\ held[slot.unit]
                                /\ grown[slot.unit] = slot.grown
                                /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
                BY DEF EntriesSafe, Record, tables, UseIds, Ended
            <3>1. uses[a].stream \in Streams /\ uses[a].pos \in Nat
                  /\ uses[a].pos < Len(items[uses[a].stream])
                BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>2. \A k \in 1..uses[a].pos :
                      items'[uses[a].stream][k] = items[uses[a].stream][k]
                BY <1>3, <3>1
            <3>3. IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot)
                BY <3>2 DEF IsTblAt
            <3> QED
                BY <3>3 DEF IndInv, EntriesSafe
        <2> QED
            BY <2>1, <2>2, <2>3
    <1> QED
        BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

LEMMA StepWait ==
    ASSUME IndInv, NEW s \in Streams, NEW p \in PointIds, Wait(s, p)
    PROVE  IndInv'
    <1>1. DEFINE ni == [kind |-> "wait", id |-> p]
    <1>2. ni \in Item
        BY DEF Item, PointIds, ni
    <1>3. /\ items' \in [Streams -> Seq(Item)]
          /\ Len(items[s]) \in Nat
          /\ Len(items'[s]) = Len(items[s]) + 1
          /\ items'[s][Len(items[s]) + 1] = ni
          /\ \A t \in Streams : t # s => items'[t] = items[t]
          /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(items'[t]) \in Nat
                                /\ Len(items[t]) <= Len(items'[t])
          /\ \A t \in Streams : \A i \in 1..Len(items[t]) : items'[t][i] = items[t][i]
        BY <1>2, StreamAppendProps DEF IndInv, TypeOK, Wait, ni
    <1>4. TypeOK'
        <2>1. horizon' \in [Streams -> [Streams -> Nat]]
            <3>1. \A t \in Streams : Max(horizon[s][t], points[p].cover[t]) \in Nat
                BY DEF IndInv, TypeOK, Point, PointIds, Max
            <3> QED
                BY <3>1 DEF IndInv, TypeOK, Wait
        <2> QED
            BY <1>3, <2>1 DEF IndInv, TypeOK, Wait, tables
    <1>5. ItemsNamed'
        <2> SUFFICES ASSUME NEW st \in Streams, NEW i \in 1..Len(items'[st])
                     PROVE  LET item == items'[st][i]
                            IN /\ item.kind = "use" =>
                                   /\ item.id \in UseIds'
                                   /\ uses'[item.id].stream = st
                                   /\ uses'[item.id].pos = i - 1
                               /\ item.kind = "record" =>
                                   /\ item.id \in PointIds'
                                   /\ points'[item.id].stream = st
                                   /\ points'[item.id].pos = i - 1
                               /\ item.kind = "wait" =>
                                   /\ item.id \in PointIds'
                                   /\ points'[item.id].stream # st
                               /\ item.kind = "table" =>
                                   /\ item.id \in 1..Len(twrites')
                                   /\ EntryStream[twrites'[item.id].entry] = st
            BY DEF ItemsNamed
        <2>1. CASE st = s /\ i = Len(items[s]) + 1
            BY <1>3, <2>1 DEF Wait, tables, PointIds, ni
        <2>2. CASE ~(st = s /\ i = Len(items[s]) + 1)
            <3>1. i \in 1..Len(items[st]) /\ items'[st][i] = items[st][i]
                BY <1>3, <2>2
            <3> QED
                BY <3>1 DEF IndInv, ItemsNamed, Wait, tables, UseIds, PointIds
        <2> QED
            BY <2>1, <2>2
    <1>6. UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid' /\ Truth'
          /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
          /\ TblHeld' /\ NoStaleEntry'
        <2>1. UsesPlaced' /\ PointsPlaced'
            BY <1>2, StreamAppendPreserves DEF UsesPlaced, PointsPlaced, UseIds, PointIds, Wait, ni
        <2>2. UsesValid' /\ RangesValid' /\ Truth' /\ CompletionRule' /\ LeaseRule'
              /\ Sourced' /\ StreamOrdered' /\ TblHeld' /\ NoStaleEntry'
            BY DEF IndInv, UsesValid, RangesValid, Truth, CompletionRule, LeaseRule,
                   Sourced, StreamOrdered, TblHeld, NoStaleEntry, Wait, tables,
                   UseIds, LeaseIds, Ended
        <2> QED
            BY <2>1, <2>2
    <1>7. CoversRecorded'
        <2> SUFFICES ASSUME NEW q \in PointIds, NEW t \in Streams, t # points[q].stream
                     PROVE  IsWaitMax(items', points, points[q].stream, points[q].pos, t, points[q].cover[t])
            BY DEF CoversRecorded, Wait, PointIds
        <2>1. points[q].stream \in Streams /\ points[q].pos \in Nat
              /\ points[q].pos < Len(items[points[q].stream])
            BY DEF IndInv, TypeOK, PointsPlaced, Point, PointIds
        <2>2. \A k \in 1..points[q].pos :
                  items'[points[q].stream][k] = items[points[q].stream][k]
            BY <1>3, <2>1
        <2> QED
            BY <2>2 DEF IndInv, CoversRecorded, IsWaitMax
    <1>8. Horizons'
        <2> SUFFICES ASSUME NEW u \in Streams, NEW t \in Streams
                     PROVE  IsWaitMax(items', points, u, Len(items'[u]), t, horizon'[u][t])
            BY DEF Horizons, Wait
        <2>1. CASE u # s
            BY <1>3, <2>1 DEF IndInv, TypeOK, Horizons, Wait, IsWaitMax
        <2>2. CASE u = s
            <3>1. horizon[s][t] \in Nat /\ points[p].cover[t] \in Nat
                BY DEF IndInv, TypeOK, Point, PointIds
            <3>2. horizon'[s][t] = Max(horizon[s][t], points[p].cover[t])
                BY DEF IndInv, TypeOK, Wait
            <3>3. \A k \in 1..Len(items'[s]) :
                      items'[s][k].kind = "wait" => points[items'[s][k].id].cover[t] <= horizon'[s][t]
                <4> SUFFICES ASSUME NEW k \in 1..Len(items'[s]), items'[s][k].kind = "wait"
                             PROVE  points[items'[s][k].id].cover[t] <= horizon'[s][t]
                    OBVIOUS
                <4>1. CASE k \in 1..Len(items[s])
                    <5>1. items[s][k].id \in PointIds
                        BY <1>3, <4>1 DEF IndInv, ItemsNamed
                    <5>2. points[items[s][k].id].cover[t] \in Nat
                          /\ points[items[s][k].id].cover[t] <= horizon[s][t]
                        BY <1>3, <4>1, <5>1 DEF IndInv, TypeOK, Horizons, IsWaitMax, Point, PointIds
                    <5> QED
                        BY <1>3, <3>1, <3>2, <4>1, <5>2 DEF Max
                <4>2. CASE k = Len(items[s]) + 1
                    BY <1>3, <3>1, <3>2, <4>2 DEF Max, ni
                <4> QED
                    BY <1>3, <4>1, <4>2
            <3>4. horizon'[s][t] = 0 \/ \E k \in 1..Len(items'[s]) :
                      items'[s][k].kind = "wait" /\ points[items'[s][k].id].cover[t] = horizon'[s][t]
                <4>1. CASE horizon[s][t] >= points[p].cover[t]
                    <5>1. horizon'[s][t] = horizon[s][t]
                        BY <3>2, <4>1 DEF Max
                    <5>2. horizon[s][t] = 0 \/ \E k \in 1..Len(items[s]) :
                              items[s][k].kind = "wait" /\ points[items[s][k].id].cover[t] = horizon[s][t]
                        BY DEF IndInv, Horizons, IsWaitMax
                    <5> QED
                        BY <1>3, <5>1, <5>2
                <4>2. CASE ~(horizon[s][t] >= points[p].cover[t])
                    <5>1. horizon'[s][t] = points[p].cover[t]
                        BY <3>2, <4>2 DEF Max
                    <5>2. items'[s][Len(items[s]) + 1].kind = "wait"
                          /\ points[items'[s][Len(items[s]) + 1].id].cover[t] = horizon'[s][t]
                        BY <1>3, <5>1 DEF ni
                    <5> QED
                        BY <1>3, <5>2
                <4> QED
                    BY <4>1, <4>2
            <3> QED
                BY <2>2, <3>3, <3>4 DEF IsWaitMax
        <2> QED
            BY <2>1, <2>2
    <1>9. WaitsPassed' /\ CoversPassed' /\ Ordered'
        <2>1. WaitsPassed' /\ CoversPassed'
            BY <1>2, StreamAppendPreserves DEF IndInv, WaitsPassed, CoversPassed, PointPassed, PointIds, Wait, ni
        <2>2. Ordered'
            <3> SUFFICES ASSUME NEW a \in UseIds, NEW b \in UseIds, a < b, Conflict(a, b)
                         PROVE  \/ UsePassed(a)
                                \/ \E k \in 1..uses[b].pos :
                                       /\ items'[uses[b].stream][k].kind = "wait"
                                       /\ uses[a].pos < points[items'[uses[b].stream][k].id].cover[uses[a].stream]
                BY DEF Ordered, Wait, UseIds, Conflict, UsePassed
            <3>1. uses[b].stream \in Streams /\ uses[b].pos \in Nat
                  /\ uses[b].pos < Len(items[uses[b].stream])
                BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>2. \A k \in 1..uses[b].pos :
                      items'[uses[b].stream][k] = items[uses[b].stream][k]
                BY <1>3, <3>1
            <3> QED
                BY <3>2 DEF IndInv, Ordered
        <2> QED
            BY <2>1, <2>2
    <1>10. TblCurrent' /\ DtblPassed' /\ EntriesSafe'
        <2>1. TblCurrent'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, Len(items'[EntryStream[e]]), tbl[e])
                BY DEF TblCurrent, Wait, tables
            <3>1. EntryStream[e] \in Streams
                BY Assumptions DEF Sizes
            <3>2. CASE EntryStream[e] = s
                BY <1>3, <3>1, <3>2 DEF IndInv, TblCurrent, IsTblAt, ni
            <3>3. CASE EntryStream[e] # s
                BY <1>3, <3>1, <3>3 DEF IndInv, TblCurrent, IsTblAt
            <3> QED
                BY <3>2, <3>3
        <2>2. DtblPassed'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, passed[EntryStream[e]], dtbl[e])
                BY DEF DtblPassed, Wait, tables
            <3>1. EntryStream[e] \in Streams /\ passed[EntryStream[e]] \in Nat
                  /\ passed[EntryStream[e]] <= Len(items[EntryStream[e]])
                BY Assumptions DEF IndInv, TypeOK, Sizes
            <3>2. \A k \in 1..passed[EntryStream[e]] :
                      items'[EntryStream[e]][k] = items[EntryStream[e]][k]
                BY <1>3, <3>1
            <3> QED
                BY <3>2 DEF IndInv, DtblPassed, IsTblAt
        <2>3. EntriesSafe'
            <3> SUFFICES ASSUME NEW a \in UseIds, NEW e \in uses[a].entries, NEW slot \in Slot,
                                ~Ended(a),
                                IsTblAt(items', twrites, uses[a].stream, e, uses[a].pos, slot),
                                slot.unit # NoUnit
                         PROVE  /\ held[slot.unit]
                                /\ grown[slot.unit] = slot.grown
                                /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
                BY DEF EntriesSafe, Wait, tables, UseIds, Ended
            <3>1. uses[a].stream \in Streams /\ uses[a].pos \in Nat
                  /\ uses[a].pos < Len(items[uses[a].stream])
                BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>2. \A k \in 1..uses[a].pos :
                      items'[uses[a].stream][k] = items[uses[a].stream][k]
                BY <1>3, <3>1
            <3>3. IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot)
                BY <3>2 DEF IsTblAt
            <3> QED
                BY <3>3 DEF IndInv, EntriesSafe
        <2> QED
            BY <2>1, <2>2, <2>3
    <1> QED
        BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA StepIssue ==
    ASSUME IndInv,
           NEW s \in Streams, NEW r \in Ranks \cup {NoRank}, NEW b \in 0..MaxBatch,
           NEW x \in Ranges, NEW w \in BOOLEAN, NEW f \in BOOLEAN, NEW m \in BOOLEAN,
           NEW l \in 0..MaxLeases, NEW E \in SUBSET Entries,
           Issue(s, r, b, x, w, f, m, l, E)
    PROVE  IndInv'
    <1>1. ~("ReadUnwritten" \in Hazards) /\ ~("UnorderedReuse" \in Hazards)
          /\ ~("PartialFill" \in Hazards)
        BY Assumptions DEF Design
    <1>2. DEFINE nu == [stream |-> s, rank |-> r, batch |-> b, range |-> x, write |-> w,
                        fill |-> f, moved |-> m, lease |-> l, epoch |-> epoch[x],
                        pos |-> Len(items[s]),
                        source |-> IF w THEN 0 ELSE written[x], entries |-> E]
                 ni == [kind |-> "use", id |-> Len(uses) + 1]
    <1>3. Len(items[s]) \in Nat /\ Len(uses) \in Nat /\ nu \in Use /\ ni \in Item
        BY LenProperties, Assumptions DEF IndInv, TypeOK, Use, Item, Issue, Sizes, nu, ni
    <1>4. /\ uses' \in Seq(Use) /\ Len(uses') = Len(uses) + 1
          /\ \A a \in UseIds : uses'[a] = uses[a]
          /\ uses'[Len(uses) + 1] = nu
          /\ items' \in [Streams -> Seq(Item)]
          /\ Len(items'[s]) = Len(items[s]) + 1
          /\ items'[s][Len(items[s]) + 1] = ni
          /\ \A t \in Streams : t # s => items'[t] = items[t]
          /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(items'[t]) \in Nat
                                /\ Len(items[t]) <= Len(items'[t])
          /\ \A t \in Streams : \A i \in 1..Len(items[t]) : items'[t][i] = items[t][i]
        BY <1>3, AppendProps, StreamAppendProps DEF IndInv, TypeOK, Issue, UseIds, nu, ni
    <1>5. TypeOK'
        BY <1>3, <1>4 DEF IndInv, TypeOK, Issue, tables
    <1>6. ItemsNamed'
        BY <1>3, <1>4 DEF IndInv, TypeOK, ItemsNamed, Issue, tables, UseIds, PointIds, nu, ni
    <1>7. UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid' /\ Truth'
          /\ WaitsPassed' /\ CoversPassed' /\ TblHeld' /\ NoStaleEntry'
        <2>1. UsesPlaced'
            <3> SUFFICES ASSUME NEW u \in UseIds'
                         PROVE  /\ uses'[u].pos < Len(items'[uses'[u].stream])
                                /\ items'[uses'[u].stream][uses'[u].pos + 1] = [kind |-> "use", id |-> u]
                                /\ \A e \in uses'[u].entries : EntryStream[e] = uses'[u].stream
                BY DEF UsesPlaced
            <3>1. CASE u \in UseIds
                BY <1>4, <3>1 DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>2. CASE u = Len(uses) + 1
                BY <1>3, <1>4, <3>2 DEF Issue, nu, ni
            <3> QED
                BY <1>3, <1>4, <3>1, <3>2 DEF UseIds
        <2>2. UsesValid'
            <3> SUFFICES ASSUME NEW u \in UseIds'
                         PROVE  /\ IF uses'[u].rank = NoRank THEN uses'[u].batch = 0 ELSE uses'[u].batch \in 1..MaxBatch
                                /\ IF uses'[u].range \in Direct
                                   THEN /\ uses'[u].lease \in LeaseIds
                                        /\ leases[uses'[u].lease].range = uses'[u].range
                                        /\ leases[uses'[u].lease].epoch = uses'[u].epoch
                                   ELSE uses'[u].lease = 0
                BY DEF UsesValid, Issue, LeaseIds
            <3>1. CASE u \in UseIds
                BY <1>4, <3>1 DEF IndInv, UsesValid
            <3>2. CASE u = Len(uses) + 1
                BY <1>4, <3>2, Assumptions DEF IndInv, LeaseRule, Issue, Sizes, nu
            <3> QED
                BY <1>3, <1>4, <3>1, <3>2 DEF UseIds
        <2>3. PointsPlaced' /\ WaitsPassed' /\ CoversPassed'
            BY <1>3, StreamAppendPreserves DEF IndInv, PointsPlaced, WaitsPassed, CoversPassed,
                                               Issue, PointIds, PointPassed, ni
        <2>4. RangesValid' /\ Truth' /\ TblHeld' /\ NoStaleEntry'
            BY DEF IndInv, RangesValid, Truth, TblHeld, NoStaleEntry, Issue, tables
        <2> QED
            BY <2>1, <2>2, <2>3, <2>4
    <1>8. CoversRecorded' /\ Horizons'
        <2>1. CoversRecorded'
            <3> SUFFICES ASSUME NEW p \in PointIds, NEW t \in Streams, t # points[p].stream
                         PROVE  IsWaitMax(items', points, points[p].stream, points[p].pos, t, points[p].cover[t])
                BY DEF CoversRecorded, Issue, PointIds
            <3>1. points[p].stream \in Streams /\ points[p].pos \in Nat
                  /\ points[p].pos < Len(items[points[p].stream])
                BY DEF IndInv, TypeOK, PointsPlaced, Point, PointIds
            <3>2. \A k \in 1..points[p].pos :
                      items'[points[p].stream][k] = items[points[p].stream][k]
                BY <1>4, <3>1
            <3> QED
                BY <3>2 DEF IndInv, CoversRecorded, IsWaitMax
        <2>2. Horizons'
            <3> SUFFICES ASSUME NEW u \in Streams, NEW t \in Streams
                         PROVE  IsWaitMax(items', points, u, Len(items'[u]), t, horizon[u][t])
                BY DEF Horizons, Issue
            <3>1. CASE u = s
                BY <1>3, <1>4, <3>1 DEF IndInv, Horizons, IsWaitMax, ni
            <3>2. CASE u # s
                BY <1>4, <3>2 DEF IndInv, Horizons, IsWaitMax
            <3> QED
                BY <3>1, <3>2
        <2> QED
            BY <2>1, <2>2
    <1>9. CompletionRule' /\ LeaseRule'
        <2>1. CompletionRule'
            <3> SUFFICES ASSUME NEW u \in UseIds', uses'[u].rank # NoRank,
                                uses'[u].batch <= reported[uses'[u].rank]
                         PROVE  Ended(u)'
                BY DEF CompletionRule, Issue
            <3>1. CASE u \in UseIds
                BY <1>4, <3>1 DEF IndInv, CompletionRule, Ended, Issue
            <3>2. CASE u = Len(uses) + 1
                <4>1. r \in Ranks /\ b > reported[r] /\ b \in Nat /\ reported[r] \in Nat
                    BY <1>4, <3>2, Assumptions DEF IndInv, TypeOK, Issue, Sizes, nu
                <4> QED
                    BY <1>4, <3>2, <4>1 DEF nu
            <3> QED
                BY <1>3, <1>4, <3>1, <3>2 DEF UseIds
        <2>2. LeaseRule'
            <3>1. \A u \in UseIds' :
                    uses'[u].range \in Direct =>
                        /\ uses'[u].lease \in LeaseIds
                        /\ leases[uses'[u].lease].range = uses'[u].range
                        /\ leases[uses'[u].lease].epoch = uses'[u].epoch
                        /\ Ended(u)' \/ leases[uses'[u].lease].live
                <4> SUFFICES ASSUME NEW u \in UseIds', uses'[u].range \in Direct
                             PROVE  /\ uses'[u].lease \in LeaseIds
                                    /\ leases[uses'[u].lease].range = uses'[u].range
                                    /\ leases[uses'[u].lease].epoch = uses'[u].epoch
                                    /\ Ended(u)' \/ leases[uses'[u].lease].live
                    OBVIOUS
                <4>1. CASE u \in UseIds
                    BY <1>4, <4>1 DEF IndInv, LeaseRule, Ended, Issue
                <4>2. CASE u = Len(uses) + 1
                    BY <1>4, <4>2 DEF IndInv, LeaseRule, Issue, nu
                <4> QED
                    BY <1>3, <1>4, <4>1, <4>2 DEF UseIds
            <3> QED
                BY <3>1 DEF IndInv, LeaseRule, Issue, LeaseIds
        <2> QED
            BY <2>1, <2>2
    <1>10. Ordered'
        <2> SUFFICES ASSUME NEW a \in UseIds', NEW b_u \in UseIds', a < b_u, Conflict(a, b_u)'
                     PROVE  \/ UsePassed(a)'
                            \/ \E k \in 1..uses'[b_u].pos :
                                   /\ items'[uses'[b_u].stream][k].kind = "wait"
                                   /\ uses'[a].pos < points[items'[uses'[b_u].stream][k].id].cover[uses'[a].stream]
            BY DEF Ordered, Issue
        <2>1. CASE b_u \in UseIds
            <3>1. a \in UseIds /\ Conflict(a, b_u)
                BY <1>3, <1>4, <2>1 DEF UseIds, Conflict
            <3>2. uses[b_u].stream \in Streams /\ uses[b_u].pos \in Nat
                  /\ uses[b_u].pos < Len(items[uses[b_u].stream])
                BY <2>1 DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>3. \A k \in 1..uses[b_u].pos :
                      items'[uses[b_u].stream][k] = items[uses[b_u].stream][k]
                BY <1>4, <3>2
            <3> QED
                BY <1>4, <2>1, <3>1, <3>3 DEF IndInv, Ordered, UsePassed, Issue
        <2>2. CASE b_u = Len(uses) + 1
            <3>1. a \in UseIds /\ uses[a].stream # s /\ uses[a].range = x /\ (uses[a].write \/ w)
                BY <1>3, <1>4, <2>2 DEF UseIds, Conflict, nu
            <3>2. Known(s, a)
                BY <1>1, <3>1 DEF Issue
            <3>3. CASE uses[a].pos < horizon[s][uses[a].stream]
                <4>1. uses[a].stream \in Streams /\ uses[a].pos \in Nat
                      /\ horizon[s][uses[a].stream] \in Nat
                    BY <3>1 DEF IndInv, TypeOK, Use, UseIds
                <4>2. horizon[s][uses[a].stream] # 0
                    BY <3>3, <4>1
                <4>3. PICK k \in 1..Len(items[s]) :
                          /\ items[s][k].kind = "wait"
                          /\ points[items[s][k].id].cover[uses[a].stream] = horizon[s][uses[a].stream]
                    BY <4>1, <4>2 DEF IndInv, Horizons, IsWaitMax
                <4>4. items'[s][k] = items[s][k] /\ uses'[b_u].stream = s /\ uses'[b_u].pos = Len(items[s])
                    BY <1>4, <2>2, <4>3 DEF nu
                <4> QED
                    BY <1>4, <3>1, <3>3, <4>3, <4>4
            <3>4. CASE Ended(a)
                BY <1>4, <3>1, <3>4 DEF IndInv, TypeOK, Truth, Ended, UsePassed, Use, UseIds, Issue
            <3>5. CASE uses[a].rank # NoRank /\ uses[a].batch <= reported[uses[a].rank]
                <4>1. Ended(a)
                    BY <3>1, <3>5 DEF IndInv, CompletionRule
                <4> QED
                    BY <1>4, <3>1, <4>1 DEF IndInv, TypeOK, Truth, Ended, UsePassed, Use, UseIds, Issue
            <3> QED
                BY <3>2, <3>3, <3>4, <3>5 DEF Known
        <2> QED
            BY <1>3, <1>4, <2>1, <2>2 DEF UseIds
    <1>11. Sourced' /\ StreamOrdered'
        <2>1. Sourced'
            <3>1. \A u \in UseIds' :
                    IF uses'[u].write
                    THEN uses'[u].source = 0
                    ELSE LET sw == uses'[u].source
                         IN /\ sw \in UseIds' /\ sw < u
                            /\ uses'[sw].write /\ uses'[sw].fill
                            /\ uses'[sw].range = uses'[u].range
                            /\ uses'[sw].epoch = uses'[u].epoch
                <4> SUFFICES ASSUME NEW u \in UseIds'
                             PROVE  IF uses'[u].write THEN uses'[u].source = 0
                                    ELSE LET sw == uses'[u].source
                                         IN /\ sw \in UseIds' /\ sw < u
                                            /\ uses'[sw].write /\ uses'[sw].fill
                                            /\ uses'[sw].range = uses'[u].range
                                            /\ uses'[sw].epoch = uses'[u].epoch
                    OBVIOUS
                <4>1. CASE u \in UseIds
                    BY <1>3, <1>4, <4>1 DEF IndInv, Sourced, UseIds
                <4>2. CASE u = Len(uses) + 1
                    <5>1. CASE w
                        BY <1>4, <4>2, <5>1 DEF nu
                    <5>2. CASE ~w
                        <6>1. written[x] # 0
                            BY <1>1, <5>2 DEF Issue
                        <6>2. LET sw == written[x]
                              IN /\ sw \in UseIds /\ sw < Len(uses) + 1
                                 /\ uses[sw].write /\ uses[sw].fill
                                 /\ uses[sw].range = x /\ uses[sw].epoch = epoch[x]
                            BY <1>3, <6>1 DEF IndInv, Sourced, UseIds
                        <6> QED
                            BY <1>3, <1>4, <4>2, <5>2, <6>2 DEF UseIds, nu
                    <5> QED
                        BY <5>1, <5>2
                <4> QED
                    BY <1>3, <1>4, <4>1, <4>2 DEF UseIds
            <3>2. \A y \in Ranges :
                    written'[y] # 0 =>
                        LET sw == written'[y]
                        IN /\ sw \in UseIds'
                           /\ uses'[sw].write /\ uses'[sw].fill
                           /\ uses'[sw].range = y
                           /\ uses'[sw].epoch = epoch'[y]
                BY <1>1, <1>3, <1>4 DEF IndInv, TypeOK, Sourced, Issue, UseIds, nu
            <3> QED
                BY <3>1, <3>2 DEF Sourced
        <2>2. StreamOrdered'
            <3> SUFFICES ASSUME NEW a \in UseIds', NEW b_u \in UseIds',
                                a < b_u, uses'[a].stream = uses'[b_u].stream
                         PROVE  uses'[a].pos < uses'[b_u].pos
                BY DEF StreamOrdered
            <3>1. CASE b_u \in UseIds
                BY <1>3, <1>4, <3>1 DEF IndInv, StreamOrdered, UseIds
            <3>2. CASE b_u = Len(uses) + 1
                <4>1. a \in UseIds /\ uses[a].stream = s
                    BY <1>3, <1>4, <3>2 DEF UseIds, nu
                <4>2. uses[a].pos < Len(items[s])
                    BY <4>1 DEF IndInv, UsesPlaced
                <4> QED
                    BY <1>4, <3>2, <4>1, <4>2 DEF nu
            <3> QED
                BY <1>3, <1>4, <3>1, <3>2 DEF UseIds
        <2> QED
            BY <2>1, <2>2
    <1>12. TblCurrent' /\ DtblPassed' /\ EntriesSafe'
        <2>1. TblCurrent'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, Len(items'[EntryStream[e]]), tbl[e])
                BY DEF TblCurrent, Issue, tables
            <3>1. EntryStream[e] \in Streams
                BY Assumptions DEF Sizes
            <3>2. CASE EntryStream[e] = s
                BY <1>3, <1>4, <3>1, <3>2 DEF IndInv, TblCurrent, IsTblAt, ni
            <3>3. CASE EntryStream[e] # s
                BY <1>4, <3>1, <3>3 DEF IndInv, TblCurrent, IsTblAt
            <3> QED
                BY <3>2, <3>3
        <2>2. DtblPassed'
            <3> SUFFICES ASSUME NEW e \in Entries
                         PROVE  IsTblAt(items', twrites, EntryStream[e], e, passed[EntryStream[e]], dtbl[e])
                BY DEF DtblPassed, Issue, tables
            <3>1. EntryStream[e] \in Streams /\ passed[EntryStream[e]] \in Nat
                  /\ passed[EntryStream[e]] <= Len(items[EntryStream[e]])
                BY Assumptions DEF IndInv, TypeOK, Sizes
            <3>2. \A k \in 1..passed[EntryStream[e]] :
                      items'[EntryStream[e]][k] = items[EntryStream[e]][k]
                BY <1>4, <3>1
            <3> QED
                BY <3>2 DEF IndInv, DtblPassed, IsTblAt
        <2>3. EntriesSafe'
            <3> SUFFICES ASSUME NEW a \in UseIds', NEW e \in uses'[a].entries, NEW slot \in Slot,
                                ~Ended(a)',
                                IsTblAt(items', twrites, uses'[a].stream, e, uses'[a].pos, slot),
                                slot.unit # NoUnit
                         PROVE  /\ held[slot.unit]
                                /\ grown[slot.unit] = slot.grown
                                /\ (tbl[e] = slot \/ a <= stamp[slot.unit])
                BY DEF EntriesSafe, Issue, tables
            <3>1. CASE a \in UseIds
                <4>1. uses[a].stream \in Streams /\ uses[a].pos \in Nat
                      /\ uses[a].pos < Len(items[uses[a].stream])
                    BY <3>1 DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
                <4>2. \A k \in 1..uses[a].pos :
                          items'[uses[a].stream][k] = items[uses[a].stream][k]
                    BY <1>4, <4>1
                <4>3. IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot)
                    BY <1>4, <3>1, <4>2 DEF IsTblAt
                <4> QED
                    BY <1>4, <3>1, <4>3 DEF IndInv, EntriesSafe, Ended, Issue
            <3>2. CASE a = Len(uses) + 1
                <4>1. e \in Entries /\ EntryStream[e] = s
                    BY <1>4, <3>2 DEF Issue, nu
                <4>2. \A k \in 1..Len(items[s]) : items'[s][k] = items[s][k]
                    BY <1>4
                <4>3. IsTblAt(items, twrites, s, e, Len(items[s]), slot)
                    BY <1>4, <3>2, <4>2 DEF IsTblAt, nu
                <4>4. IsTblAt(items, twrites, s, e, Len(items[s]), tbl[e])
                    BY <4>1 DEF IndInv, TblCurrent
                <4>5. slot = tbl[e]
                    BY <4>3, <4>4, IsTblAtUnique DEF IndInv, TypeOK
                <4> QED
                    BY <4>1, <4>5 DEF IndInv, TblHeld
            <3> QED
                BY <1>3, <1>4, <3>1, <3>2 DEF UseIds
        <2> QED
            BY <2>1, <2>2, <2>3
    <1> QED
        BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF IndInv

LEMMA StepSetEntry ==
    ASSUME IndInv, NEW e \in Entries, NEW u \in Units \cup {NoUnit}, SetEntry(e, u)
    PROVE  IndInv'
    <1>1. DEFINE s == EntryStream[e]
                 g == IF u = NoUnit THEN 0 ELSE grown[u]
                 ntw == [entry |-> e, unit |-> u, grown |-> g]
                 ni == [kind |-> "table", id |-> Len(twrites) + 1]
    <1>2. s \in Streams /\ Len(twrites) \in Nat /\ Len(items[s]) \in Nat
          /\ ntw \in TableWrite /\ ni \in Item /\ [unit |-> u, grown |-> g] \in Slot
        BY LenProperties, Assumptions DEF IndInv, TypeOK, Sizes, TableWrite, Item, Slot, s, g, ntw, ni
    <1>3. /\ twrites' \in Seq(TableWrite) /\ Len(twrites') = Len(twrites) + 1
          /\ \A i \in 1..Len(twrites) : twrites'[i] = twrites[i]
          /\ twrites'[Len(twrites) + 1] = ntw
          /\ items' \in [Streams -> Seq(Item)]
          /\ Len(items'[s]) = Len(items[s]) + 1
          /\ items'[s][Len(items[s]) + 1] = ni
          /\ \A t \in Streams : t # s => items'[t] = items[t]
          /\ \A t \in Streams : Len(items[t]) \in Nat /\ Len(items'[t]) \in Nat
                                /\ Len(items[t]) <= Len(items'[t])
          /\ \A t \in Streams : \A i \in 1..Len(items[t]) : items'[t][i] = items[t][i]
        BY <1>2, AppendProps, StreamAppendProps DEF IndInv, TypeOK, SetEntry, s, g, ntw, ni
    <1>4. TypeOK'
        BY <1>2, <1>3, LenProperties DEF IndInv, TypeOK, SetEntry, Slot, g
    <1>5. ItemsNamed'
        BY <1>2, <1>3 DEF IndInv, TypeOK, ItemsNamed, SetEntry, UseIds, PointIds, s, ntw, ni
    <1>6. UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid' /\ Truth'
          /\ WaitsPassed' /\ CoversPassed' /\ CompletionRule' /\ LeaseRule'
          /\ Sourced' /\ StreamOrdered' /\ NoStaleEntry'
        <2>1. UsesPlaced' /\ PointsPlaced' /\ WaitsPassed' /\ CoversPassed'
            BY <1>2, StreamAppendPreserves DEF IndInv, UsesPlaced, PointsPlaced, WaitsPassed, CoversPassed,
                                               SetEntry, UseIds, PointIds, PointPassed, s, ni
        <2>2. UsesValid' /\ RangesValid' /\ Truth' /\ CompletionRule' /\ LeaseRule'
              /\ Sourced' /\ StreamOrdered' /\ NoStaleEntry'
            BY DEF IndInv, UsesValid, RangesValid, Truth, CompletionRule, LeaseRule,
                   Sourced, StreamOrdered, NoStaleEntry, SetEntry, UseIds, LeaseIds, Ended
        <2> QED
            BY <2>1, <2>2
    <1>7. CoversRecorded' /\ Horizons' /\ Ordered'
        <2>1. CoversRecorded'
            <3> SUFFICES ASSUME NEW p \in PointIds, NEW t \in Streams, t # points[p].stream
                         PROVE  IsWaitMax(items', points, points[p].stream, points[p].pos, t, points[p].cover[t])
                BY DEF CoversRecorded, SetEntry, PointIds
            <3>1. points[p].stream \in Streams /\ points[p].pos \in Nat
                  /\ points[p].pos < Len(items[points[p].stream])
                BY DEF IndInv, TypeOK, PointsPlaced, Point, PointIds
            <3>2. \A k \in 1..points[p].pos :
                      items'[points[p].stream][k] = items[points[p].stream][k]
                BY <1>3, <3>1
            <3> QED
                BY <3>2 DEF IndInv, CoversRecorded, IsWaitMax
        <2>2. Horizons'
            <3> SUFFICES ASSUME NEW st \in Streams, NEW t \in Streams
                         PROVE  IsWaitMax(items', points, st, Len(items'[st]), t, horizon[st][t])
                BY DEF Horizons, SetEntry
            <3>1. CASE st = s
                BY <1>2, <1>3, <3>1 DEF IndInv, Horizons, IsWaitMax, ni
            <3>2. CASE st # s
                BY <1>3, <3>2 DEF IndInv, Horizons, IsWaitMax
            <3> QED
                BY <3>1, <3>2
        <2>3. Ordered'
            <3> SUFFICES ASSUME NEW a \in UseIds, NEW b \in UseIds, a < b, Conflict(a, b)
                         PROVE  \/ UsePassed(a)
                                \/ \E k \in 1..uses[b].pos :
                                       /\ items'[uses[b].stream][k].kind = "wait"
                                       /\ uses[a].pos < points[items'[uses[b].stream][k].id].cover[uses[a].stream]
                BY DEF Ordered, SetEntry, UseIds, Conflict, UsePassed
            <3>1. uses[b].stream \in Streams /\ uses[b].pos \in Nat
                  /\ uses[b].pos < Len(items[uses[b].stream])
                BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
            <3>2. \A k \in 1..uses[b].pos :
                      items'[uses[b].stream][k] = items[uses[b].stream][k]
                BY <1>3, <3>1
            <3> QED
                BY <3>2 DEF IndInv, Ordered
        <2> QED
            BY <2>1, <2>2, <2>3
    <1>8. TblCurrent'
        <2> SUFFICES ASSUME NEW e2 \in Entries
                     PROVE  IsTblAt(items', twrites', EntryStream[e2], e2, Len(items'[EntryStream[e2]]), tbl'[e2])
            BY DEF TblCurrent
        <2>1. EntryStream[e2] \in Streams
            BY Assumptions DEF Sizes
        <2>2. CASE e2 = e
            <3>1. items'[s][Len(items[s]) + 1].kind = "table"
                  /\ twrites'[items'[s][Len(items[s]) + 1].id].entry = e
                  /\ tbl'[e] = [unit |-> twrites'[items'[s][Len(items[s]) + 1].id].unit,
                                grown |-> twrites'[items'[s][Len(items[s]) + 1].id].grown]
                BY <1>2, <1>3 DEF IndInv, TypeOK, SetEntry, s, g, ntw, ni
            <3> QED
                BY <1>2, <1>3, <2>2, <3>1 DEF IsTblAt, s
        <2>3. CASE e2 # e
            <3>1. tbl'[e2] = tbl[e2]
                BY <2>3 DEF IndInv, TypeOK, SetEntry
            <3>2. \A k \in 1..Len(items[EntryStream[e2]]) :
                      /\ items'[EntryStream[e2]][k] = items[EntryStream[e2]][k]
                      /\ (items[EntryStream[e2]][k].kind = "table" =>
                            twrites'[items[EntryStream[e2]][k].id] = twrites[items[EntryStream[e2]][k].id])
                BY <1>3, <2>1 DEF IndInv, ItemsNamed
            <3>3. CASE EntryStream[e2] = s
                BY <1>2, <1>3, <2>3, <3>1, <3>2, <3>3 DEF IndInv, TblCurrent, IsTblAt, ntw, ni
            <3>4. CASE EntryStream[e2] # s
                BY <1>3, <2>1, <3>1, <3>2, <3>4 DEF IndInv, TblCurrent, IsTblAt
            <3> QED
                BY <3>3, <3>4
        <2> QED
            BY <2>2, <2>3
    <1>9. DtblPassed'
        <2> SUFFICES ASSUME NEW e2 \in Entries
                     PROVE  IsTblAt(items', twrites', EntryStream[e2], e2, passed[EntryStream[e2]], dtbl[e2])
            BY DEF DtblPassed, SetEntry
        <2>1. EntryStream[e2] \in Streams /\ passed[EntryStream[e2]] \in Nat
              /\ passed[EntryStream[e2]] <= Len(items[EntryStream[e2]])
            BY Assumptions DEF IndInv, TypeOK, Sizes
        <2>2. \A k \in 1..passed[EntryStream[e2]] :
                  /\ items'[EntryStream[e2]][k] = items[EntryStream[e2]][k]
                  /\ (items[EntryStream[e2]][k].kind = "table" =>
                        twrites'[items[EntryStream[e2]][k].id] = twrites[items[EntryStream[e2]][k].id])
            BY <1>3, <2>1 DEF IndInv, ItemsNamed
        <2> QED
            BY <2>2 DEF IndInv, DtblPassed, IsTblAt
    <1>10. TblHeld'
        BY DEF IndInv, TypeOK, TblHeld, SetEntry
    <1>11. EntriesSafe'
        <2> SUFFICES ASSUME NEW a \in UseIds, NEW e2 \in uses[a].entries, NEW slot \in Slot,
                            ~Ended(a),
                            IsTblAt(items', twrites', uses[a].stream, e2, uses[a].pos, slot),
                            slot.unit # NoUnit
                     PROVE  /\ held[slot.unit]
                            /\ grown[slot.unit] = slot.grown
                            /\ (tbl'[e2] = slot \/ a <= stamp'[slot.unit])
            BY DEF EntriesSafe, SetEntry, UseIds, Ended
        <2>1. uses[a].stream \in Streams /\ uses[a].pos \in Nat
              /\ uses[a].pos < Len(items[uses[a].stream])
              /\ e2 \in Entries
            BY DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
        <2>2. \A k \in 1..uses[a].pos :
                  /\ items'[uses[a].stream][k] = items[uses[a].stream][k]
                  /\ (items[uses[a].stream][k].kind = "table" =>
                        twrites'[items[uses[a].stream][k].id] = twrites[items[uses[a].stream][k].id])
            BY <1>3, <2>1 DEF IndInv, ItemsNamed
        <2>3. IsTblAt(items, twrites, uses[a].stream, e2, uses[a].pos, slot)
            BY <2>2 DEF IsTblAt
        <2>4. /\ held[slot.unit]
              /\ grown[slot.unit] = slot.grown
              /\ (tbl[e2] = slot \/ a <= stamp[slot.unit])
            BY <2>3 DEF IndInv, EntriesSafe
        <2>5. tbl'[e2] = slot \/ a <= stamp'[slot.unit]
            <3>1. CASE tbl[e2] = slot
                <4>1. CASE e2 = e
                    <5>1. CASE tbl[e].unit = u
                        <6>1. tbl'[e] = [unit |-> u, grown |-> grown[u]]
                            BY <3>1, <4>1, <5>1 DEF IndInv, TypeOK, SetEntry
                        <6>2. tbl'[e] = slot
                            BY <2>4, <3>1, <4>1, <5>1, <6>1 DEF Slot
                        <6> QED
                            BY <4>1, <6>2
                    <5>2. CASE tbl[e].unit # u
                        <6>1. stamp'[slot.unit] = Len(uses)
                            BY <3>1, <4>1, <5>2 DEF IndInv, TypeOK, SetEntry, Slot
                        <6>2. a <= Len(uses)
                            BY DEF UseIds
                        <6> QED
                            BY <6>1, <6>2
                    <5> QED
                        BY <5>1, <5>2
                <4>2. CASE e2 # e
                    BY <2>1, <3>1, <4>2 DEF IndInv, TypeOK, SetEntry
                <4> QED
                    BY <4>1, <4>2
            <3>2. CASE a <= stamp[slot.unit]
                <4>1. CASE tbl[e].unit # NoUnit /\ tbl[e].unit # u /\ slot.unit = tbl[e].unit
                    <5>1. stamp'[slot.unit] = Len(uses) /\ a <= Len(uses)
                        BY <4>1 DEF IndInv, TypeOK, SetEntry, Slot, UseIds
                    <5> QED
                        BY <5>1
                <4>2. CASE ~(tbl[e].unit # NoUnit /\ tbl[e].unit # u /\ slot.unit = tbl[e].unit)
                    BY <3>2, <4>2 DEF IndInv, TypeOK, SetEntry, Slot
                <4> QED
                    BY <4>1, <4>2
            <3> QED
                BY <2>4, <3>1, <3>2
        <2> QED
            BY <2>4, <2>5
    <1> QED
        BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

LEMMA StepPass ==
    ASSUME IndInv, NEW s \in Streams, Pass(s)
    PROVE  IndInv'
    <1>1. DEFINE item == items[s][passed[s] + 1]
    <1>2. passed[s] \in Nat /\ Len(items[s]) \in Nat /\ passed[s] < Len(items[s])
          /\ passed[s] + 1 \in 1..Len(items[s])
          /\ passed'[s] = passed[s] + 1
          /\ \A t \in Streams : t # s => passed'[t] = passed[t]
        BY LenProperties DEF IndInv, TypeOK, Pass
    <1>3. TypeOK'
        <2>1. dtbl' \in [Entries -> Slot]
            <3>1. CASE item.kind = "table"
                <4>1. item.id \in 1..Len(twrites)
                    BY <1>2, <3>1 DEF IndInv, ItemsNamed, item
                <4>2. twrites[item.id] \in TableWrite
                    BY <4>1 DEF IndInv, TypeOK
                <4> QED
                    BY <3>1, <4>2 DEF IndInv, TypeOK, Pass, TableWrite, Slot, item
            <3>2. CASE item.kind # "table"
                BY <3>2 DEF IndInv, TypeOK, Pass, item
            <3> QED
                BY <3>1, <3>2
        <2> QED
            BY <1>2, <2>1 DEF IndInv, TypeOK, Pass
    <1>4. ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced' /\ RangesValid'
        BY DEF IndInv, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
               UseIds, PointIds, LeaseIds, Pass
    <1>5. CoversRecorded' /\ Horizons' /\ CompletionRule' /\ LeaseRule'
          /\ Sourced' /\ StreamOrdered' /\ TblCurrent' /\ TblHeld' /\ EntriesSafe'
        <2>1. CoversRecorded' /\ Horizons' /\ CompletionRule' /\ LeaseRule'
            BY DEF IndInv, CoversRecorded, Horizons, CompletionRule, LeaseRule,
                   UseIds, PointIds, LeaseIds, Ended, IsWaitMax, Pass
        <2>2. Sourced' /\ StreamOrdered' /\ TblCurrent' /\ TblHeld' /\ EntriesSafe'
            BY DEF IndInv, Sourced, StreamOrdered, TblCurrent, TblHeld, EntriesSafe,
                   UseIds, Ended, IsTblAt, Pass
        <2> QED
            BY <2>1, <2>2
    <1>6. Truth'
        BY <1>2 DEF IndInv, TypeOK, Truth, Pass
    <1>7. \A u \in UseIds : UsePassed(u) => UsePassed(u)'
        BY <1>2 DEF IndInv, TypeOK, UsePassed, Use, UseIds, Pass
    <1>8. \A p \in PointIds : PointPassed(p) => PointPassed(p)'
        BY <1>2 DEF IndInv, TypeOK, PointPassed, Point, PointIds, Pass
    <1>9. Ordered'
        BY <1>7 DEF IndInv, Ordered, Pass, UseIds, Conflict
    <1>10. WaitsPassed'
        <2> SUFFICES ASSUME NEW st \in Streams, NEW i \in 1..passed'[st], items[st][i].kind = "wait"
                     PROVE  PointPassed(items[st][i].id)'
            BY DEF WaitsPassed, Pass
        <2>1. CASE st = s /\ i = passed[s] + 1
            <3>1. item.id \in PointIds
                BY <1>2, <2>1 DEF IndInv, ItemsNamed, item
            <3>2. PointPassed(item.id)
                BY <2>1 DEF Pass, item
            <3> QED
                BY <1>8, <2>1, <3>1, <3>2 DEF Pass, item
        <2>2. CASE ~(st = s /\ i = passed[s] + 1)
            <3>1. i \in 1..passed[st]
                BY <1>2, <2>2
            <3>2. items[st][i].id \in PointIds
                BY <3>1 DEF IndInv, TypeOK, ItemsNamed
            <3>3. PointPassed(items[st][i].id)
                BY <3>1 DEF IndInv, WaitsPassed
            <3> QED
                BY <1>8, <3>2, <3>3 DEF Pass
        <2> QED
            BY <2>1, <2>2
    <1>11. CoversPassed'
        <2> SUFFICES ASSUME NEW p \in PointIds, NEW t \in Streams, PointPassed(p)'
                     PROVE  points[p].cover[t] <= passed'[t]
            BY DEF CoversPassed, Pass, PointIds
        <2>1. CASE PointPassed(p)
            <3>1. points[p].cover[t] <= passed[t]
                BY <2>1 DEF IndInv, CoversPassed
            <3>2. points[p].cover[t] \in Nat /\ passed[t] \in Nat
                BY DEF IndInv, TypeOK, Point, PointIds
            <3> QED
                BY <1>2, <3>1, <3>2
        <2>2. CASE ~PointPassed(p)
            <3>1. points[p].stream = s /\ points[p].pos = passed[s]
                <4>1. points[p].stream \in Streams /\ points[p].pos \in Nat
                      /\ passed[points[p].stream] \in Nat
                    BY DEF IndInv, TypeOK, Point, PointIds
                <4>2. points[p].pos < passed'[points[p].stream]
                      /\ ~(points[p].pos < passed[points[p].stream])
                    BY <2>2 DEF PointPassed, Pass
                <4>3. points[p].stream = s
                    BY <1>2, <4>1, <4>2
                <4> QED
                    BY <1>2, <4>1, <4>2, <4>3
            <3>2. CASE t = s
                <4>1. points[p].cover[s] = points[p].pos
                    BY <3>1 DEF IndInv, PointsPlaced
                <4> QED
                    BY <1>2, <3>1, <3>2, <4>1
            <3>3. CASE t # s
                <4>1. IsWaitMax(items, points, s, passed[s], t, points[p].cover[t])
                    BY <3>1, <3>3 DEF IndInv, CoversRecorded
                <4>2. CASE points[p].cover[t] = 0
                    BY <1>2, <4>2 DEF IndInv, TypeOK
                <4>3. CASE \E k \in 1..passed[s] :
                               items[s][k].kind = "wait" /\ points[items[s][k].id].cover[t] = points[p].cover[t]
                    <5>1. PICK k \in 1..passed[s] :
                              items[s][k].kind = "wait" /\ points[items[s][k].id].cover[t] = points[p].cover[t]
                        BY <4>3
                    <5>2. LET q == items[s][k].id
                          IN /\ q \in PointIds /\ PointPassed(q) /\ points[q].cover[t] <= passed[t]
                        BY <1>2, <5>1 DEF IndInv, TypeOK, ItemsNamed, WaitsPassed, CoversPassed
                    <5>3. points[p].cover[t] \in Nat /\ passed[t] \in Nat
                        BY DEF IndInv, TypeOK, Point, PointIds
                    <5> QED
                        BY <1>2, <5>1, <5>2, <5>3
                <4> QED
                    BY <4>1, <4>2, <4>3 DEF IsWaitMax
            <3> QED
                BY <3>2, <3>3
        <2> QED
            BY <2>1, <2>2
    <1>12. DtblPassed'
        <2> SUFFICES ASSUME NEW e \in Entries
                     PROVE  IsTblAt(items, twrites, EntryStream[e], e, passed'[EntryStream[e]], dtbl'[e])
            BY DEF DtblPassed, Pass
        <2>1. EntryStream[e] \in Streams
            BY Assumptions DEF Sizes
        <2>2. CASE EntryStream[e] # s
            <3>1. passed'[EntryStream[e]] = passed[EntryStream[e]]
                BY <1>2, <2>1, <2>2
            <3>2. item.kind = "table" => twrites[item.id].entry # e
                <4> SUFFICES ASSUME item.kind = "table" PROVE twrites[item.id].entry # e
                    OBVIOUS
                <4>1. EntryStream[twrites[item.id].entry] = s
                    BY <1>2 DEF IndInv, ItemsNamed, item
                <4> QED
                    BY <2>2, <4>1
            <3>3. dtbl'[e] = dtbl[e]
                BY <3>2 DEF IndInv, TypeOK, Pass, item
            <3> QED
                BY <3>1, <3>3 DEF IndInv, DtblPassed
        <2>3. CASE EntryStream[e] = s
            <3>1. CASE item.kind = "table" /\ twrites[item.id].entry = e
                <4>1. dtbl'[e] = [unit |-> twrites[item.id].unit, grown |-> twrites[item.id].grown]
                    BY <3>1 DEF IndInv, TypeOK, Pass, item
                <4> QED
                    BY <1>2, <2>3, <3>1, <4>1 DEF IsTblAt, item
            <3>2. CASE ~(item.kind = "table" /\ twrites[item.id].entry = e)
                <4>1. dtbl'[e] = dtbl[e]
                    BY <3>2 DEF IndInv, TypeOK, Pass, item
                <4> QED
                    BY <1>2, <2>3, <3>2, <4>1 DEF IndInv, DtblPassed, IsTblAt, item
            <3> QED
                BY <3>1, <3>2
        <2> QED
            BY <2>2, <2>3
    <1>13. NoStaleEntry'
        <2> SUFFICES ASSUME item.kind = "use", NEW e \in uses[item.id].entries, dtbl[e].unit # NoUnit
                     PROVE  held[dtbl[e].unit] /\ grown[dtbl[e].unit] = dtbl[e].grown
            BY DEF IndInv, NoStaleEntry, Pass, item
        <2>1. DEFINE a == item.id
        <2>2. a \in UseIds /\ uses[a].stream = s /\ uses[a].pos = passed[s]
            BY <1>2 DEF IndInv, ItemsNamed, item, a
        <2>3. e \in Entries /\ EntryStream[e] = s
            BY <2>2 DEF IndInv, TypeOK, UsesPlaced, Use, UseIds
        <2>4. ~Ended(a)
            BY <1>2, <2>2 DEF IndInv, TypeOK, Truth, Ended
        <2>5. dtbl[e] \in Slot /\ IsTblAt(items, twrites, s, e, uses[a].pos, dtbl[e])
            BY <2>2, <2>3 DEF IndInv, TypeOK, DtblPassed
        <2> QED
            BY <2>2, <2>4, <2>5 DEF IndInv, EntriesSafe
    <1> QED
        BY <1>3, <1>4, <1>5, <1>6, <1>9, <1>10, <1>11, <1>12, <1>13 DEF IndInv

(***************************************************************************)
(* Inductive Step Assembly and Main Unbounded Safety Theorem.              *)
(***************************************************************************)

LEMMA NextPreservesInd == IndInv /\ [Next]_vars => IndInv'
    <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
        OBVIOUS
    <1>1. CASE Next
        <2>1. CASE \E s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
                      w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases,
                      E \in SUBSET Entries :
                      Issue(s, r, b, x, w, f, m, l, E)
            BY <2>1, StepIssue
        <2>2. CASE \E s \in Streams : Record(s) \/ Pass(s) \/ Lose(s)
            BY <2>2, StepRecord, StepPass, StepLose
        <2>3. CASE \E s \in Streams, p \in PointIds : Wait(s, p)
            BY <2>3, StepWait
        <2>4. CASE \E p \in PointIds : Observe(p)
            BY <2>4, StepObserve
        <2>5. CASE \E r \in Ranks, n \in 1..MaxBatch : Report(r, n)
            BY <2>5, StepReport
        <2>6. CASE \E x \in Ranges : Grant(x) \/ Map(x) \/ Release(x) \/ Unmap(x) \/ Place(x) \/ Remap(x)
            BY <2>6, StepGrant, StepMap, StepRelease, StepUnmap, StepPlace, StepRemap
        <2>7. CASE \E l \in LeaseIds : Return(l)
            BY <2>7, StepReturn
        <2>8. CASE \E e \in Entries, u \in Units \cup {NoUnit} : SetEntry(e, u)
            BY <2>8, StepSetEntry
        <2>9. CASE \E u \in Units : GiveBack(u) \/ Grow(u)
            BY <2>9, StepGiveBack, StepGrow
        <2> QED
            BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9 DEF Next
    <1>2. CASE UNCHANGED vars
        <2>1. TypeOK' /\ ItemsNamed' /\ UsesPlaced' /\ UsesValid' /\ PointsPlaced'
            BY <1>2 DEF IndInv, TypeOK, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced,
                        UseIds, PointIds, LeaseIds, vars
        <2>2. RangesValid' /\ CoversRecorded' /\ Horizons' /\ WaitsPassed' /\ CoversPassed'
            BY <1>2 DEF IndInv, RangesValid, CoversRecorded, Horizons, WaitsPassed, CoversPassed,
                        PointIds, PointPassed, IsWaitMax, vars
        <2>3. Truth' /\ Ordered' /\ CompletionRule' /\ LeaseRule' /\ Sourced' /\ StreamOrdered'
            BY <1>2 DEF IndInv, Truth, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
                        UseIds, LeaseIds, UsePassed, Ended, Conflict, vars
        <2>4. TblCurrent' /\ DtblPassed' /\ TblHeld' /\ EntriesSafe' /\ NoStaleEntry'
            BY <1>2 DEF IndInv, TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
                        UseIds, Ended, IsTblAt, vars
        <2> QED
            BY <2>1, <2>2, <2>3, <2>4 DEF IndInv
    <1> QED
        BY <1>1, <1>2

(* The remap rule's conjunct: only `Issue`, `Observe` and `Remap` change what it reads. *)
LEMMA RemappedStep == IndInv /\ IssuedAfterRemap /\ [Next]_vars => IssuedAfterRemap'
    <1> SUFFICES ASSUME IndInv, IssuedAfterRemap, [Next]_vars PROVE IssuedAfterRemap'
        OBVIOUS
    <1>1. CASE uses' = uses /\ observed' = observed /\ remapped' = remapped
        BY <1>1 DEF IssuedAfterRemap, UseIds, Ended
    <1>2. CASE \E s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
                  w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases,
                  E \in SUBSET Entries :
                  Issue(s, r, b, x, w, f, m, l, E)
        <2>1. PICK s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
                   w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases,
                   E \in SUBSET Entries :
                   Issue(s, r, b, x, w, f, m, l, E)
            BY <1>2
        <2> DEFINE nu == [stream |-> s, rank |-> r, batch |-> b, range |-> x, write |-> w,
                          fill |-> f, moved |-> m, lease |-> l, epoch |-> epoch[x],
                          pos |-> Len(items[s]),
                          source |-> IF w THEN 0 ELSE written[x], entries |-> E]
        <2>2. /\ Len(uses) \in Nat
              /\ Len(uses') = Len(uses) + 1
              /\ \A a \in UseIds : uses'[a] = uses[a]
              /\ uses'[Len(uses) + 1] = nu
              /\ observed' = observed /\ remapped' = remapped
            BY <2>1, AppendProps DEF IndInv, TypeOK, Issue, UseIds, nu
        <2>3. \A y \in Ranges : remapped'[y] \in 0..Len(uses')
            BY <2>2 DEF IssuedAfterRemap
        <2>4. \A u \in UseIds' : (uses'[u].range \in Direct /\ ~Ended(u)') => u > remapped'[uses'[u].range]
            <3> SUFFICES ASSUME NEW u \in UseIds', uses'[u].range \in Direct, ~Ended(u)'
                         PROVE  u > remapped'[uses'[u].range]
                OBVIOUS
            <3>1. CASE u \in UseIds
                BY <2>2, <3>1 DEF IssuedAfterRemap, Ended
            <3>2. CASE u = Len(uses) + 1
                <4>1. remapped[x] \in 0..Len(uses)
                    BY DEF IssuedAfterRemap
                <4> QED
                    BY <2>2, <3>2, <4>1 DEF nu
            <3> QED
                BY <2>2, <3>1, <3>2 DEF UseIds
        <2> QED
            BY <2>3, <2>4 DEF IssuedAfterRemap
    <1>3. CASE \E p \in PointIds : Observe(p)
        <2>1. PICK p \in PointIds : Observe(p)
            BY <1>3
        <2>2. \A u \in UseIds : Ended(u) => Ended(u)'
            <3> SUFFICES ASSUME NEW u \in UseIds, Ended(u) PROVE Ended(u)'
                OBVIOUS
            <3>1. uses[u].stream \in Streams /\ uses[u].pos \in Nat
                  /\ observed[uses[u].stream] \in Nat
                  /\ points[p].cover[uses[u].stream] \in Nat
                BY DEF IndInv, TypeOK, Use, UseIds, Point, PointIds
            <3>2. observed'[uses[u].stream] \in Nat
                  /\ observed[uses[u].stream] <= observed'[uses[u].stream]
                BY <2>1, <3>1 DEF Observe, Max
            <3> QED
                BY <2>1, <3>1, <3>2 DEF Ended, Observe
        <2> QED
            BY <2>1, <2>2 DEF IssuedAfterRemap, Observe, UseIds
    <1>4. CASE \E x \in Ranges : Remap(x)
        <2>1. PICK x \in Ranges : Remap(x)
            BY <1>4
        <2>2. ~("RemapUnobserved" \in Hazards)
            BY Assumptions DEF Design
        <2>3. Len(uses) \in Nat
            BY LenProperties DEF IndInv, TypeOK
        <2>4. \A y \in Ranges : remapped'[y] \in 0..Len(uses')
            BY <2>1, <2>3 DEF IssuedAfterRemap, Remap, IndInv, TypeOK
        <2>5. \A u \in UseIds' : (uses'[u].range \in Direct /\ ~Ended(u)') => u > remapped'[uses'[u].range]
            <3> SUFFICES ASSUME NEW u \in UseIds, uses[u].range \in Direct, ~Ended(u)
                         PROVE  u > remapped'[uses[u].range]
                BY <2>1 DEF Remap, UseIds, Ended
            \* The guard ended every use of x, so an unended use names another range.
            <3>1. uses[u].range # x
                BY <2>1, <2>2 DEF Remap
            <3>2. uses[u].range \in Ranges
                BY DEF IndInv, TypeOK, Use, UseIds
            <3>3. remapped'[uses[u].range] = remapped[uses[u].range]
                BY <2>1, <3>1, <3>2 DEF Remap, IndInv, TypeOK
            <3> QED
                BY <3>3 DEF IssuedAfterRemap
        <2> QED
            BY <2>4, <2>5 DEF IssuedAfterRemap
    <1>5. CASE \E s \in Streams : Record(s) \/ Pass(s) \/ Lose(s)
        BY <1>1, <1>5 DEF Record, Pass, Lose
    <1>6. CASE \E s \in Streams, p \in PointIds : Wait(s, p)
        BY <1>1, <1>6 DEF Wait
    <1>7. CASE \E r \in Ranks, n \in 1..MaxBatch : Report(r, n)
        BY <1>1, <1>7 DEF Report
    <1>8. CASE \E x \in Ranges : Grant(x) \/ Map(x) \/ Release(x) \/ Unmap(x) \/ Place(x)
        BY <1>1, <1>8 DEF Grant, Map, Release, Unmap, Place
    <1>9. CASE \E l \in LeaseIds : Return(l)
        BY <1>1, <1>9 DEF Return
    <1>10. CASE \E e \in Entries, u \in Units \cup {NoUnit} : SetEntry(e, u)
        BY <1>1, <1>10 DEF SetEntry
    <1>11. CASE \E u \in Units : GiveBack(u) \/ Grow(u)
        BY <1>1, <1>11 DEF GiveBack, Grow
    <1>12. CASE UNCHANGED vars
        BY <1>1, <1>12 DEF vars
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

(* The dual-arena conjunct: read-only aliases, guard pages, and TableRing slot leases. *)
LEMMA DualArenaStep == IndInv /\ DualArenaInv /\ [Next]_vars => DualArenaInv'
    <1> SUFFICES ASSUME IndInv, DualArenaInv, [Next]_vars PROVE DualArenaInv'
        OBVIOUS
    <1>1. CASE uses' = uses /\ mapping' = mapping /\ passed' = passed
        BY <1>1 DEF DualArenaInv, NoWriteToReadOnlyAlias, GuardPageIsolation,
                    NoTableOverwriteWhileLeased, UseIds, UsePassed
    <1>2. CASE \E s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
                  w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases,
                  E \in SUBSET Entries :
                  Issue(s, r, b, x, w, f, m, l, E)
        <2>1. PICK s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
                   w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases,
                   E \in SUBSET Entries :
                   Issue(s, r, b, x, w, f, m, l, E)
            BY <1>2
        <2>2. ~("MapGuardPage" \in Hazards)
              /\ ~("WriteToReadOnlyAlias" \in Hazards)
              /\ ~("TableOverwriteWhileLeased" \in Hazards)
            BY Assumptions DEF Design
        <2> DEFINE nu == [stream |-> s, rank |-> r, batch |-> b, range |-> x, write |-> w,
                          fill |-> f, moved |-> m, lease |-> l, epoch |-> epoch[x],
                          pos |-> Len(items[s]),
                          source |-> IF w THEN 0 ELSE written[x], entries |-> E]
        <2>3. /\ Len(uses) \in Nat
              /\ Len(uses') = Len(uses) + 1
              /\ \A a \in UseIds : uses'[a] = uses[a]
              /\ uses'[Len(uses) + 1] = nu
              /\ mapping' = mapping /\ passed' = passed
            BY <2>1, AppendProps DEF IndInv, TypeOK, Issue, UseIds, nu
        <2>4. NoWriteToReadOnlyAlias'
            <3> SUFFICES ASSUME NEW u \in UseIds', uses'[u].range \in ReadOnly
                         PROVE  ~uses'[u].write
                BY DEF NoWriteToReadOnlyAlias
            <3>1. CASE u \in UseIds
                BY <2>3, <3>1 DEF DualArenaInv, NoWriteToReadOnlyAlias
            <3>2. CASE u = Len(uses) + 1
                BY <2>1, <2>2, <2>3, <3>2 DEF Issue, nu
            <3> QED
                BY <2>3, <3>1, <3>2 DEF UseIds
        <2>5. GuardPageIsolation'
            <3>1. \A g \in Guard : mapping'[g] = "free"
                BY <2>3 DEF DualArenaInv, GuardPageIsolation
            <3>2. \A u \in UseIds' : uses'[u].range \notin Guard
                <4> SUFFICES ASSUME NEW u \in UseIds' PROVE uses'[u].range \notin Guard
                    OBVIOUS
                <4>1. CASE u \in UseIds
                    BY <2>3, <4>1 DEF DualArenaInv, GuardPageIsolation
                <4>2. CASE u = Len(uses) + 1
                    BY <2>1, <2>2, <2>3, <4>2 DEF Issue, nu
                <4> QED
                    BY <2>3, <4>1, <4>2 DEF UseIds
            <3> QED
                BY <3>1, <3>2 DEF GuardPageIsolation
        <2>6. NoTableOverwriteWhileLeased'
            <3> SUFFICES ASSUME NEW r0 \in UseIds', NEW u \in UseIds',
                                r0 < u, uses'[u].range \in TableSlot,
                                uses'[u].range = uses'[r0].range,
                                uses'[u].write, uses'[r0].lease # uses'[u].lease
                         PROVE  UsePassed(r0)'
                BY DEF NoTableOverwriteWhileLeased
            <3>1. r0 \in UseIds /\ uses'[r0] = uses[r0]
                BY <2>3 DEF UseIds
            <3>2. CASE u \in UseIds
                BY <2>3, <3>1, <3>2 DEF DualArenaInv, NoTableOverwriteWhileLeased, UsePassed
            <3>3. CASE u = Len(uses) + 1
                <4>1. x \in TableSlot /\ x \in Direct /\ w /\ uses[r0].range = x /\ uses[r0].lease # l
                    BY <2>3, <3>1, <3>3, Assumptions DEF nu, Sizes
                <4>2. /\ uses[r0].lease \in LeaseIds
                      /\ leases[uses[r0].lease].range = x
                      /\ (Ended(r0) \/ leases[uses[r0].lease].live)
                    BY <3>1, <4>1 DEF IndInv, LeaseRule
                <4>3. ~leases[uses[r0].lease].live
                    BY <2>1, <2>2, <4>1, <4>2 DEF Issue
                <4>4. Ended(r0)
                    BY <4>2, <4>3
                <4>5. UsePassed(r0)
                    BY <3>1, <4>4 DEF IndInv, TypeOK, Truth, Ended, UsePassed, Use, UseIds
                <4> QED
                    BY <2>3, <3>1, <4>5 DEF UsePassed
            <3> QED
                BY <2>3, <3>2, <3>3 DEF UseIds
        <2> QED
            BY <2>4, <2>5, <2>6 DEF DualArenaInv
    <1>3. CASE \E s \in Streams : Pass(s)
        <2>1. PICK s \in Streams : Pass(s)
            BY <1>3
        <2>2. \A u \in UseIds : UsePassed(u) => UsePassed(u)'
            <3> SUFFICES ASSUME NEW u \in UseIds, UsePassed(u) PROVE UsePassed(u)'
                OBVIOUS
            <3>1. uses[u].stream \in Streams /\ uses[u].pos \in Nat
                  /\ passed[uses[u].stream] \in Nat
                BY DEF IndInv, TypeOK, Use, UseIds
            <3>2. passed[uses[u].stream] <= passed'[uses[u].stream] /\ passed'[uses[u].stream] \in Nat
                <4>1. CASE uses[u].stream = s
                    BY <2>1, <3>1, <4>1 DEF IndInv, TypeOK, Pass
                <4>2. CASE uses[u].stream # s
                    BY <2>1, <3>1, <4>2 DEF IndInv, TypeOK, Pass
                <4> QED
                    BY <4>1, <4>2
            <3> QED
                BY <2>1, <3>1, <3>2 DEF Pass, UsePassed
        <2> QED
            BY <2>1, <2>2 DEF DualArenaInv, NoWriteToReadOnlyAlias, GuardPageIsolation,
                              NoTableOverwriteWhileLeased, Pass, UseIds
    <1>4. CASE \E x \in Ranges : Map(x)
        <2>1. PICK x \in Ranges : Map(x)
            BY <1>4
        <2>2. ~("MapGuardPage" \in Hazards)
            BY Assumptions DEF Design
        <2>3. x \notin Guard
            BY <2>1, <2>2 DEF Map
        <2> QED
            BY <2>1, <2>3, Assumptions DEF IndInv, TypeOK, DualArenaInv, NoWriteToReadOnlyAlias,
                                          GuardPageIsolation, NoTableOverwriteWhileLeased,
                                          Map, UseIds, UsePassed, Sizes
    <1>5. CASE \E x \in Ranges : Release(x)
        <2>1. PICK x \in Ranges : Release(x)
            BY <1>5
        <2>2. x \notin Guard
            BY <2>1 DEF DualArenaInv, GuardPageIsolation, Release
        <2> QED
            BY <2>1, <2>2, Assumptions DEF IndInv, TypeOK, DualArenaInv, NoWriteToReadOnlyAlias,
                                          GuardPageIsolation, NoTableOverwriteWhileLeased,
                                          Release, UseIds, UsePassed, Sizes
    <1>6. CASE \E x \in Ranges : Unmap(x)
        <2>1. PICK x \in Ranges : Unmap(x)
            BY <1>6
        <2> QED
            BY <2>1, Assumptions DEF IndInv, TypeOK, DualArenaInv, NoWriteToReadOnlyAlias,
                                     GuardPageIsolation, NoTableOverwriteWhileLeased,
                                     Unmap, UseIds, UsePassed, Sizes
    <1>7. CASE \E s \in Streams : Record(s) \/ Lose(s)
        BY <1>1, <1>7 DEF Record, Lose
    <1>8. CASE \E s \in Streams, p \in PointIds : Wait(s, p)
        BY <1>1, <1>8 DEF Wait
    <1>9. CASE \E p \in PointIds : Observe(p)
        BY <1>1, <1>9 DEF Observe
    <1>10. CASE \E r \in Ranks, n \in 1..MaxBatch : Report(r, n)
        BY <1>1, <1>10 DEF Report
    <1>11. CASE \E x \in Ranges : Grant(x) \/ Place(x) \/ Remap(x)
        BY <1>1, <1>11 DEF Grant, Place, Remap
    <1>12. CASE \E l \in LeaseIds : Return(l)
        BY <1>1, <1>12 DEF Return
    <1>13. CASE \E e \in Entries, u \in Units \cup {NoUnit} : SetEntry(e, u)
        BY <1>1, <1>13 DEF SetEntry
    <1>14. CASE \E u \in Units : GiveBack(u) \/ Grow(u)
        BY <1>1, <1>14 DEF GiveBack, Grow
    <1>15. CASE UNCHANGED vars
        BY <1>1, <1>15 DEF vars
    <1> QED
        BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15 DEF Next

THEOREM Safe == Spec => []Safety
    <1>1. Spec => []Ind
        <2>1. Init => Ind
            BY InitImpliesInd, InitImpliesRemapped, InitImpliesDualArena DEF Ind
        <2>2. Ind /\ [Next]_vars => Ind'
            BY NextPreservesInd, RemappedStep, DualArenaStep DEF Ind
        <2> QED
            BY <2>1, <2>2, PTL DEF Spec
    <1> QED
        BY <1>1, IndImpliesSafety, PTL

=============================================================================
