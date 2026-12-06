--------------------------- MODULE DeviceInductive ---------------------------
(***************************************************************************)
(* Unbounded TLAPS inductive invariant, initiation (`Init => IndInv`), and *)
(* safety implication (`IndInv => Safety`) for `Device.tla` under          *)
(* `Design /\ Sizes` (for arbitrary `Streams`, `Ranks`, `Ranges`, `Units`, *)
(* `Entries`, and bounds `MaxBatch..MaxGrow`).                             *)
(*                                                                         *)
(* Uses direct first-order characterizations `IsWaitMax` and `IsTblAt` of  *)
(* stream wait-horizons and device-table entries (avoiding recursion so    *)
(* every step obligation discharges directly in SMT).                      *)
(***************************************************************************)
EXTENDS DeviceSafety, SequenceTheorems, TLAPS

Design == Hazards = {}

Sizes ==
    /\ Direct \subseteq Ranges
    /\ ReadOnly \subseteq Ranges
    /\ Guard \subseteq Direct
    /\ TableSlot \subseteq Direct
    /\ NoRank \notin Ranks
    /\ NoUnit \notin Units
    /\ EntryStream \in [Entries -> Streams]
    /\ MaxBatch \in Nat
    /\ MaxUses \in Nat
    /\ MaxPoints \in Nat
    /\ MaxItems \in Nat
    /\ MaxLeases \in Nat
    /\ MaxEpoch \in Nat
    /\ MaxGrow \in Nat

ASSUME Assumptions == Design /\ Sizes

Safety == TypeOK /\ Rules /\ Device

(***************************************************************************)
(* First-order stream-prefix predicates.                                   *)
(***************************************************************************)

(* `v` is the maximum cover on stream `t` of all wait items in `it[s][1..i]`
   (0 when no wait item precedes position `i`). *)
IsWaitMax(it, pts, s, i, t, v) ==
    /\ \A k \in 1..i : it[s][k].kind = "wait" => pts[it[s][k].id].cover[t] <= v
    /\ (v = 0 \/ \E k \in 1..i : it[s][k].kind = "wait" /\ pts[it[s][k].id].cover[t] = v)

(* `slot` is the value of device-table entry `e` after the first `i` items of stream `s`. *)
IsTblAt(it, tws, s, e, i, slot) ==
    \/ /\ \A k \in 1..i : ~(it[s][k].kind = "table" /\ tws[it[s][k].id].entry = e)
       /\ slot = [unit |-> NoUnit, grown |-> 0]
    \/ \E k \in 1..i :
          /\ it[s][k].kind = "table" /\ tws[it[s][k].id].entry = e
          /\ \A j \in (k + 1)..i : ~(it[s][j].kind = "table" /\ tws[it[s][j].id].entry = e)
          /\ slot = [unit |-> tws[it[s][k].id].unit, grown |-> tws[it[s][k].id].grown]

(***************************************************************************)
(* Inductive Invariant Conjuncts.                                          *)
(***************************************************************************)

ItemsNamed ==
    \A s \in Streams : \A i \in 1..Len(items[s]) :
        LET item == items[s][i]
        IN /\ item.kind = "use" =>
               /\ item.id \in UseIds
               /\ uses[item.id].stream = s
               /\ uses[item.id].pos = i - 1
           /\ item.kind = "record" =>
               /\ item.id \in PointIds
               /\ points[item.id].stream = s
               /\ points[item.id].pos = i - 1
           /\ item.kind = "wait" =>
               /\ item.id \in PointIds
               /\ points[item.id].stream # s
           /\ item.kind = "table" =>
               /\ item.id \in 1..Len(twrites)
               /\ EntryStream[twrites[item.id].entry] = s

UsesPlaced ==
    \A u \in UseIds :
        /\ uses[u].pos < Len(items[uses[u].stream])
        /\ items[uses[u].stream][uses[u].pos + 1] = [kind |-> "use", id |-> u]
        /\ \A e \in uses[u].entries : EntryStream[e] = uses[u].stream

UsesValid ==
    \A u \in UseIds :
        /\ IF uses[u].rank = NoRank
           THEN uses[u].batch = 0
           ELSE uses[u].batch \in 1..MaxBatch
        /\ IF uses[u].range \in Direct
           THEN /\ uses[u].lease \in LeaseIds
                /\ leases[uses[u].lease].range = uses[u].range
                /\ leases[uses[u].lease].epoch = uses[u].epoch
           ELSE uses[u].lease = 0

PointsPlaced ==
    \A p \in PointIds :
        /\ points[p].pos < Len(items[points[p].stream])
        /\ items[points[p].stream][points[p].pos + 1] = [kind |-> "record", id |-> p]
        /\ points[p].cover[points[p].stream] = points[p].pos

RangesValid ==
    \A x \in Pages : mapping[x] = "owned"

CoversRecorded ==
    \A p \in PointIds, t \in Streams :
        t # points[p].stream =>
            IsWaitMax(items, points, points[p].stream, points[p].pos, t, points[p].cover[t])

Horizons ==
    \A s, t \in Streams :
        IsWaitMax(items, points, s, Len(items[s]), t, horizon[s][t])

WaitsPassed ==
    \A s \in Streams : \A i \in 1..passed[s] :
        items[s][i].kind = "wait" => PointPassed(items[s][i].id)

CoversPassed ==
    \A p \in PointIds, t \in Streams :
        PointPassed(p) => points[p].cover[t] <= passed[t]

Ordered ==
    \A a, b \in UseIds :
        (a < b /\ Conflict(a, b)) =>
            \/ UsePassed(a)
            \/ \E k \in 1..uses[b].pos :
                   /\ items[uses[b].stream][k].kind = "wait"
                   /\ uses[a].pos < points[items[uses[b].stream][k].id].cover[uses[a].stream]

Sourced ==
    /\ \A u \in UseIds :
        IF uses[u].write
        THEN uses[u].source = 0
        ELSE LET w == uses[u].source
             IN /\ w \in UseIds /\ w < u
                /\ uses[w].write /\ uses[w].fill
                /\ uses[w].range = uses[u].range
                /\ uses[w].epoch = uses[u].epoch
    /\ \A x \in Ranges :
        written[x] # 0 =>
            LET w == written[x]
            IN /\ w \in UseIds
               /\ uses[w].write /\ uses[w].fill
               /\ uses[w].range = x
               /\ uses[w].epoch = epoch[x]

StreamOrdered ==
    \A a, b \in UseIds :
        (a < b /\ uses[a].stream = uses[b].stream) => uses[a].pos < uses[b].pos

TblCurrent ==
    \A e \in Entries :
        IsTblAt(items, twrites, EntryStream[e], e, Len(items[EntryStream[e]]), tbl[e])

DtblPassed ==
    \A e \in Entries :
        IsTblAt(items, twrites, EntryStream[e], e, passed[EntryStream[e]], dtbl[e])

TblHeld ==
    \A e \in Entries :
        tbl[e].unit # NoUnit =>
            /\ held[tbl[e].unit]
            /\ grown[tbl[e].unit] = tbl[e].grown

EntriesSafe ==
    \A a \in UseIds : \A e \in uses[a].entries : \A slot \in Slot :
        (~Ended(a) /\ IsTblAt(items, twrites, uses[a].stream, e, uses[a].pos, slot)) =>
            (slot.unit # NoUnit =>
                /\ held[slot.unit]
                /\ grown[slot.unit] = slot.grown
                /\ (tbl[e] = slot \/ a <= stamp[slot.unit]))

IndInv ==
    /\ TypeOK
    /\ ItemsNamed
    /\ UsesPlaced
    /\ UsesValid
    /\ PointsPlaced
    /\ RangesValid
    /\ CoversRecorded
    /\ Horizons
    /\ WaitsPassed
    /\ CoversPassed
    /\ Truth
    /\ Ordered
    /\ CompletionRule
    /\ LeaseRule
    /\ Sourced
    /\ StreamOrdered
    /\ TblCurrent
    /\ DtblPassed
    /\ TblHeld
    /\ EntriesSafe
    /\ NoStaleEntry

(* A use whose range's backing was replaced in place since it was issued
   ended: the remap rule. Kept beside `IndInv` (`Ind`), so the action
   lemmas that leave `uses`, `observed` and `remapped` alone need no step for it. *)
IssuedAfterRemap ==
    /\ \A x \in Ranges : remapped[x] \in 0..Len(uses)
    /\ \A u \in UseIds : (uses[u].range \in Direct /\ ~Ended(u)) => u > remapped[uses[u].range]

DualArenaInv ==
    /\ NoWriteToReadOnlyAlias
    /\ GuardPageIsolation
    /\ NoTableOverwriteWhileLeased

Ind == IndInv /\ IssuedAfterRemap /\ DualArenaInv

(***************************************************************************)
(* Helper Lemmas for IsWaitMax and IsTblAt.                                *)
(***************************************************************************)

LEMMA IsTblAtUnique ==
    ASSUME NEW it, NEW tws, NEW s, NEW e, NEW i \in Nat, NEW s1, NEW s2,
           IsTblAt(it, tws, s, e, i, s1), IsTblAt(it, tws, s, e, i, s2)
    PROVE  s1 = s2
    <1>1. CASE \A k \in 1..i : ~(it[s][k].kind = "table" /\ tws[it[s][k].id].entry = e)
        BY <1>1 DEF IsTblAt
    <1>2. CASE \E k \in 1..i : it[s][k].kind = "table" /\ tws[it[s][k].id].entry = e
        <2>1. PICK k1 \in 1..i :
                /\ it[s][k1].kind = "table" /\ tws[it[s][k1].id].entry = e
                /\ \A j \in (k1 + 1)..i : ~(it[s][j].kind = "table" /\ tws[it[s][j].id].entry = e)
                /\ s1 = [unit |-> tws[it[s][k1].id].unit, grown |-> tws[it[s][k1].id].grown]
            BY <1>2 DEF IsTblAt
        <2>2. PICK k2 \in 1..i :
                /\ it[s][k2].kind = "table" /\ tws[it[s][k2].id].entry = e
                /\ \A j \in (k2 + 1)..i : ~(it[s][j].kind = "table" /\ tws[it[s][j].id].entry = e)
                /\ s2 = [unit |-> tws[it[s][k2].id].unit, grown |-> tws[it[s][k2].id].grown]
            BY <1>2 DEF IsTblAt
        <2>3. k1 = k2
            BY <2>1, <2>2
        <2> QED
            BY <2>1, <2>2, <2>3
    <1> QED
        BY <1>1, <1>2

(***************************************************************************)
(* Initiation (Init => IndInv) and Safety Implication (IndInv => Safety).  *)
(***************************************************************************)

LEMMA InitImpliesInd == Init => IndInv
    <1> SUFFICES ASSUME Init PROVE IndInv
        OBVIOUS
    <1>1. TypeOK
        BY Assumptions DEF Init, TypeOK, Sizes, Slot
    <1>2. ItemsNamed /\ UsesPlaced /\ UsesValid /\ PointsPlaced /\ RangesValid
        BY Assumptions DEF Init, ItemsNamed, UsesPlaced, UsesValid, PointsPlaced, RangesValid,
                           Pages, UseIds, PointIds, LeaseIds, Sizes
    <1>3. CoversRecorded /\ Horizons /\ WaitsPassed /\ CoversPassed /\ Truth
        BY DEF Init, CoversRecorded, Horizons, WaitsPassed, CoversPassed, Truth,
               PointIds, IsWaitMax
    <1>4. Ordered /\ CompletionRule /\ LeaseRule /\ Sourced /\ StreamOrdered
        BY DEF Init, Ordered, CompletionRule, LeaseRule, Sourced, StreamOrdered,
               UseIds, LeaseIds
    <1>5. TblCurrent /\ DtblPassed /\ TblHeld /\ EntriesSafe /\ NoStaleEntry
        BY Assumptions DEF Init, TblCurrent, DtblPassed, TblHeld, EntriesSafe, NoStaleEntry,
                           UseIds, IsTblAt, Sizes
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF IndInv

LEMMA InitImpliesRemapped == Init => IssuedAfterRemap
    BY DEF Init, IssuedAfterRemap, UseIds

LEMMA InitImpliesDualArena == Init => DualArenaInv
    BY Assumptions DEF Init, DualArenaInv, NoWriteToReadOnlyAlias, GuardPageIsolation,
                       NoTableOverwriteWhileLeased, UseIds, Sizes

LEMMA IndImpliesSafety == Ind => Safety
    <1> SUFFICES ASSUME IndInv, IssuedAfterRemap, DualArenaInv PROVE Safety
        BY DEF Ind
    <1>1. TypeOK /\ Rules /\ NoStaleEntry
          /\ NoWriteToReadOnlyAlias /\ GuardPageIsolation /\ NoTableOverwriteWhileLeased
        BY DEF IndInv, DualArenaInv, Rules
    <1>2. NoUnmappedUse
        <2> SUFFICES ASSUME NEW u \in UseIds, uses[u].range \in Direct, ~UsePassed(u)
                     PROVE  /\ mapping[uses[u].range] # "free"
                            /\ epoch[uses[u].range] = uses[u].epoch
                            /\ u > remapped[uses[u].range]
            BY DEF NoUnmappedUse
        <2>1. ~Ended(u)
            BY DEF IndInv, TypeOK, Truth, UsePassed, Ended, Use, UseIds
        <2>2. LET l == uses[u].lease
              IN /\ l \in LeaseIds
                 /\ leases[l].range = uses[u].range
                 /\ leases[l].epoch = uses[u].epoch
                 /\ leases[l].live
            BY <2>1 DEF IndInv, LeaseRule
        <2>3. u > remapped[uses[u].range]
            BY <2>1 DEF IssuedAfterRemap
        <2> QED
            BY <2>2, <2>3 DEF IndInv, LeaseRule
    <1>3. ReportCovers
        <2> SUFFICES ASSUME NEW u \in UseIds, uses[u].rank # NoRank,
                            uses[u].batch <= reported[uses[u].rank]
                     PROVE  UsePassed(u)
            BY DEF ReportCovers
        <2>1. Ended(u)
            BY DEF IndInv, CompletionRule
        <2> QED
            BY <2>1 DEF IndInv, TypeOK, Truth, Ended, UsePassed, Use, UseIds
    <1>4. NoRace
        <2> SUFFICES ASSUME NEW a \in UseIds, NEW b \in UseIds,
                            a < b, Conflict(a, b), UsePassed(b)
                     PROVE  UsePassed(a)
            BY DEF NoRace
        <2>1. CASE UsePassed(a)
            BY <2>1
        <2>2. CASE \E k \in 1..uses[b].pos :
                       /\ items[uses[b].stream][k].kind = "wait"
                       /\ uses[a].pos < points[items[uses[b].stream][k].id].cover[uses[a].stream]
            <3>1. PICK k \in 1..uses[b].pos :
                      /\ items[uses[b].stream][k].kind = "wait"
                      /\ uses[a].pos < points[items[uses[b].stream][k].id].cover[uses[a].stream]
                BY <2>2
            <3>2. uses[a].stream \in Streams /\ uses[b].stream \in Streams
                  /\ uses[a].pos \in Nat /\ uses[b].pos \in Nat
                BY DEF IndInv, TypeOK, Use, UseIds
            <3>3. k \in 1..passed[uses[b].stream] /\ k \in 1..Len(items[uses[b].stream])
                BY <3>1, <3>2 DEF UsePassed, IndInv, TypeOK
            <3>4. LET q == items[uses[b].stream][k].id
                  IN /\ q \in PointIds
                     /\ PointPassed(q)
                     /\ points[q].cover[uses[a].stream] <= passed[uses[a].stream]
                BY <3>1, <3>2, <3>3 DEF IndInv, ItemsNamed, WaitsPassed, CoversPassed
            <3>5. points[items[uses[b].stream][k].id].cover[uses[a].stream] \in Nat
                  /\ passed[uses[a].stream] \in Nat
                BY <3>2, <3>4 DEF IndInv, TypeOK, Point, PointIds
            <3> QED
                BY <3>1, <3>2, <3>4, <3>5 DEF UsePassed
        <2> QED
            BY <2>1, <2>2 DEF IndInv, Ordered
    <1>5. NoUninitRead
        <2> SUFFICES ASSUME NEW u \in UseIds, ~uses[u].write, UsePassed(u)
                     PROVE  LET w == uses[u].source
                            IN /\ w \in UseIds
                               /\ uses[w].write /\ uses[w].fill
                               /\ uses[w].range = uses[u].range
                               /\ uses[w].epoch = uses[u].epoch
                               /\ UsePassed(w)
            BY DEF NoUninitRead
        <2>1. DEFINE w == uses[u].source
        <2>2. /\ w \in UseIds /\ w < u
              /\ uses[w].write /\ uses[w].fill
              /\ uses[w].range = uses[u].range
              /\ uses[w].epoch = uses[u].epoch
            BY DEF IndInv, Sourced
        <2>3. CASE uses[w].stream = uses[u].stream
            <3>1. uses[w].pos < uses[u].pos
                BY <2>2, <2>3 DEF IndInv, StreamOrdered
            <3>2. uses[w].pos \in Nat /\ uses[u].pos \in Nat /\ passed[uses[u].stream] \in Nat
                BY <2>2 DEF IndInv, TypeOK, Use, UseIds
            <3> QED
                BY <2>2, <2>3, <3>1, <3>2 DEF UsePassed
        <2>4. CASE uses[w].stream # uses[u].stream
            <3>1. Conflict(w, u)
                BY <2>2, <2>4 DEF Conflict
            <3> QED
                BY <1>4, <2>2, <3>1 DEF NoRace
        <2> QED
            BY <2>2, <2>3, <2>4
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Safety, Device

=============================================================================
