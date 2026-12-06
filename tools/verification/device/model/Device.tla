------------------------------- MODULE Device -------------------------------
(***************************************************************************)
(* The device interface between HLSE's verified core and its backends *)
(* as an abstract machine.                                                 *)
(*                                                                         *)
(* Every device operation is a *use* of one named range on one stream,     *)
(* with its access (read or write). A stream runs its items in the order   *)
(* they were issued: uses, *points* (a single record of a fresh event) and *)
(* waits on another stream's point. The device passes a stream's items one *)
(* by one (`Pass`), never a wait whose point it has not passed; a stream   *)
(* whose device met a sticky error passes nothing more (`Lose`). The host  *)
(* knows that a use ended only by *observing* a point recorded after it on *)
(* its stream, or after a wait of its stream that covers it (`Observe`).   *)
(*                                                                         *)
(* Positions are 0-based: the item at position i of stream s is            *)
(* items[s][i + 1], and a stream has passed every item at a position below *)
(* passed[s]. A point recorded at position k on s covers every item of s   *)
(* below k, and on every other stream t everything its stream had waited   *)
(* for (its cover[t]); waiting it on s raises what s is ordered after      *)
(* (horizon[s]); observing it raises what the host knows ended            *)
(* (observed).                                                             *)
(*                                                                         *)
(* The interface's rules, each an action's precondition below:             *)
(* - completion: a rank reports a batch ended (`Report`) only when every   *)
(*   use of that batch on that rank ended (was observed);                  *)
(* - order: a use on stream s of a range another stream's use touches, one *)
(*   of the two writing, is issued only when that use ended, is covered by *)
(*   a wait of s, or belongs to a batch its rank reported ended (the       *)
(*   buffer pool's stamps, lifted from points by the completion rule);     *)
(* - lease: a use of a directly addressed range holds a live lease of the  *)
(*   range's current mapping; a lease returns only when every use that     *)
(*   held it ended; an owner unmaps a range only when no lease of it is    *)
(*   live;                                                                 *)
(* - remap: an owner replaces a mapped direct range's backing in place     *)
(*   (a suspend or restore of its storage, a rebind of a weight) only once *)
(*   every use of the range ended; its leases stay live, since the         *)
(*   addresses they name stay valid;                                       *)
(* - address: a range is mapped again (a new mapping at the same address)  *)
(*   only once it was unmapped, so only after every lease of the previous  *)
(*   mapping returned;                                                     *)
(* - truth: nothing but an observed point raises `observed`;              *)
(* - contents: a use reads a range only once a write that fills it (every *)
(*   byte: a clear, a whole-page copy) was issued since the range was last *)
(*   mapped or placed (given to a new holder): a read names that write as  *)
(*   its source, which the order rule and the stream's order put before   *)
(*   it. A partial write (a token's slots of a page) fills nothing.        *)
(*                                                                         *)
(* - tables: a step reads device-table entries when it runs and touches the *)
(*   units they name; a table names only held units; a unit is given back *)
(*   only once no entry names it and every step issued while one did      *)
(*   ended; a unit is grown (mapped again) only while no entry names it.  *)
(*                                                                         *)
(* Index-addressed ranges (KV and state pages, reached through device      *)
(* tables) carry no lease: the buffer pool's stamps protect them, which    *)
(* the order rule states. Direct ranges (runner regions, weights, spare    *)
(* segments, workspaces) carry leases.                                     *)
(*                                                                         *)
(* `core/src/device/` is this machine in Rust, verified in place by Verus  *)
(* with one `spec fn` per action below.                                    *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Streams,    \* the device's streams
    Ranks,      \* the ranks that report batches ended
    NoRank,     \* the rank of a use no batch numbers (a host-tier copy, a capture)
    Ranges,     \* named ranges of memory
    Direct,     \* the directly addressed ranges, which leases protect
    ReadOnly,   \* read-only mapped ranges (weights, ImmutableArena RO alias)
    Guard,      \* unmapped guard-page VA holes (never mapped, never used)
    TableSlot,  \* TableRing slot ranges (cannot overwrite while another lease is live)
    MaxBatch,   \* the largest batch number
    MaxUses,    \* bound on uses issued
    MaxPoints,  \* bound on points recorded
    MaxItems,   \* bound on each stream's items
    MaxLeases,  \* bound on leases granted
    MaxEpoch,   \* bound on the mappings of a direct range
    Units,      \* the arena's units, which the buffer pool gives back and grows
    Entries,    \* entries of the device tables, each naming a unit or none
    NoUnit,     \* what an entry that names no unit holds
    EntryStream,\* EntryStream[e]: the stream entry e's table writes and reading steps run on
    MaxGrow,    \* bound on the mappings of a unit
    Hazards     \* active hazard names ({} for the design)

ASSUME Direct \subseteq Ranges /\ ReadOnly \subseteq Ranges /\ Guard \subseteq Direct
       /\ TableSlot \subseteq Direct /\ NoRank \notin Ranks /\ NoUnit \notin Units
       /\ EntryStream \in [Entries -> Streams]

VARIABLES
    items,      \* items[s]: the items issued on s, in order
    passed,     \* passed[s]: how many of them the device passed
    lost,       \* the streams whose device met a sticky error
    uses,       \* every use issued, by number
    points,     \* every point recorded, by number
    horizon,    \* horizon[s][t]: positions of t below it are ordered before s's next item
    observed,   \* observed[t]: positions of t below it ended, as the host knows
    reported,   \* reported[r]: the last batch rank r reported ended
    leases,     \* every lease granted, by number
    mapping,    \* mapping[x]: "free", "owned" or "retiring" (owner gave it up, leases out)
    epoch,      \* epoch[x]: the number of the range's current or last mapping or placement
    written,    \* written[x]: the last write of x since its mapping or placement (0 for none)
    held,       \* held[u]: whether unit u is mapped for the pool
    grown,      \* grown[u]: the number of unit u's current or last mapping
    tbl,        \* tbl[e]: the unit and its mapping the host last wrote into entry e
    dtbl,       \* dtbl[e]: what entry e holds on the device, as the device passed table writes
    twrites,    \* every table write issued, by number: entry, unit, mapping
    stamp,      \* stamp[u]: the last use issued while an entry named u (0 for none)
    fault,      \* whether the device passed a step over an entry naming an unheld unit
    remapped    \* remapped[x]: the uses issued when x's backing was last replaced in place (0 for none)

vars == <<items, passed, lost, uses, points, horizon, observed, reported, leases, mapping, epoch,
          written, held, grown, tbl, dtbl, twrites, stamp, fault, remapped>>
tables == <<held, grown, tbl, dtbl, twrites, stamp, fault>>

Pages == Ranges \ Direct
Max(a, b) == IF a >= b THEN a ELSE b

Item == [kind : {"use", "record", "wait", "table"}, id : Nat]
Use == [stream : Streams, rank : Ranks \cup {NoRank}, batch : Nat, range : Ranges,
        write : BOOLEAN, fill : BOOLEAN, moved : BOOLEAN, lease : Nat, epoch : Nat, pos : Nat,
        source : Nat, entries : SUBSET Entries]
Slot == [unit : Units \cup {NoUnit}, grown : Nat]
TableWrite == [entry : Entries, unit : Units \cup {NoUnit}, grown : Nat]
Point == [stream : Streams, pos : Nat, cover : [Streams -> Nat]]
Lease == [range : Direct, epoch : Nat, live : BOOLEAN]

UseIds == 1..Len(uses)
PointIds == 1..Len(points)
LeaseIds == 1..Len(leases)

\* The device passed use u / point p.
UsePassed(u) == uses[u].pos < passed[uses[u].stream]
PointPassed(p) == points[p].pos < passed[points[p].stream]

\* The host observed a point that covers use u.
Ended(u) == uses[u].pos < observed[uses[u].stream]

\* Uses a and b on two streams touch one range, one of them writing.
Conflict(a, b) ==
    /\ uses[a].stream # uses[b].stream
    /\ uses[a].range = uses[b].range
    /\ uses[a].write \/ uses[b].write

\* What makes use a ordered before the next item of stream s.
Known(s, a) ==
    \/ uses[a].pos < horizon[s][uses[a].stream]
    \/ Ended(a)
    \/ uses[a].rank # NoRank /\ uses[a].batch <= reported[uses[a].rank]

Init ==
    /\ items = [s \in Streams |-> <<>>]
    /\ passed = [s \in Streams |-> 0]
    /\ lost = {}
    /\ uses = <<>>
    /\ points = <<>>
    /\ horizon = [s \in Streams |-> [t \in Streams |-> 0]]
    /\ observed = [t \in Streams |-> 0]
    /\ reported = [r \in Ranks |-> 0]
    /\ leases = <<>>
    /\ mapping = [x \in Ranges |-> IF x \in Direct THEN "free" ELSE "owned"]
    /\ epoch = [x \in Ranges |-> 0]
    /\ written = [x \in Ranges |-> 0]
    /\ held = [u \in Units |-> TRUE]
    /\ grown = [u \in Units |-> 0]
    /\ tbl = [e \in Entries |-> [unit |-> NoUnit, grown |-> 0]]
    /\ dtbl = [e \in Entries |-> [unit |-> NoUnit, grown |-> 0]]
    /\ twrites = <<>>
    /\ stamp = [u \in Units |-> 0]
    /\ fault = FALSE
    /\ remapped = [x \in Ranges |-> 0]

(***************************************************************************)
(* Issue: the backend enqueues a use of range x on stream s, for batch b   *)
(* of rank r (b = 0 and r = NoRank for work no batch numbers), holding     *)
(* lease l for a direct range. `moved` marks a page move's copy; `f`      *)
(* marks a write that fills the range (every byte of it).                  *)
(***************************************************************************)
Issue(s, r, b, x, w, f, m, l, E) ==
    /\ Len(uses) < MaxUses
    \* A step reads only device-table entries owned by its stream.
    /\ \A e \in E : EntryStream[e] = s
    /\ Len(items[s]) < MaxItems
    /\ f => w
    \* Guard-page isolation, which the hazard MapGuardPage leaves out.
    /\ x \notin Guard \/ "MapGuardPage" \in Hazards
    \* Hardware read-only alias protection, which WriteToReadOnlyAlias leaves out.
    /\ ~(w /\ x \in ReadOnly) \/ "WriteToReadOnlyAlias" \in Hazards
    /\ \/ r = NoRank /\ b = 0
       \/ r \in Ranks /\ b \in 1..MaxBatch /\ b > reported[r]
    /\ IF x \in Direct
          THEN /\ l \in LeaseIds
               /\ leases[l].live
               /\ leases[l].range = x
          ELSE l = 0
    \* TableRing slot overwrite protection, which TableOverwriteWhileLeased leaves out.
    /\ (w /\ x \in TableSlot) =>
         \/ "TableOverwriteWhileLeased" \in Hazards
         \/ \A l2 \in LeaseIds : (l2 # l /\ leases[l2].range = x) => ~leases[l2].live
    \* The contents rule, which the hazard ReadUnwritten leaves out.
    /\ w \/ written[x] # 0 \/ "ReadUnwritten" \in Hazards
    \* The order rule, which the hazard UnorderedReuse leaves out.
    /\ "UnorderedReuse" \in Hazards
       \/ \A a \in UseIds :
             (uses[a].stream # s /\ uses[a].range = x /\ (uses[a].write \/ w)) => Known(s, a)
    /\ uses' = Append(uses, [stream |-> s, rank |-> r, batch |-> b, range |-> x, write |-> w,
                             fill |-> f, moved |-> m, lease |-> l, epoch |-> epoch[x], pos |-> Len(items[s]),
                             source |-> IF w THEN 0 ELSE written[x], entries |-> E])
    /\ items' = [items EXCEPT ![s] = Append(@, [kind |-> "use", id |-> Len(uses) + 1])]
    \* PartialFill takes a partial write for one that fills the range.
    /\ written' = IF w /\ (f \/ "PartialFill" \in Hazards)
                     THEN [written EXCEPT ![x] = Len(uses) + 1] ELSE written
    /\ UNCHANGED <<passed, lost, points, horizon, observed, reported, leases, mapping, epoch>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Record: a fresh point on stream s, after everything issued on it. *)
Record(s) ==
    /\ Len(points) < MaxPoints
    /\ Len(items[s]) < MaxItems
    /\ points' = Append(points, [stream |-> s, pos |-> Len(items[s]),
                                 cover |-> [t \in Streams |->
                                              IF t = s THEN Len(items[s]) ELSE horizon[s][t]]])
    /\ items' = [items EXCEPT ![s] = Append(@, [kind |-> "record", id |-> Len(points) + 1])]
    /\ UNCHANGED <<passed, lost, uses, horizon, observed, reported, leases, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Wait: stream s waits point p of another stream. *)
Wait(s, p) ==
    /\ p \in PointIds
    /\ points[p].stream # s
    /\ Len(items[s]) < MaxItems
    /\ horizon' = [horizon EXCEPT ![s] = [t \in Streams |-> Max(@[t], points[p].cover[t])]]
    /\ items' = [items EXCEPT ![s] = Append(@, [kind |-> "wait", id |-> p])]
    /\ UNCHANGED <<passed, lost, uses, points, observed, reported, leases, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Pass: the device passes the next item of stream s. *)
Pass(s) ==
    /\ s \notin lost
    /\ passed[s] < Len(items[s])
    /\ LET item == items[s][passed[s] + 1]
       IN item.kind = "wait" => PointPassed(item.id)
    /\ passed' = [passed EXCEPT ![s] = @ + 1]
    /\ LET item == items[s][passed[s] + 1]
       IN /\ dtbl' = IF item.kind = "table"
                       THEN [dtbl EXCEPT ![twrites[item.id].entry] =
                                [unit |-> twrites[item.id].unit, grown |-> twrites[item.id].grown]]
                       ELSE dtbl
          \* A step touches the unit each entry it reads names when it runs.
          /\ fault' = \/ fault
                      \/ /\ item.kind = "use"
                         /\ \E e \in uses[item.id].entries :
                               /\ dtbl[e].unit # NoUnit
                               /\ ~held[dtbl[e].unit] \/ grown[dtbl[e].unit] # dtbl[e].grown
    /\ UNCHANGED <<items, lost, uses, points, horizon, observed, reported, leases, mapping, epoch, written>>
    /\ UNCHANGED <<held, grown, tbl, twrites, stamp, remapped>>

(* Lose: the device of stream s met a sticky error; s passes nothing more. *)
Lose(s) ==
    /\ s \notin lost
    /\ lost' = lost \cup {s}
    /\ UNCHANGED <<items, passed, uses, points, horizon, observed, reported, leases, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Observe: the host sees the device passed point p (a query or a synchronize). *)
Observe(p) ==
    /\ p \in PointIds
    /\ PointPassed(p)
    /\ observed' = [t \in Streams |-> Max(observed[t], points[p].cover[t])]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, reported, leases, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(***************************************************************************)
(* Report: rank r states every batch up to n ended. The completion rule:   *)
(* every use of those batches on r ended. UnawaitedMove leaves out a page  *)
(* move's copy, UnawaitedWork takes the host's return for the end of all   *)
(* (no condition), FailedNotLost takes a sticky failure for the end of the *)
(* work its lost streams held.                                             *)
(***************************************************************************)
Report(r, n) ==
    /\ n \in (reported[r] + 1)..MaxBatch
    /\ "UnawaitedWork" \in Hazards
       \/ \A u \in UseIds :
             (uses[u].rank = r /\ reported[r] < uses[u].batch /\ uses[u].batch <= n)
                => \/ Ended(u)
                   \/ "UnawaitedMove" \in Hazards /\ uses[u].moved
                   \/ "FailedNotLost" \in Hazards /\ uses[u].stream \in lost
    /\ reported' = [reported EXCEPT ![r] = n]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, leases, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Grant: the owner of direct range x lends a lease of its current mapping. *)
Grant(x) ==
    /\ x \in Direct
    /\ mapping[x] = "owned"
    /\ Len(leases) < MaxLeases
    /\ leases' = Append(leases, [range |-> x, epoch |-> epoch[x], live |-> TRUE])
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Return: lease l comes back once every use that held it ended. EarlyReturn takes a drop for that. *)
Return(l) ==
    /\ l \in LeaseIds
    /\ leases[l].live
    /\ "EarlyReturn" \in Hazards \/ \A u \in UseIds : uses[u].lease = l => Ended(u)
    /\ leases' = [leases EXCEPT ![l].live = FALSE]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, mapping, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Map: the owner maps direct range x again. ReissueLive gives out a retiring range's address. *)
Map(x) ==
    /\ x \in Direct
    /\ x \notin Guard \/ "MapGuardPage" \in Hazards
    /\ mapping[x] = "free" \/ ("ReissueLive" \in Hazards /\ mapping[x] = "retiring")
    /\ epoch[x] < MaxEpoch
    /\ mapping' = [mapping EXCEPT ![x] = "owned"]
    /\ epoch' = [epoch EXCEPT ![x] = @ + 1]
    /\ written' = [written EXCEPT ![x] = 0]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(***************************************************************************)
(* Place: page x is given to a new holder (the buffer pool places a block *)
(* there, a table maps it): its bytes are the previous holder's until     *)
(* written. StaleContents keeps the previous holder's write as if it      *)
(* initialised the page for the new one.                                   *)
(***************************************************************************)
Place(x) ==
    /\ x \in Pages
    /\ epoch[x] < MaxEpoch
    /\ epoch' = [epoch EXCEPT ![x] = @ + 1]
    /\ written' = IF "StaleContents" \in Hazards THEN written ELSE [written EXCEPT ![x] = 0]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, mapping>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Release: the owner gives direct range x up; it is unmapped once unleased. *)
Release(x) ==
    /\ x \in Direct
    /\ mapping[x] = "owned"
    /\ mapping' = [mapping EXCEPT ![x] = "retiring"]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(* Unmap: a retiring range with no live lease is unmapped. ReleaseOnMessage unmaps regardless. *)
Unmap(x) ==
    /\ x \in Direct
    /\ mapping[x] = "retiring"
    /\ "ReleaseOnMessage" \in Hazards \/ \A l \in LeaseIds : leases[l].range = x => ~leases[l].live
    /\ mapping' = [mapping EXCEPT ![x] = "free"]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, epoch, written>>
    /\ UNCHANGED tables
    /\ UNCHANGED remapped

(***************************************************************************)
(* Remap: the owner of direct range x replaces its backing storage at its  *)
(* unchanged addresses: a suspend gives the storage back keeping the bytes *)
(* on the host, a restore maps new storage there with those bytes, a      *)
(* rebind maps another, already written allocation there. It writes every  *)
(* byte of the range at once, so it is taken only once every use of x      *)
(* ended (RemapUnobserved leaves this out); the leases of x stay live, as  *)
(* the graphs that captured its addresses may replay over the new storage. *)
(* The contents stay initialised (`written` is kept) in both kinds: the    *)
(* new storage holds the saved bytes or a published allocation's, each     *)
(* written whole before the remap. A use issued before the remap names    *)
(* the old storage, which `remapped` records.                             *)
(***************************************************************************)
Remap(x) ==
    /\ x \in Direct
    /\ mapping[x] = "owned"
    /\ "RemapUnobserved" \in Hazards \/ \A u \in UseIds : uses[u].range = x => Ended(u)
    /\ remapped' = [remapped EXCEPT ![x] = Len(uses)]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, mapping,
                   epoch, written>>
    /\ UNCHANGED tables

(***************************************************************************)
(* SetEntry: the host writes entry e of a device table to name unit u (or *)
(* none), a write the device performs in order on the table stream. An    *)
(* entry names only a held unit. Replacing what e named stamps that unit  *)
(* with the last use issued: every step issued so far may read the old    *)
(* entry.                                                                  *)
(***************************************************************************)
SetEntry(e, u) ==
    /\ Len(items[EntryStream[e]]) < MaxItems
    /\ u # NoUnit => held[u]
    /\ twrites' = Append(twrites, [entry |-> e, unit |-> u, grown |-> IF u = NoUnit THEN 0 ELSE grown[u]])
    /\ items' = [items EXCEPT ![EntryStream[e]] = Append(@, [kind |-> "table", id |-> Len(twrites) + 1])]
    /\ tbl' = [tbl EXCEPT ![e] = [unit |-> u, grown |-> IF u = NoUnit THEN 0 ELSE grown[u]]]
    /\ stamp' = IF tbl[e].unit # NoUnit /\ tbl[e].unit # u
                    THEN [stamp EXCEPT ![tbl[e].unit] = Len(uses)] ELSE stamp
    /\ UNCHANGED <<passed, lost, uses, points, horizon, observed, reported, leases, mapping, epoch,
                   written, held, grown, dtbl, fault, remapped>>

(***************************************************************************)
(* GiveBack: the pool gives unit u back to the device (an arena give-back  *)
(* unmaps it). Only once no entry names it (GiveBackUncleared leaves this *)
(* out) and every step issued while one did ended, as the pool's stamps   *)
(* state (UnmapEarly leaves this out).                                     *)
(***************************************************************************)
GiveBack(u) ==
    /\ held[u]
    /\ "GiveBackUncleared" \in Hazards \/ \A e \in Entries : tbl[e].unit # u
    /\ "UnmapEarly" \in Hazards \/ \A a \in UseIds : (a <= stamp[u] /\ uses[a].entries # {}) => Ended(a)
    /\ held' = [held EXCEPT ![u] = FALSE]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, mapping,
                   epoch, written, grown, tbl, dtbl, twrites, stamp, fault, remapped>>

(***************************************************************************)
(* Grow: the pool maps unit u again (an arena grow re-creates its segment) *)
(* for a new holder. Only while no entry names it, on the host or on the   *)
(* device (GrowReissue leaves this out).                                   *)
(***************************************************************************)
Grow(u) ==
    /\ ~held[u]
    /\ grown[u] < MaxGrow
    /\ "GrowReissue" \in Hazards \/ \A e \in Entries : tbl[e].unit # u /\ dtbl[e].unit # u
    /\ held' = [held EXCEPT ![u] = TRUE]
    /\ grown' = [grown EXCEPT ![u] = @ + 1]
    /\ UNCHANGED <<items, passed, lost, uses, points, horizon, observed, reported, leases, mapping,
                   epoch, written, tbl, dtbl, twrites, stamp, fault, remapped>>

Next ==
    \/ \E s \in Streams, r \in Ranks \cup {NoRank}, b \in 0..MaxBatch, x \in Ranges,
          w \in BOOLEAN, f \in BOOLEAN, m \in BOOLEAN, l \in 0..MaxLeases, E \in SUBSET Entries :
          Issue(s, r, b, x, w, f, m, l, E)
    \/ \E s \in Streams : Record(s) \/ Pass(s) \/ Lose(s)
    \/ \E s \in Streams, p \in PointIds : Wait(s, p)
    \/ \E p \in PointIds : Observe(p)
    \/ \E r \in Ranks, n \in 1..MaxBatch : Report(r, n)
    \/ \E x \in Ranges : Grant(x) \/ Map(x) \/ Release(x) \/ Unmap(x) \/ Place(x) \/ Remap(x)
    \/ \E l \in LeaseIds : Return(l)
    \/ \E e \in Entries, u \in Units \cup {NoUnit} : SetEntry(e, u)
    \/ \E u \in Units : GiveBack(u) \/ Grow(u)

Spec == Init /\ [][Next]_vars

=============================================================================
