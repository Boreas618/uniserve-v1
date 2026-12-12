------------------------------- MODULE KvCore -------------------------------
(***************************************************************************)
(* The design model of the Storage Server's buffer pool: who holds         *)
(* each block, with the buffer pool's request handlers, the work it defers *)
(* until a worker group's `completed` word reaches a stamp, and the        *)
(* neighbours it relies on: an executor that meets the assumptions A1 to   *)
(* A4 with batches of unbounded delay, and a control plane that submits    *)
(* any request in any order.                                               *)
(*                                                                         *)
(* A block is one unit; a slot row is a unit of its group's slot region.   *)
(* Holders are sets: a unit is free, or it is held by owners' table        *)
(* entries, the cache, deferred work, copies and tasks. Each handler is one atomic       *)
(* action, because the buffer pool is one value changed through one        *)
(* thread; what is not atomic is three actions: taken, due, finished.      *)
(* A handoff between replicas is a lend of one owner's blocks and an       *)
(* import of them into another owner's, of this pool or of another host's. *)
(*                                                                         *)
(* Each rule R1 to R11 is one guard, in force when its name is in          *)
(* `Rules`; a configuration that leaves one out is that rule's mutation.   *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS
    \* @type: Set(Str);
    Units,       \* the units of the device KV region
    \* @type: Set(Str);
    Slots,       \* the slot rows of every worker group
    \* @type: Set(Str);
    HostUnits,   \* the units of the host pool
    \* @type: Set(Str);
    Keys,        \* the keys a block may be cached under
    \* @type: Set(Str);
    Owners,      \* owner identifiers; the buffer pool takes each once
    \* @type: Set(Str);
    Groups,      \* worker groups, each of one engine epoch (any number: the Rust pool's
                 \* bound of 64 a session is checked by `Open`, outside the model)
    \* @type: Set(Str);
    Positions,   \* the positions of an owner's table
    \* @type: Set(Str);
    Epochs,      \* engine epochs: the clients, one session each
    \* @type: Str -> Str;
    SlotGroup,   \* [Slots -> Groups]: the group a slot row belongs to
    \* @type: Str -> Str;
    GroupEpoch,  \* [Groups -> Epochs]: the epoch a group belongs to
    \* @type: Str -> Str;
    OwnerEpoch,  \* [Owners -> Epochs]: the client an owner identifier names
    \* @type: Str -> Str;
    GroupMemory, \* [Groups -> memories]: the device memory a group's ranks address; the
                 \* groups of two epochs of one layout that name the same ranks map the same
    \* @type: Set(Str);
    TrialEpochs, \* the epochs on trial at the start
    \* @type: Str -> Str;
    UnitRegion,  \* [Units -> regions]: the region a device unit belongs to
    \* @type: Str -> Str;
    UnitChunk,   \* [Units -> chunks]: the device memory a unit occupies; units of the regions
                 \* of two layouts may occupy the same
    \* @type: Str -> Str;
    GroupRegion, \* [Groups -> regions]: the KV region of a group's scheduler
    \* @type: Str -> Str;
    RegionMemory, \* [regions -> memories], on the regions whose units exist once: the one
                  \* memory such a region's units lie in (`Region::memory`), one of the groups'
                  \* memories; a unit of any other region lies in the memory of the group that
                  \* reads it (`LiesIn`)
    \* @type: Set(Str);
    InitialUnits, \* the device units, slot rows and host units in their regions at the start
    \* @type: Set(Str);
    Movable,     \* the device units, slot rows and host units `Resize` may take out of their
                 \* region or put into it
    \* @type: Int;
    MaxBatch,    \* the batches a group launches (a bound of the model)
    \* @type: Int;
    MaxRequests, \* the stamped requests the control plane has under way (a bound)
    \* @type: Int;
    MaxCopies,   \* the copies the buffer pool is asked for (a bound)
    \* @type: Int;
    MaxTasks,    \* the prefetches and remote stores in flight at once (a bound)
    \* @type: Set(Str);
    Losable,     \* the epochs whose engine may be lost
    \* @type: Set(Str);
    Hazards,     \* the hazards of the system as built that are switched on
    \* @type: Bool;
    Eager,       \* whether a completion is handed to its executor when it is produced
    \* @type: Set(Str);
    Rules,       \* the rules in force, a subset of {"R1", ..., "R11"}
    \* @type: Set(Str);
    HostParts,   \* the host parts: a part of the host region on one host
    \* @type: Str -> Set(Str);
    GroupParts,  \* [Groups -> SUBSET HostParts]: the host parts a group's ranks copy with
    \* @type: Str -> Set(Str);
    Readers,     \* [Groups -> SUBSET Groups]: the groups that read the class an owner of
                 \* the group holds, in a memory of their own
    \* @type: Bool;
    Handoffs,    \* whether the control plane lends owners and imports blocks from lends
    \* @type: <<Str, Str>> -> (Str -> Set(Str));
    Covers       \* [Epochs \X Epochs -> [Positions -> SUBSET Positions]]: the positions of
                 \* a lender's table, of the second epoch, whose blocks an importing block at a
                 \* position of the first epoch's table reads: those that hold the request
                 \* positions it covers, as each epoch's layout states the positions of a block
                 \* (`storage::covering`); the position itself when both state the same. A
                 \* position past a request's last one holds no block to read and is not
                 \* stated (`BufferPool::lent_reads`)

VARIABLES
    \* The buffer pool.
    \* @type: Set(Str);
    free,        \* the units no block holds
    \* @type: Str -> Str;
    ostate,      \* [Owners -> {"new", "live", "gone"}]
    \* @type: Str -> Str;
    ogroup,      \* [Owners -> Groups \cup {NONE}]: the group a live owner is attached to
    \* @type: Str -> Str;
    oslot,       \* [Owners -> Slots \cup {NONE}]: its slot row
    \* @type: Str -> (Str -> {k: Str, u: Str});
    table,       \* [Owners -> [Positions -> entry]]: its table of the KV class
    \* @type: Str -> Str;
    cache,       \* [Keys -> Units \cup {NONE}]: the device block cached under a key
    \* @type: Str -> Str;
    hcache,      \* [Keys -> HostUnits \cup {NONE}]: the host block cached under a key
    \* @type: Set({kind: Str, units: Set(Str), after: Str -> Int, o: Str, p: Str, k: Str, c: Int, ok: Bool, g: Str, to: Str});
    deferred,    \* work that waits for stamps: releases, commits, lends, crossings and the
                 \* ends of copies
    \* @type: Set({id: Int, kind: Str, o: Str, p: Str, k: Str, g: Str, read: Str, write: Str, fill: Bool, parts: Set(Str), seq: Int, done: Bool, stopped: Bool});
    copies,      \* the copies in flight, each holding the block it reads and the one it writes
    \* @type: Int;
    ncopy,       \* the copies ever asked for
    \* @type: Set({kind: Str, k: Str, h: Str, expired: Bool, p: Str, o: Str, to: Str, held: Bool, units: Set(Str), writes: Set(Str), places: Set(<<Str, Str>>)});
    tasks,       \* the imports, crossings, prefetches and remote puts in flight, each
                 \* holding the blocks it copies, the lends and the borrows of lends that
                 \* stand (a borrow whose connection closed `expired`, held by its
                 \* revocation), and the imports whose executor was lost (kind "lost"),
                 \* which hold their blocks until their end is reported
    \* @type: Str -> Set(Str);
    valid,       \* [Units \cup HostUnits -> SUBSET (memories \cup HostParts)]: the memories
                 \* that hold a device block's content, and the host parts that hold a
                 \* cached host block's content ({} for a host unit no key caches)
    \* @type: Str -> {d: Str, h: Str};
    vis,         \* [Keys -> [d, h]]: per key, the epoch on trial its device copy and its host
                 \* copy are visible to alone, or NONE for a copy every epoch may use
    \* @type: Set(Str);
    member,      \* the device units, slot rows and host units that are in their region; a
                 \* device unit outside is memory of the deployment's free quota on the
                 \* device, or of another region, a slot row outside is memory of the
                 \* ranks' own processes that its group's slot region does not hold, and a
                 \* host unit outside is memory of the host pool's numbering that its
                 \* region does not hold
    \* @type: Str -> Str;
    trial,       \* [Epochs -> {"no", "yes", "rolled"}]: whether an epoch is on trial, or was
                 \* and its update was rolled back
    \* The control plane: the executors and the requests under way.
    \* @type: Str -> (Str -> (Str -> {u: Str, w: Bool}));
    dbt,         \* [Groups -> [Owners -> [Rows -> entry]]]: the device block tables
    \* @type: Str -> Int;
    launched,    \* [Groups -> 0 .. MaxBatch]: the sequence of the last batch launched
    \* @type: Set({g: Str, seq: Int, reads: Set(<<Str, Str>>), writes: Set(<<Str, Str>>), cr: Set(Str), cw: Set(Str)});
    inflight,    \* the batches launched and not ended
    \* @type: Set({g: Str, o: Str, p: Str, u: Str, w: Bool});
    handoff,     \* completions with runs that no executor was handed yet
    \* @type: Set({kind: Str, e: Str, o: Str, ps: Set(Str), p: Str, k: Str, c: Int, ok: Bool, to: Str, after: Str -> Int, by: Set(Str), sg: Set(Str)});
    requests,    \* stamped requests: being stamped, or submitted and not taken
    \* History, assigned by actions and read by no guard.
    \* @type: Str -> Str;
    alloc,       \* [AllUnits -> Owners \cup {NONE, "shared"}]: whom a held unit was allocated to
    \* @type: Str -> Str;
    sharedKey,   \* [AllUnits -> Keys \cup {NONE}]: the key a unit became shared under
    \* Assigned only by the actions of tasks and of an engine's loss.
    \* @type: Set(Str);
    remote,      \* the keys the remote store acknowledged a copy of
    \* @type: Set(Str);
    lost,        \* the epochs whose engine's processes have exited
    \* @type: Set(<<Str, Str>>);
    bad          \* history: the copies cached from a source not held throughout, <<key, tier>>

pool == <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks, valid,
          vis, trial, member>>
plane == <<dbt, launched, inflight, handoff, requests>>
rare == <<remote, lost, bad>>
vars == <<pool, plane, alloc, sharedKey, rare>>

\* @typeAlias: req = {kind: Str, e: Str, o: Str, ps: Set(Str), p: Str, k: Str, c: Int, ok: Bool, to: Str, after: Str -> Int, by: Set(Str), sg: Set(Str)};
\* @typeAlias: def = {kind: Str, units: Set(Str), after: Str -> Int, o: Str, p: Str, k: Str, c: Int, ok: Bool, g: Str, to: Str};
\* @typeAlias: copy = {id: Int, kind: Str, o: Str, p: Str, k: Str, g: Str, read: Str, write: Str, fill: Bool, parts: Set(Str), seq: Int, done: Bool, stopped: Bool};
\* @typeAlias: task = {kind: Str, k: Str, h: Str, expired: Bool, p: Str, o: Str, to: Str, held: Bool, units: Set(Str), writes: Set(Str), places: Set(<<Str, Str>>)};
\* @typeAlias: batch = {g: Str, seq: Int, reads: Set(<<Str, Str>>), writes: Set(<<Str, Str>>), cr: Set(Str), cw: Set(Str)};
\* @typeAlias: hand = {g: Str, o: Str, p: Str, u: Str, w: Bool};
KvAliases == TRUE
NONE == "none"
SLOT == "slot"                       \* the row of an owner's slot in an executor's tables
AllUnits == Units \cup Slots \cup HostUnits
Rows == Positions \cup {SLOT}
On(rule) == rule \in Rules
Mem(g) == GroupMemory[g]
(* The memory in which group g reads device unit u, and in which a copy or  *)
(* crossing for g makes u valid (`BufferPool::lies_in`): the one memory of  *)
(* u's region when its units exist once, the group's memory otherwise. A   *)
(* block of such a region is valid and read there whichever group holds it. *)
LiesIn(u, g) ==
    IF u \in Units /\ UnitRegion[u] \in DOMAIN RegionMemory
    THEN RegionMemory[UnitRegion[u]]
    ELSE Mem(g)
(* No region whose units exist once: every unit lies in its reader's memory. *)
NoRegionMemory == [r \in {} |-> NONE]
(* R1: a request acts only on owners of its own session. Hazard H7: the    *)
(* Storage Server does not check whose a slot is.                          *)
OwnSession(o, e) == "H7" \in Hazards \/ OwnerEpoch[o] = e
Memories == {GroupMemory[g] : g \in Groups}
AllParts == [g \in Groups |-> HostParts]
NoReaders == [g \in Groups |-> {}]
(* Every epoch's blocks cover as many request positions: an importing      *)
(* block reads the lent block at its own position.                         *)
SamePositions == [x \in Epochs \X Epochs |-> [p \in Positions |-> {p}]]
(* The positions of lender l's table whose blocks the block of owner o at  *)
(* position p reads in an import (`BufferPool::lent_reads`).               *)
LentAt(o, l, p) == Covers[<<OwnerEpoch[o], OwnerEpoch[l]>>][p]
(* Whether a configuration has groups that read in another memory: only    *)
(* then does the control plane issue crossings.                            *)
Crosses == \E g \in Groups : Readers[g] # {}
(* The groups that read what owner o's group writes.                        *)
ReadersOf(o) == IF ogroup[o] \in Groups THEN Readers[ogroup[o]] ELSE {}
(* Whether owner o's crossing waits or runs.                               *)
Replicating(o) ==
    \/ \E t \in tasks : t.kind = "replicate" /\ t.o = o
    \/ \E d \in deferred : d.kind = "replicate" /\ d.o = o

Empty == [k |-> "none", u |-> NONE]
Private(u) == [k |-> "private", u |-> u]
Shared(u) == [k |-> "shared", u |-> u]
NoEntry == [u |-> NONE, w |-> FALSE]
NoStamp == [g \in Groups |-> 0]

(* A3: `completed` of a group is the last batch whose end its executor has *)
(* seen with every earlier batch ended: one less than the earliest batch   *)
(* in flight, or the last batch launched when none is. A stamp is reached  *)
(* when `completed` of every group is at or past the group's stamp.        *)
\* @type: (Str -> Int) => Bool;
Reached(after) ==
    \A g \in Groups :
        /\ \A b \in inflight : b.g = g => after[g] < b.seq
        /\ (~\E b \in inflight : b.g = g) => after[g] <= launched[g]

-----------------------------------------------------------------------------
(* Holders. *)

\* @type: (Str, Str -> (Str -> {k: Str, u: Str}), Str -> Str, Str -> Str, Str -> Str, Set($def), Set($copy), Set($task)) => Bool;
HeldIn(u, tbl, slt, cch, hch, dfr, cps, tsk) ==
    \/ \E o \in Owners, p \in Positions : tbl[o][p].u = u
    \/ \E o \in Owners : slt[o] = u
    \/ \E k \in Keys : cch[k] = u \/ hch[k] = u
    \/ \E d \in dfr : u \in d.units
    \/ \E c \in cps : u = c.read \/ u = c.write
    \/ \E t \in tsk : t.held /\ (u \in t.units \/ u = t.h)

(* Every unit the given holders hold: a unit is in this set exactly when   *)
(* `HeldIn` holds of it (KvFrame's `HeldUnitsIn`).                         *)
\* @type: (Str -> (Str -> {k: Str, u: Str}), Str -> Str, Str -> Str, Str -> Str, Set($def), Set($copy), Set($task)) => Set(Str);
HeldUnits(tbl, slt, cch, hch, dfr, cps, tsk) ==
    (UNION {{tbl[o][p].u : p \in Positions} : o \in Owners}) \cup {slt[o] : o \in Owners}
        \cup {cch[k] : k \in Keys} \cup {hch[k] : k \in Keys}
        \cup (UNION {d.units : d \in dfr}) \cup (UNION {{c.read, c.write} : c \in cps})
        \cup (UNION {t.units \cup {t.h} : t \in {x \in tsk : x.held}})

(* R2: runs return to a region only when the last reference is dropped.    *)
(* What is still held is gathered once, not looked up per dropped unit: an *)
(* engine's loss drops every block of its owners, and a lookup per unit    *)
(* reads every owner's table for each (KvFrame's `ReclaimedHeld` states    *)
(* the same set unit by unit).                                             *)
\* @type: (Set(Str), Str -> (Str -> {k: Str, u: Str}), Str -> Str, Str -> Str, Str -> Str, Set($def), Set($copy), Set($task)) => Set(Str);
ReclaimedWith(dropped, tbl, slt, cch, hch, dfr, cps, tsk) ==
    IF On("R2") THEN dropped \ HeldUnits(tbl, slt, cch, hch, dfr, cps, tsk) ELSE dropped

\* @type: (Str -> Str, Set(Str)) => (Str -> Str);
Reset(f, gone) == [u \in AllUnits |-> IF u \in gone THEN NONE ELSE f[u]]

(* Drop references to `units` in a state whose tables, slots, caches,      *)
(* deferred work, copies and tasks are given: what nothing holds any more  *)
(* is reclaimed.                                                           *)
\* @type: (Set(Str), Str -> (Str -> {k: Str, u: Str}), Str -> Str, Str -> Str, Str -> Str, Set($def), Set($copy), Set($task)) => Bool;
DropWith(units, tbl, slt, cch, hch, dfr, cps, tsk) ==
    LET gone == ReclaimedWith(units, tbl, slt, cch, hch, dfr, cps, tsk)
    IN /\ free' = free \cup gone
       /\ alloc' = Reset(alloc, gone)
       /\ sharedKey' = Reset(sharedKey, gone)

\* @type: (Set(Str), Str -> (Str -> {k: Str, u: Str}), Str -> Str, Str -> Str, Str -> Str, Set($def), Set($copy)) => Bool;
Drop(units, tbl, slt, cch, hch, dfr, cps) ==
    DropWith(units, tbl, slt, cch, hch, dfr, cps, tasks)

Pinned(u) == \E o \in Owners, p \in Positions : table[o][p] = Shared(u)

(* R7: eviction takes a shared block without a pin; R2: and with no other  *)
(* holder.                                                                 *)
Evictable(u) ==
    /\ \E k \in Keys : cache[k] = u
    /\ On("R7") => ~Pinned(u)
    /\ On("R2") => ~\E d \in deferred : u \in d.units
    /\ On("R2") => ~\E c \in copies : u = c.read \/ u = c.write
    /\ On("R2") => ~\E t \in tasks : t.held /\ u \in t.units

(* The units of the KV region of owner o's scheduler: the places of the    *)
(* arena its scheduler's allocator answers for, one block's pages each.    *)
RegionUnits(o) == {u \in Units : UnitRegion[u] = GroupRegion[ogroup[o]]}

(* A device unit for a new private block: a free one, which the queue      *)
(* pair's allocator places it at. The pool evicts nothing to make room: a  *)
(* request it cannot place completes `Shortage`, and the control plane     *)
(* frees room by `Evict`.                                                  *)
Obtain(u) == u \in free /\ cache' = cache

(* R8: a copy made by an epoch on trial is pinned, cloned, loaded, restored *)
(* and stored only for that epoch until the update is committed, and an    *)
(* epoch on trial fills no memory of a copy that others may use.           *)
VisibleDevice(k, o) == On("R8") => vis[k].d \in {NONE, OwnerEpoch[o]}
VisibleHost(k, o) == On("R8") => vis[k].h \in {NONE, OwnerEpoch[o]}
(* The visibility of a copy that epoch e makes.                            *)
MadeBy(e) == IF trial[e] = "no" THEN NONE ELSE e

(* Whether a copy writes for position p of owner o.                        *)
CopyFor(o, p) == \E c \in copies : c.o = o /\ c.p = p

(* Whether owner o's lend waits for its stamps or stands.                  *)
Lending(o) ==
    \/ \E t \in tasks : t.kind = "lend" /\ t.o = o
    \/ \E d \in deferred : d.kind = "lend" /\ d.o = o
(* Whether owner o's import runs. An import whose executor was lost runs  *)
(* no more for its owner (`ImportLost`).                                   *)
Importing(o) == \E t \in tasks : t.kind = "import" /\ t.o = o
(* R1 refuses every request that names an owner whose lend waits or stands *)
(* or whose import runs, but its `Detach`.                                 *)
Moving(o) == Lending(o) \/ Importing(o)

(* Whether owner o's lend stands (`LendDue` took effect and it has not     *)
(* ended).                                                                 *)
Standing(o) == \E t \in tasks : t.kind = "lend" /\ t.o = o
(* Whether a swap copy writes a host block for a position of owner o.      *)
Swapping(o) == \E c \in copies : c.kind = "swap" /\ c.o = o
(* The blocks of owner o's lend: the device blocks its table names and the *)
(* host blocks its lend holds by position since a swap moved them there    *)
(* (`places`, <<position, host unit>> pairs, and `units`, those units).    *)
LendUnits(o) ==
    ({table[o][p].u : p \in Positions} \ {NONE})
        \cup UNION {t.units : t \in {x \in tasks : x.kind = "lend" /\ x.o = o}}
(* Whether something reads owner o's lend: a borrow of another host's      *)
(* server, or an import (or a lost one) that holds one of its blocks       *)
(* without writing it. A swap is refused meanwhile (`Cause::Copy`).        *)
LendRead(o) ==
    \E t \in tasks :
        \/ t.kind = "borrow" /\ t.o = o /\ t.to = NONE
        \/ /\ t.kind \in {"import", "lost"}
           /\ t.held
           /\ (t.units \ t.writes) \cap LendUnits(o) # {}
(* Whether position p of task t (a lend or a transfer's borrow) holds a    *)
(* host block, and that block.                                             *)
HostAt(t, p) == \E x \in t.places : x[1] = p
HostBlock(t, p) == (CHOOSE x \in t.places : x[1] = p)[2]
(* Whether owner o's lend lies wholly in host memory: it stands, no swap   *)
(* copy of it runs, and its table names no block (every block it has is    *)
(* one its lend holds in host memory).                                     *)
OnHost(o) ==
    /\ Standing(o)
    /\ ~Swapping(o)
    /\ \A p \in Positions : table[o][p] = Empty
(* Whether a transfer's borrow holds the blocks of owner o's old lend for  *)
(* an importing session (`to`, its epoch).                                 *)
Transferred(o) == \E t \in tasks : t.kind = "borrow" /\ t.o = o /\ t.to # NONE

(* Whether stamped request r takes away the entry completion h fills.      *)
\* @type: ($req, $hand) => Bool;
Names(r, h) ==
    /\ r.e = OwnerEpoch[h.o]
    /\ r.o = h.o
    /\ CASE r.kind = "release" -> h.p \in r.ps
         [] r.kind \in {"detach", "lend"} -> TRUE
         [] r.kind \in {"commit", "replicate"} -> h.p = r.p
         [] OTHER -> FALSE

(* A completion with runs leaves the buffer pool. The control plane hands  *)
(* it to its executor now, or later, or drops it; it drops it when a       *)
(* stamped request under way names its entry (A1). With `Eager` it is      *)
(* handed on at once, which is the case that addresses the most units:     *)
(* an executor's table then holds at every moment at least what it holds   *)
(* when completions are handed on later or dropped.                        *)
\* @type: ($hand) => Bool;
Give(h) ==
    IF Eager
    THEN /\ handoff' = handoff
         /\ dbt' = IF \E r \in requests : Names(r, h)
                   THEN dbt
                   ELSE [dbt EXCEPT ![h.g][h.o][h.p] = [u |-> h.u, w |-> h.w]]
    ELSE /\ handoff' = handoff \cup {h}
         /\ dbt' = dbt

(* `Give` of one completion that states several entries: each is handed on *)
(* as `Give` hands one on, or kept to be handed on later.                  *)
\* @type: (Set($hand)) => Bool;
GiveAll(hs) ==
    IF Eager
    THEN /\ handoff' = handoff
         /\ dbt' = [g \in Groups |-> [o \in Owners |-> [p \in Rows |->
                      IF \E h \in hs : /\ h.g = g /\ h.o = o /\ h.p = p
                                      /\ ~\E r \in requests : Names(r, h)
                      THEN LET h == CHOOSE x \in hs : x.g = g /\ x.o = o /\ x.p = p
                           IN [u |-> h.u, w |-> h.w]
                      ELSE dbt[g][o][p]]]]
    ELSE /\ handoff' = handoff \cup hs
         /\ dbt' = dbt

-----------------------------------------------------------------------------
(* The buffer pool's handlers of requests that carry no stamp.             *)

Attach(o, g) ==
    /\ On("R1") => /\ ostate[o] = "new"
                    /\ GroupEpoch[g] = OwnerEpoch[o]
                    /\ trial[OwnerEpoch[o]] # "rolled"
                    /\ OwnerEpoch[o] \notin lost
    /\ \E s \in free \cap Slots :
         /\ SlotGroup[s] = g
         /\ free' = free \ {s}
         /\ oslot' = [oslot EXCEPT ![o] = s]
         /\ alloc' = [alloc EXCEPT ![s] = o]
         /\ Give([g |-> g, o |-> o, p |-> SLOT, u |-> s, w |-> TRUE])
    /\ ostate' = [ostate EXCEPT ![o] = "live"]
    /\ ogroup' = [ogroup EXCEPT ![o] = g]
    /\ table' = [table EXCEPT ![o] = [p \in Positions |-> Empty]]
    /\ UNCHANGED <<cache, hcache, deferred, copies, ncopy, tasks, trial, member, valid, vis, launched, inflight, requests, sharedKey>>

Allocate(o, p) ==
    /\ ostate[o] = "live"
    /\ On("R1") => table[o][p] = Empty /\ ~CopyFor(o, p) /\ ~Moving(o)
    /\ \E u \in RegionUnits(o) :
         /\ Obtain(u)
         /\ free' = free \ {u}
         /\ table' = [table EXCEPT ![o][p] = Private(u)]
         /\ alloc' = [alloc EXCEPT ![u] = o]
         /\ sharedKey' = [sharedKey EXCEPT ![u] = NONE]
         /\ valid' = [valid EXCEPT ![u] = {LiesIn(u, ogroup[o])}]
         /\ Give([g |-> ogroup[o], o |-> o, p |-> p, u |-> u, w |-> TRUE])
    /\ UNCHANGED <<ostate, ogroup, oslot, hcache, deferred, copies, ncopy, tasks, trial, member, vis,
                   launched, inflight, requests>>

(* An owner pins a cached block valid in the memory it lies in for the    *)
(* owner's group: its region's one memory, whichever group cached it, or   *)
(* the group's own (`LiesIn`).                                              *)
Pin(o, p, k) ==
    /\ ostate[o] = "live"
    /\ cache[k] # NONE
    /\ LiesIn(cache[k], ogroup[o]) \in valid[cache[k]]
    /\ VisibleDevice(k, o)
    /\ On("R1") => table[o][p] = Empty /\ ~CopyFor(o, p) /\ ~Moving(o)
    /\ table' = [table EXCEPT ![o][p] = Shared(cache[k])]
    /\ Give([g |-> ogroup[o], o |-> o, p |-> p, u |-> cache[k], w |-> FALSE])
    /\ UNCHANGED <<free, ostate, ogroup, oslot, cache, hcache, deferred, copies, ncopy, tasks, trial, member, valid, vis, launched,
                   inflight, requests, alloc, sharedKey>>

Evict(k) ==
    /\ cache[k] # NONE
    /\ Evictable(cache[k])
    /\ cache' = [cache EXCEPT ![k] = NONE]
    \* Hazard H12: state kept twice; here the free list misses the block.
    /\ IF "H12" \in Hazards
       THEN /\ free' = free
            /\ alloc' = Reset(alloc, {cache[k]})
            /\ sharedKey' = Reset(sharedKey, {cache[k]})
       ELSE Drop({cache[k]}, table, oslot, cache', hcache, deferred, copies)
    /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, tasks, trial, member, valid, vis, plane>>

(* A host copy leaves the host tier when nothing but the cache holds it.   *)
EvictHost(k) ==
    /\ hcache[k] # NONE
    /\ On("R2") => ~\E c \in copies : hcache[k] = c.read \/ hcache[k] = c.write
    /\ On("R2") => ~\E t \in tasks : t.held /\ hcache[k] = t.h
    /\ hcache' = [hcache EXCEPT ![k] = NONE]
    /\ valid' = [valid EXCEPT ![hcache[k]] = {}]
    /\ Drop({hcache[k]}, table, oslot, cache, hcache', deferred, copies)
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, tasks, trial, member, vis, plane>>

-----------------------------------------------------------------------------
(* Copies the executor runs. The handler allocates the destination and the *)
(* copy holds the block it reads and the block it writes until its         *)
(* `Finish` takes effect.                                                  *)

\* @type: (Str, Str, Str, Str, Str, Str, Str) => $copy;
Copy(kind, o, p, k, g, read, write) ==
    [id |-> ncopy + 1, kind |-> kind, o |-> o, p |-> p, k |-> k, g |-> g,
     read |-> read, write |-> write,
     fill |-> FALSE,      \* whether it fills a group's memory of a shared block
     parts |-> {},        \* the host parts a fill of a key's host block writes
     seq |-> 0,           \* the batch it ran with; 0 before it starts
     done |-> FALSE,      \* whether its executor returned its `Finish`
     stopped |-> FALSE]   \* whether the scheduler gave it up

(* A task, or a lend or a borrow, of the given kind; the fields of a kind's *)
(* own are set where it starts.                                            *)
\* @type: (Str, Str, Str) => $task;
Task(kind, k, h) ==
    [kind |-> kind, k |-> k, h |-> h, expired |-> FALSE, p |-> NONE,
     o |-> NONE, to |-> NONE, held |-> TRUE, units |-> {}, writes |-> {}, places |-> {}]

(* R5: a clone is a new private block that the executor fills from the     *)
(* cached one. Without the rule the cached block itself becomes private.   *)
Clone(o, p, k) ==
    /\ ncopy < MaxCopies
    /\ ostate[o] = "live"
    /\ cache[k] # NONE
    /\ LiesIn(cache[k], ogroup[o]) \in valid[cache[k]]
    /\ VisibleDevice(k, o)
    /\ On("R1") => table[o][p] = Empty /\ ~CopyFor(o, p) /\ ~Moving(o)
    /\ IF On("R5")
       THEN /\ \E w \in RegionUnits(o) \ {cache[k]} :
                 /\ Obtain(w)
                 /\ free' = free \ {w}
                 /\ alloc' = [alloc EXCEPT ![w] = o]
                 /\ sharedKey' = [sharedKey EXCEPT ![w] = NONE]
                 /\ copies' = copies \cup {Copy("clone", o, p, k, ogroup[o], cache[k], w)}
            /\ ncopy' = ncopy + 1
            /\ UNCHANGED <<table, dbt, handoff>>
       ELSE /\ table' = [table EXCEPT ![o][p] = Private(cache[k])]
            /\ Give([g |-> ogroup[o], o |-> o, p |-> p, u |-> cache[k], w |-> TRUE])
            /\ UNCHANGED <<free, cache, copies, ncopy, alloc, sharedKey>>
    /\ UNCHANGED <<ostate, ogroup, oslot, hcache, deferred, tasks, trial, member, valid, vis, launched, inflight,
                   requests>>

(* A load brings a key from the host to the owner's group: into a new      *)
(* block when the key has no device block, into the memory its block lies *)
(* in for the group (`LiesIn`) when that block is not valid there.         *)
Load(o, p, k) ==
    /\ ncopy < MaxCopies
    /\ ostate[o] = "live"
    /\ hcache[k] # NONE
    /\ VisibleHost(k, o)
    /\ On("R11") => GroupParts[ogroup[o]] \subseteq valid[hcache[k]]
    /\ On("R1") => table[o][p] = Empty /\ ~CopyFor(o, p) /\ ~Moving(o)
    /\ LET here == LiesIn(cache[k], ogroup[o])
           \* The key's device block can be filled for this owner: it is not
           \* valid where it lies for the owner, and its visibility is the one a
           \* copy this owner's epoch makes would have.
           fills == /\ cache[k] # NONE
                    /\ here \notin valid[cache[k]]
                    /\ On("R8") => vis[k].d = MadeBy(OwnerEpoch[o])
           \* The owner can pin the key's device block instead.
           pins == cache[k] # NONE /\ here \in valid[cache[k]] /\ VisibleDevice(k, o)
       IN IF fills
          THEN \* Nothing else fills that memory: no other load, no crossing.
               /\ ~\E c \in copies : c.write = cache[k] /\ LiesIn(c.write, c.g) = here
               /\ ~\E t \in tasks :
                    t.kind = "replicate" /\ LiesIn(cache[k], t.to) = here /\ cache[k] \in t.writes
               /\ copies' = copies \cup
                    {[Copy("load", o, p, k, ogroup[o], hcache[k], cache[k]) EXCEPT !.fill = TRUE]}
               /\ UNCHANGED <<free, cache, alloc, sharedKey>>
          ELSE \* A new block: shared when its `Finish` takes effect if the key
               \* has no device block then, private to the owner otherwise.
               /\ ~pins
               /\ \E w \in RegionUnits(o) \ {cache[k]} :
                    /\ Obtain(w)
                    /\ free' = free \ {w}
                    /\ alloc' = [alloc EXCEPT ![w] = o]
                    /\ sharedKey' = [sharedKey EXCEPT ![w] = NONE]
                    /\ copies' = copies \cup {Copy("load", o, p, k, ogroup[o], hcache[k], w)}
    /\ ncopy' = ncopy + 1
    /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, tasks, trial, member, valid, vis,
                   plane>>

Store(g, k) ==
    /\ ncopy < MaxCopies
    \* R1: the group is of a session that is open.
    /\ On("R1") => GroupEpoch[g] \notin lost
    /\ cache[k] # NONE
    /\ LiesIn(cache[k], g) \in valid[cache[k]]
    /\ On("R8") => vis[k].d \in {NONE, GroupEpoch[g]}
    /\ IF hcache[k] = NONE
       THEN /\ \E h \in free \cap HostUnits :
                 /\ free' = free \ {h}
                 /\ alloc' = [alloc EXCEPT ![h] = "copy"]
                 /\ copies' = copies \cup {Copy("store", NONE, NONE, k, g, cache[k], h)}
       ELSE \* The key's host block lacks some of the group's host parts: the
            \* copy fills those (R5: only parts that do not hold the block).
            /\ ~(GroupParts[g] \subseteq valid[hcache[k]])
            /\ On("R8") => vis[k].h = MadeBy(GroupEpoch[g])
            \* Nothing else fills that block.
            /\ ~\E c \in copies : c.write = hcache[k]
            /\ copies' = copies \cup
                 {[Copy("store", NONE, NONE, k, g, cache[k], hcache[k])
                     EXCEPT !.fill = TRUE,
                            !.parts = IF On("R5") THEN GroupParts[g] \ valid[hcache[k]]
                                      ELSE GroupParts[g]]}
            /\ UNCHANGED <<free, alloc>>
    /\ ncopy' = ncopy + 1
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial, member, valid, vis, plane,
                   sharedKey>>

(* A media request's trajectory: `Save` copies the owner's slot into a new *)
(* host block cached under a key; `Restore` copies such a block back into  *)
(* the owner's slot.                                                       *)
Save(o, k) ==
    /\ ncopy < MaxCopies
    /\ ostate[o] = "live"
    /\ hcache[k] = NONE
    /\ On("R1") => ~Moving(o) /\ ~\E c \in copies : c.o = o /\ c.kind \in {"save", "restore"}
    /\ \E h \in free \cap HostUnits :
         /\ free' = free \ {h}
         /\ alloc' = [alloc EXCEPT ![h] = "copy"]
         /\ copies' = copies \cup {Copy("save", o, NONE, k, ogroup[o], oslot[o], h)}
    /\ ncopy' = ncopy + 1
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial, member,
                   valid, vis, plane, sharedKey>>

Restore(o, k) ==
    /\ ncopy < MaxCopies
    /\ ostate[o] = "live"
    /\ hcache[k] # NONE
    /\ VisibleHost(k, o)
    /\ On("R11") => GroupParts[ogroup[o]] \subseteq valid[hcache[k]]
    /\ On("R1") => ~Moving(o) /\ ~\E c \in copies : c.o = o /\ c.kind \in {"save", "restore"}
    /\ copies' = copies \cup
         {[Copy("restore", o, NONE, k, ogroup[o], hcache[k], oslot[o]) EXCEPT !.fill = TRUE]}
    /\ ncopy' = ncopy + 1
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial,
                   member, valid, vis, plane, alloc, sharedKey>>

-----------------------------------------------------------------------------
(* The control plane issues a stamped request; the executor of every group *)
(* whose device block tables may hold the entries concerned applies and    *)
(* stamps it (A2).                                                         *)

\* @type: (Str, Str, Str, Set(Str), Str, Str, Int, Bool) => $req;
Request(kind, e, o, ps, p, k, c, ok) ==
    [kind |-> kind, e |-> e, o |-> o, ps |-> ps, p |-> p, k |-> k, c |-> c, ok |-> ok,
     to |-> NONE, after |-> NoStamp, by |-> {}, sg |-> {}]

(* A2: the groups that stamp r, fixed when the scheduler issues it: every  *)
(* group of r's session whose device block tables may hold what r          *)
(* concerns, which is the group its owner is attached to, or its copy's    *)
(* group. Each stamps whether or not its table still holds the entries.    *)
\* @type: ($req) => $req;
Issued(r) ==
    [r EXCEPT !.sg = {g \in Groups :
                        /\ GroupEpoch[g] = r.e
                        /\ IF r.kind = "finish"
                           THEN \E c \in copies : c.id = r.c /\ c.g = g
                           ELSE ogroup[r.o] = g \/ g \in ReadersOf(r.o)}]

Issue ==
    /\ Cardinality(requests) < MaxRequests
    /\ \E e \in Epochs \ lost :
         \/ \E o \in Owners :
              \/ \E ps \in (SUBSET Positions) \ {{}} :
                   requests' = requests \cup {Issued(Request("release", e, o, ps, NONE, NONE, 0, FALSE))}
              \/ requests' = requests \cup {Issued(Request("detach", e, o, {}, NONE, NONE, 0, FALSE))}
              \/ \E p \in Positions, k \in Keys :
                   requests' = requests \cup {Issued(Request("commit", e, o, {}, p, k, 0, FALSE))}
              \/ /\ Handoffs
                 /\ requests' = requests \cup
                      {Issued(Request("lend", e, o, {}, NONE, NONE, 0, FALSE))}
              \/ \E p \in Positions, g \in Groups :
                   /\ Crosses
                   /\ requests' = requests \cup
                        {Issued([Request("replicate", e, o, {}, p, NONE, 0, FALSE)
                                   EXCEPT !.to = g])}
         \* The scheduler gives a copy up.
         \* Hazard H13: nothing bounds how long a copy holds its blocks.
         \/ \E c \in 1 .. ncopy :
              /\ "H13" \notin Hazards
              /\ requests' = requests \cup
                   {Issued(Request("finish", e, NONE, {}, NONE, NONE, c, FALSE))}
    /\ UNCHANGED <<pool, dbt, launched, inflight, handoff, alloc, sharedKey>>

\* @type: ($req) => Set(Str);
StampGroups(r) == r.sg

(* The executor applies r: it removes the entries of a release, a detach   *)
(* or a lend, marks the entry of a commit or a crossing read-only, and     *)
(* attaches a copy that is given up to no further batch. Then it stamps r with the last batch it   *)
(* launched. A give-up for a copy whose own `Finish` it has returned is    *)
(* discarded.                                                              *)
\* @type: (Str, $req) => Bool;
ExecStamp(g, r) ==
    /\ r \in requests
    /\ g \in StampGroups(r) \ r.by
    /\ IF r.kind = "finish"
       THEN /\ dbt' = dbt
            /\ IF \E c \in copies : c.id = r.c /\ c.done
               THEN /\ requests' = requests \ {r}
                    /\ copies' = copies
               ELSE /\ copies' = {IF c.id = r.c THEN [c EXCEPT !.stopped = TRUE] ELSE c : c \in copies}
                    /\ requests' = (requests \ {r}) \cup
                                     {[r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]}
       ELSE \* Hazard H8: the executor's rows are never cleared.
            /\ dbt' = IF "H8" \in Hazards THEN dbt ELSE [dbt EXCEPT ![g][r.o] =
                        [p \in Rows |->
                           CASE r.kind = "release" /\ p \in r.ps -> NoEntry
                             [] r.kind \in {"detach", "lend"} -> NoEntry
                             [] r.kind \in {"commit", "replicate"} /\ p = r.p ->
                                  [u |-> dbt[g][r.o][p].u, w |-> FALSE]
                             [] OTHER -> dbt[g][r.o][p]]]
            /\ requests' = (requests \ {r}) \cup
                             {[r EXCEPT !.after[g] = launched[g], !.by = @ \cup {g}]}
            /\ copies' = copies
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, ncopy, tasks, trial, member, valid, vis, launched,
                   inflight, handoff, alloc, sharedKey>>

(* A2: a request is submitted once every such group has stamped it.        *)
\* @type: ($req) => Bool;
Submittable(r) == StampGroups(r) \subseteq r.by

(* The completions the control plane still hands on once r is taken: those *)
(* of requests submitted before r that fill what r takes away are dropped. *)
\* @type: ($req) => Set($hand);
Kept(r) == {h \in handoff : ~Names(r, h)}

(* A1: an executor writes only the runs a completion gave it, at the        *)
(* position the request named, and is handed a completion only before any  *)
(* stamped request that names its entry is handed to an executor.          *)
\* @type: ($hand) => Bool;
ExecMap(h) ==
    /\ h \in handoff
    /\ ~\E r \in requests : Names(r, h)
    /\ handoff' = handoff \ {h}
    /\ dbt' = [dbt EXCEPT ![h.g][h.o][h.p] = [u |-> h.u, w |-> h.w]]
    /\ UNCHANGED <<pool, launched, inflight, requests, alloc, sharedKey>>

(* The scheduler drops a completion instead of handing it on.              *)
\* @type: ($hand) => Bool;
DropCompletion(h) ==
    /\ h \in handoff
    /\ handoff' = handoff \ {h}
    /\ UNCHANGED <<pool, dbt, launched, inflight, requests, alloc, sharedKey>>

(* A4: a batch reads the entries of its group's table and writes the        *)
(* writable ones; the batch that addresses every entry stands for all. The *)
(* copies of the group that have not started run with it, each reading its *)
(* source and writing its destination, which nothing else writes.          *)
Launch(g) ==
    /\ GroupEpoch[g] \notin lost
    /\ launched[g] < MaxBatch
    /\ LET rows == {r \in Owners \X Rows : dbt[g][r[1]][r[2]].u # NONE}
           start == {c \in copies : c.g = g /\ c.seq = 0 /\ ~c.stopped}
       IN /\ rows # {} \/ start # {}
          /\ inflight' = inflight \cup
               {[g |-> g, seq |-> launched[g] + 1,
                 reads |-> {<<r[1], dbt[g][r[1]][r[2]].u>> : r \in rows},
                 writes |-> {<<r[1], dbt[g][r[1]][r[2]].u>> :
                               r \in {x \in rows : dbt[g][x[1]][x[2]].w}},
                 cr |-> {c.read : c \in start},
                 cw |-> {c.write : c \in start}]}
          /\ copies' = {IF c \in start THEN [c EXCEPT !.seq = launched[g] + 1] ELSE c : c \in copies}
    /\ launched' = [launched EXCEPT ![g] = @ + 1]
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, ncopy, tasks, trial, member, valid, vis, dbt,
                   handoff, requests, alloc, sharedKey>>

(* A batch ends after any delay.                                           *)
\* @type: ($batch) => Bool;
EndBatch(b) ==
    /\ b \in inflight
    /\ inflight' = inflight \ {b}
    /\ UNCHANGED <<pool, dbt, launched, handoff, requests, alloc, sharedKey>>

(* The executor returns the `Finish` of a copy it started, with its stamp. *)
\* @type: ($copy, Bool) => Bool;
ExecFinish(c, ok) ==
    /\ c \in copies
    /\ c.seq > 0 /\ ~c.done /\ ~c.stopped
    /\ copies' = (copies \ {c}) \cup {[c EXCEPT !.done = TRUE]}
    /\ requests' = requests \cup
         {[Request("finish", GroupEpoch[c.g], NONE, {}, NONE, NONE, c.id, ok)
             EXCEPT !.after[c.g] = launched[c.g], !.by = {c.g}, !.sg = {c.g}]}
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, ncopy, tasks, trial, member, valid, vis, dbt,
                   launched, inflight, handoff, alloc, sharedKey>>

-----------------------------------------------------------------------------
(* The buffer pool takes a stamped request.                                *)

(* R3: what a stamped request takes away is released when `completed` of   *)
(* every stamping group has reached its stamp.                             *)
\* @type: (Set(Str), Str -> Int, Str -> (Str -> {k: Str, u: Str}), Str -> Str, Set($task), Set($copy)) => Bool;
ReleaseUnits(units, after, tbl, slt, tsk, cps) ==
    /\ table' = tbl
    /\ oslot' = slt
    /\ IF On("R3") /\ ~Reached(after) /\ units # {}
       THEN /\ deferred' = deferred \cup
                 {[kind |-> "release", units |-> units, after |-> after,
                   o |-> NONE, p |-> NONE, k |-> NONE, c |-> 0, ok |-> FALSE,
                   g |-> NONE, to |-> NONE]}
            /\ UNCHANGED <<free, alloc, sharedKey>>
       ELSE /\ DropWith(units, tbl, slt, cache, hcache, deferred, cps, tsk)
            /\ UNCHANGED deferred

\* @type: ($req) => Bool;
TakeRelease(r) ==
    /\ r \in requests /\ r.kind = "release" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ IF On("R1") /\ ~(/\ ostate[r.o] = "live"
                        /\ OwnSession(r.o, r.e)
                        /\ ~Moving(r.o)
                        /\ \A p \in r.ps : table[r.o][p] # Empty)
       THEN UNCHANGED <<pool, alloc, sharedKey>>
       ELSE /\ ReleaseUnits({table[r.o][p].u : p \in r.ps} \ {NONE}, r.after,
                            [table EXCEPT ![r.o] =
                               [p \in Positions |-> IF p \in r.ps THEN Empty ELSE table[r.o][p]]],
                            oslot, tasks, copies)
            /\ UNCHANGED <<ostate, ogroup, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis>>
    /\ handoff' = Kept(r)
    /\ UNCHANGED <<dbt, launched, inflight>>

\* @type: ($req) => Bool;
TakeDetach(r) ==
    /\ r \in requests /\ r.kind = "detach" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ IF On("R1") /\ ~(ostate[r.o] = "live" /\ OwnSession(r.o, r.e))
       THEN UNCHANGED <<pool, alloc, sharedKey>>
       ELSE \* R9: a block a task holds is released only on the task's
            \* completion. Without the rule the detach releases what the
            \* owner's task holds, the blocks its import writes included, which
            \* is the hazard H1 of the system as built. Hazard H5: the detach also
            \* lets go of what the owner's copies hold while they run. The
            \* owner's lend, which holds nothing, ends with it.
            LET mine == {t \in tasks : t.kind \in {"import", "replicate"} /\ t.o = r.o /\ t.held}
                keeps == On("R9") /\ "H1" \notin Hazards
                tsk == {IF t \in mine /\ ~keeps THEN [t EXCEPT !.held = FALSE] ELSE t :
                          t \in {x \in tasks : ~(x.kind = "lend" /\ x.o = r.o)}}
                extra == IF keeps THEN {} ELSE UNION {t.units : t \in mine}
                cps == IF "H5" \in Hazards THEN {c \in copies : c.o # r.o} ELSE copies
                let == UNION {{c.read, c.write} : c \in copies \ cps}
                \* The host blocks a swap gave the owner's lend.
                lent == UNION {t.units : t \in {x \in tasks : x.kind = "lend" /\ x.o = r.o}}
            IN /\ tasks' = tsk
               /\ copies' = cps
               /\ ReleaseUnits(({table[r.o][p].u : p \in Positions} \cup {oslot[r.o]} \cup extra
                                   \cup let \cup lent) \ {NONE},
                               r.after,
                               [table EXCEPT ![r.o] = [p \in Positions |-> Empty]],
                               [oslot EXCEPT ![r.o] = NONE],
                               tsk, cps)
               /\ ostate' = [ostate EXCEPT ![r.o] = IF @ = "live" THEN "gone" ELSE @]
               /\ UNCHANGED <<ogroup, cache, hcache, ncopy, valid, vis, trial, member>>
    /\ handoff' = Kept(r)
    /\ UNCHANGED <<dbt, launched, inflight>>

(* R6: a commit waits for its stamps holding the block it was taken for.   *)
(* Without the rule it holds nothing and names the position alone.         *)
\* @type: ($req) => Bool;
TakeCommit(r) ==
    /\ r \in requests /\ r.kind = "commit" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ IF ~(/\ ostate[r.o] = "live"
            /\ table[r.o][r.p].k = "private"
            /\ On("R1") => /\ OwnSession(r.o, r.e)
                           /\ ~Moving(r.o)
                           /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = r.o /\ d.p = r.p)
       THEN UNCHANGED deferred
       ELSE deferred' = deferred \cup
              {[kind |-> "commit",
                units |-> IF On("R6") THEN {table[r.o][r.p].u} ELSE {},
                after |-> r.after,
                o |-> r.o, p |-> r.p, k |-> r.k, c |-> 0, ok |-> FALSE,
                \* The group whose executor wrote the block: where it is valid.
                g |-> ogroup[r.o], to |-> NONE]}
    /\ handoff' = Kept(r)
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis, dbt, launched,
                   inflight, alloc, sharedKey>>

(* One `Finish` ends a copy: R1 refuses one that names no copy in flight,  *)
(* a copy of another session, or a copy whose `Finish` already waits.      *)
\* @type: ($req) => Bool;
TakeFinish(r) ==
    /\ r \in requests /\ r.kind = "finish" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ IF ~(/\ \E c \in copies : c.id = r.c /\ (On("R1") => GroupEpoch[c.g] = r.e)
            /\ On("R1") => ~\E d \in deferred : d.kind = "finish" /\ d.c = r.c)
       THEN UNCHANGED deferred
       ELSE deferred' = deferred \cup
              {[kind |-> "finish", units |-> {}, after |-> r.after,
                o |-> NONE, p |-> NONE, k |-> NONE, c |-> r.c, ok |-> r.ok,
                g |-> NONE, to |-> NONE]}
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis, dbt, launched,
                   inflight, handoff, alloc, sharedKey>>

(* A lend waits for its stamps: until then the owner's group's batches    *)
(* may still write the owner's blocks. R1: an owner that does not move,    *)
(* that no copy writes for and whose crossing neither waits nor runs.      *)
\* @type: ($req) => Bool;
TakeLend(r) ==
    /\ r \in requests /\ r.kind = "lend" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ IF ~(/\ ostate[r.o] = "live"
            /\ On("R1") => /\ OwnSession(r.o, r.e)
                           /\ ~Moving(r.o)
                           /\ ~Replicating(r.o)
                           /\ ~\E c \in copies : c.o = r.o)
       THEN UNCHANGED deferred
       ELSE deferred' = deferred \cup
              {[kind |-> "lend", units |-> {}, after |-> r.after,
                o |-> r.o, p |-> NONE, k |-> NONE, c |-> 0, ok |-> FALSE,
                g |-> NONE, to |-> NONE]}
    /\ handoff' = Kept(r)
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis,
                   dbt, launched, inflight, alloc, sharedKey>>

-----------------------------------------------------------------------------
(* Deferred work comes due.                                                *)

\* @type: ($def) => Bool;
ReleaseDue(d) ==
    /\ d \in deferred /\ d.kind = "release"
    /\ Reached(d.after)
    /\ deferred' = deferred \ {d}
    /\ Drop(d.units, table, oslot, cache, hcache, deferred', copies)
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis, plane>>

\* @type: ($def) => Bool;
CommitDue(d) ==
    /\ d \in deferred /\ d.kind = "commit"
    \* Hazard H10: a block is read as shared while its writer still appends.
    /\ (On("R3") /\ "H10" \notin Hazards) => Reached(d.after)
    /\ deferred' = deferred \ {d}
    /\ LET \* The block the commit shares: the one it holds, or without R6
           \* whatever private block its position holds when it comes due.
           u == IF On("R6") THEN CHOOSE x \in d.units : TRUE
                ELSE IF table[d.o][d.p].k = "private" THEN table[d.o][d.p].u ELSE NONE
       IN IF u = NONE
          THEN UNCHANGED <<free, table, cache, valid, vis, alloc, sharedKey>>
          ELSE IF On("R4") /\ cache[d.k] # NONE
          \* R4: a key that is cached keeps its block; this one stays private.
          THEN /\ Drop(d.units, table, oslot, cache, hcache, deferred', copies)
               /\ UNCHANGED <<table, cache, valid, vis>>
          ELSE /\ cache' = [cache EXCEPT ![d.k] = u]
               /\ valid' = valid
               \* A block an epoch on trial commits is visible to that epoch alone.
               /\ vis' = [vis EXCEPT ![d.k].d = MadeBy(OwnerEpoch[d.o])]
               /\ table' = [table EXCEPT ![d.o][d.p] = IF @ = Private(u) THEN Shared(u) ELSE @]
               /\ free' = free
               /\ alloc' = [alloc EXCEPT ![u] = "shared"]
               /\ sharedKey' = [sharedKey EXCEPT ![u] = IF @ = NONE THEN d.k ELSE @]
    /\ UNCHANGED <<ostate, ogroup, oslot, hcache, copies, ncopy, tasks, trial, member, plane>>

(* The end of a copy takes effect (R3: once `completed` of its group has   *)
(* reached the stamp of its `Finish`, so the copy has ended).              *)
\* @type: ($def) => Bool;
FinishDue(d) ==
    /\ d \in deferred /\ d.kind = "finish"
    \* Hazard H3: the end of a failed copy takes effect without waiting.
    /\ (On("R3") /\ ~("H3" \in Hazards /\ ~d.ok)) => Reached(d.after)
    /\ deferred' = deferred \ {d}
    /\ \E c \in copies :
         /\ c.id = d.c
         /\ copies' = copies \ {c}
         \* Only a swap copy that lands changes the tasks: its lend holds the host block.
         /\ ~(d.ok /\ c.kind = "swap") => UNCHANGED tasks
         \* A copy an epoch on trial made is visible to that epoch alone.
         /\ vis' = IF d.ok /\ c.kind = "load" /\ ~c.fill /\ ~(On("R4") /\ cache[c.k] # NONE)
                   THEN [vis EXCEPT ![c.k].d = MadeBy(GroupEpoch[c.g])]
                   ELSE IF /\ d.ok /\ c.kind \in {"store", "save"}
                           /\ ~(On("R4") /\ hcache[c.k] # NONE)
                   THEN [vis EXCEPT ![c.k].h = MadeBy(GroupEpoch[c.g])]
                   ELSE vis
         /\ LET target == c.o # NONE /\ ostate[c.o] = "live" /\ table[c.o][c.p] = Empty
            IN CASE ~d.ok ->
                      \* Nothing was copied: the destination retires.
                      /\ Drop({c.read, c.write}, table, oslot, cache, hcache, deferred', copies')
                      /\ UNCHANGED <<table, cache, hcache, valid, dbt, handoff>>
                 [] d.ok /\ c.kind = "clone" ->
                      \* The owner holds a private block with the cached content.
                      IF target
                      THEN /\ table' = [table EXCEPT ![c.o][c.p] = Private(c.write)]
                           /\ valid' = [valid EXCEPT ![c.write] = {LiesIn(c.write, c.g)}]
                           /\ Give([g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write, w |-> TRUE])
                           /\ Drop({c.read}, table', oslot, cache, hcache, deferred', copies')
                           /\ UNCHANGED <<cache, hcache>>
                      ELSE /\ Drop({c.read, c.write}, table, oslot, cache, hcache, deferred', copies')
                           /\ UNCHANGED <<table, cache, hcache, valid, dbt, handoff>>
                 [] d.ok /\ c.kind = "load" /\ c.fill ->
                      \* The group's memory of the shared block holds its content.
                      /\ valid' = [valid EXCEPT ![c.write] = @ \cup {LiesIn(c.write, c.g)}]
                      /\ IF target
                         THEN /\ table' = [table EXCEPT ![c.o][c.p] = Shared(c.write)]
                              /\ Give([g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write, w |-> FALSE])
                         ELSE UNCHANGED <<table, dbt, handoff>>
                      /\ UNCHANGED <<free, cache, hcache, alloc, sharedKey>>
                 [] d.ok /\ c.kind = "load" /\ ~c.fill ->
                      IF On("R4") /\ cache[c.k] # NONE
                      \* R4: the key gained a device block meanwhile; this block
                      \* stays private to the owner, which only reads it.
                      THEN /\ IF target
                              THEN /\ table' = [table EXCEPT ![c.o][c.p] = Private(c.write)]
                                   /\ Give([g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write,
                                            w |-> FALSE])
                                   /\ Drop({c.read}, table', oslot, cache, hcache, deferred',
                                           copies')
                              ELSE /\ Drop({c.read, c.write}, table, oslot, cache, hcache,
                                           deferred', copies')
                                   /\ UNCHANGED <<table, dbt, handoff>>
                           /\ valid' = [valid EXCEPT ![c.write] = {LiesIn(c.write, c.g)}]
                           /\ UNCHANGED <<cache, hcache>>
                      \* The block is shared on the device and pinned for the owner.
                      ELSE /\ cache' = [cache EXCEPT ![c.k] = c.write]
                           /\ valid' = [valid EXCEPT ![c.write] = {LiesIn(c.write, c.g)}]
                           /\ IF target
                              THEN /\ table' = [table EXCEPT ![c.o][c.p] = Shared(c.write)]
                                   /\ Give([g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write,
                                            w |-> FALSE])
                              ELSE UNCHANGED <<table, dbt, handoff>>
                           /\ free' = free
                           /\ alloc' = [alloc EXCEPT ![c.write] = "shared"]
                           /\ sharedKey' = [sharedKey EXCEPT ![c.write] = c.k]
                           /\ UNCHANGED hcache
                 [] d.ok /\ c.kind = "swap" ->
                      \* A swap copy ends. Copied, with the owner's lend standing and
                      \* the position still naming the block the copy read: the
                      \* position's block is the host block from now on, held by the
                      \* lend by position, valid on the host parts the copy wrote, and
                      \* the device block goes with the reference the entry held. The
                      \* owner's executor is handed nothing: its table lost the owner
                      \* when the lend was stamped, and no step reads a host block.
                      \* Hazard H17: the executor is handed the host block.
                      IF ostate[c.o] = "live" /\ Standing(c.o) /\ table[c.o][c.p].u = c.read
                      THEN LET tbl == [table EXCEPT ![c.o][c.p] = Empty]
                               tsk == {IF t.kind = "lend" /\ t.o = c.o
                                       THEN [t EXCEPT !.units = @ \cup {c.write},
                                                      !.places = @ \cup {<<c.p, c.write>>}]
                                       ELSE t : t \in tasks}
                           IN /\ table' = tbl
                              /\ tasks' = tsk
                              /\ valid' = [valid EXCEPT ![c.write] = GroupParts[c.g]]
                              /\ DropWith({c.read}, tbl, oslot, cache, hcache, deferred', copies', tsk)
                              /\ IF "H17" \in Hazards
                                 THEN Give([g |-> c.g, o |-> c.o, p |-> c.p, u |-> c.write,
                                            w |-> FALSE])
                                 ELSE UNCHANGED <<dbt, handoff>>
                              /\ UNCHANGED <<cache, hcache>>
                      \* The lend ended meanwhile: both blocks retire. (A failed swap
                      \* copy is `~d.ok`'s: the position keeps its device block.)
                      ELSE /\ Drop({c.read, c.write}, table, oslot, cache, hcache, deferred', copies')
                           /\ UNCHANGED <<table, tasks, cache, hcache, valid, dbt, handoff>>
                 [] d.ok /\ c.kind = "restore" ->
                      \* The slot holds the stored trajectory.
                      /\ Drop({c.read, c.write}, table, oslot, cache, hcache, deferred', copies')
                      /\ UNCHANGED <<table, cache, hcache, valid, dbt, handoff>>
                 [] d.ok /\ c.kind = "store" /\ c.fill ->
                      \* The host parts the copy filled hold the block's content.
                      /\ valid' = [valid EXCEPT ![c.write] = @ \cup c.parts]
                      /\ Drop({c.read}, table, oslot, cache, hcache, deferred', copies')
                      /\ UNCHANGED <<table, cache, hcache, dbt, handoff>>
                 [] d.ok /\ c.kind \in {"store", "save"} /\ ~c.fill ->
                      IF On("R4") /\ hcache[c.k] # NONE
                      THEN /\ Drop({c.read, c.write}, table, oslot, cache, hcache, deferred', copies')
                           /\ UNCHANGED <<table, cache, hcache, valid, dbt, handoff>>
                      ELSE /\ hcache' = [hcache EXCEPT ![c.k] = c.write]
                           /\ valid' = [valid EXCEPT ![c.write] = GroupParts[c.g]]
                           \* The copy lets go of what it read: the cached device
                           \* block, or the slot of an owner that may be gone.
                           /\ LET gone == ReclaimedWith({c.read}, table, oslot, cache, hcache',
                                                        deferred', copies', tasks)
                              IN /\ free' = free \cup gone
                                 /\ alloc' = [Reset(alloc, gone) EXCEPT ![c.write] = "shared"]
                                 /\ sharedKey' = [Reset(sharedKey, gone) EXCEPT ![c.write] = c.k]
                           /\ UNCHANGED <<table, cache, dbt, handoff>>
    /\ UNCHANGED <<ostate, ogroup, oslot, ncopy, trial, member, launched, inflight, requests>>

(* The lend takes effect (R3: once `completed` of every stamping group     *)
(* reached its stamp, so no batch writes the owner's blocks any more): it   *)
(* stands, and an import may read the owner's blocks until it ends. An      *)
(* owner detached meanwhile is lent no more.                                *)
\* @type: ($def) => Bool;
LendDue(d) ==
    /\ d \in deferred /\ d.kind = "lend"
    /\ On("R3") => Reached(d.after)
    /\ deferred' = deferred \ {d}
    /\ IF ostate[d.o] = "live"
       THEN tasks' = tasks \cup {[Task("lend", NONE, NONE) EXCEPT !.o = d.o]}
       ELSE UNCHANGED tasks
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, valid, vis, trial,
                   member, plane, alloc, sharedKey>>

(* A lend ends: its importer returns it, or its lease passes. The owner is *)
(* released as a `Detach` releases it, every stamp being reached: what     *)
(* nothing else holds is reclaimed at once, and an import's task or a      *)
(* borrow keeps what it reads (R2). The host blocks a swap gave the lend   *)
(* go with it.                                                             *)
\* @type: ($task) => Bool;
GiveBack(t) ==
    /\ t \in tasks /\ t.kind = "lend"
    /\ LET o == t.o
           tsk == tasks \ {t}
           tbl == [table EXCEPT ![o] = [p \in Positions |-> Empty]]
           slt == [oslot EXCEPT ![o] = NONE]
       IN /\ tasks' = tsk
          /\ table' = tbl
          /\ oslot' = slt
          /\ ostate' = [ostate EXCEPT ![o] = "gone"]
          /\ DropWith(({table[o][p].u : p \in Positions} \cup {oslot[o]} \cup t.units) \ {NONE},
                      tbl, slt, cache, hcache, deferred, copies, tsk)
    /\ UNCHANGED <<ogroup, cache, hcache, deferred, copies, ncopy, valid, vis, trial, member, plane>>

(* Another host's Storage Server borrows a lend for its import: it holds   *)
(* the lent owner's blocks under its connection until it returns them, and *)
(* once the connection closed under its revocation (R9).                   *)
Borrow(o) ==
    /\ \E t \in tasks : t.kind = "lend" /\ t.o = o
    /\ tasks' = tasks \cup
         {[Task("borrow", NONE, NONE) EXCEPT !.o = o, !.units = LendUnits(o)]}
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane, alloc, sharedKey>>

(* The borrower returns the borrow on the connection that holds it: its    *)
(* import ended, and what nothing else holds is reclaimed.                 *)
\* @type: ($task) => Bool;
ReleaseBorrow(t) ==
    /\ t \in tasks /\ t.kind = "borrow" /\ ~t.expired
    /\ tasks' = tasks \ {t}
    /\ DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane>>

(* The borrow's connection closes. Its host's Transfer Server reads the    *)
(* lent blocks over a path the connection never carried, so the close is  *)
(* no end of those reads: R9 keeps the blocks, held by the revocation the  *)
(* pool asks for, until `Revoked`. The borrow still reads them meanwhile.  *)
(* Without the rule, or with hazard H15 (the lender frees the lent blocks  *)
(* when the borrower's connection closes), they are let go now.            *)
\* @type: ($task) => Bool;
BorrowerGone(t) ==
    /\ t \in tasks /\ t.kind = "borrow" /\ ~t.expired /\ t.to = NONE
    /\ LET after == [t EXCEPT !.expired = TRUE, !.held = On("R9") /\ "H15" \notin Hazards]
       IN /\ tasks' = (tasks \ {t}) \cup {after}
          /\ IF after.held
             THEN UNCHANGED <<free, alloc, sharedKey>>
             ELSE DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane>>

(* The backend answers the revocation of a closed connection's borrow:     *)
(* every exposure that reached its blocks is deregistered and every task   *)
(* that copied them ended, so nothing reads them any more, and what        *)
(* nothing else holds is reclaimed.                                        *)
\* @type: ($task) => Bool;
Revoked(t) ==
    /\ t \in tasks /\ t.kind = "borrow" /\ t.expired
    /\ tasks' = tasks \ {t}
    /\ IF t.held
       THEN DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
       ELSE UNCHANGED <<free, alloc, sharedKey>>
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane>>

(* `Import`: the blocks of owner o at the positions ps are new private     *)
(* blocks that a task of the Transfer Server writes from the blocks of the *)
(* lend of owner l that hold the same request positions (`LentAt`: the    *)
(* block at the same position when both layouts' blocks cover as many     *)
(* positions, else half of one or several), a lend of this pool whose      *)
(* blocks the task holds (R9), or with l = NONE from a lend of another     *)
(* host's pool, which that pool's server lends (`Borrow` there). A lend of *)
(* this pool must stand and hold every position read, or the import fails  *)
(* at once.                                                                *)
(* R1: the positions are free and the owner takes no other request until   *)
(* the task ends. All or none of the blocks are taken, each a free unit of *)
(* the owner's region or, once the region has none free, an evictable one, *)
(* which leaves the cache. A position a swap moved to host memory is read  *)
(* from the host block its lend holds for it, and an import of a lend      *)
(* whose swap runs is refused (`Cause::Copy`). An import of no position    *)
(* from a lend of this pool is `ImportReturn`.                             *)
Import(o, ps, l) ==
    /\ Handoffs
    /\ ostate[o] = "live"
    /\ On("R1") => /\ ~Moving(o)
                   /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
    /\ l # NONE => /\ ps # {}
                   /\ \E t \in tasks : /\ t.kind = "lend" /\ t.o = l
                                       /\ \A p \in ps : /\ LentAt(o, l, p) # {}
                                                       /\ \A q \in LentAt(o, l, p) :
                                                            table[l][q] # Empty \/ HostAt(t, q)
                   /\ ~Swapping(l)
    /\ \E w \in [ps -> RegionUnits(o)] :
         LET lend == CHOOSE t \in tasks : t.kind = "lend" /\ t.o = l
             source(q) == IF table[l][q] # Empty THEN table[l][q].u ELSE HostBlock(lend, q)
             taken == {w[p] : p \in ps}
             reads == IF l = NONE THEN {}
                      ELSE {source(q) : q \in UNION {LentAt(o, l, p) : p \in ps}}
         IN /\ \A p, q \in ps : p # q => w[p] # w[q]
            /\ taken \subseteq free
            /\ cache' = cache
            /\ free' = free \ taken
            /\ alloc' = [u \in AllUnits |-> IF u \in taken THEN o ELSE alloc[u]]
            /\ sharedKey' = [u \in AllUnits |-> IF u \in taken THEN NONE ELSE sharedKey[u]]
            /\ tasks' = tasks \cup
                 {[Task("import", NONE, NONE)
                     EXCEPT !.o = o, !.units = reads \cup taken, !.writes = taken,
                            !.places = {<<p, w[p]>> : p \in ps}]}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, trial, member, valid,
                   vis, plane>>

(* A zero-copy return: an import of no position from the lend of owner l  *)
(* of this pool. Every position was mounted already (by a follower or by a *)
(* `Take`), so nothing is copied and the import completes at once; the     *)
(* lend ends as its importer's return ends it (`GiveBack`), or, once it    *)
(* was transferred, the transfer ends and its borrow lets the blocks go    *)
(* (`ReleaseBorrow`). R1: the importing owner does not move; an import of  *)
(* a lend whose swap runs is refused (`Cause::Copy`).                       *)
ImportReturn(o, l) ==
    /\ Handoffs
    /\ ostate[o] = "live"
    /\ On("R1") => ~Moving(o)
    /\ ~Swapping(l)
    /\ \/ \E t \in tasks : t.kind = "lend" /\ t.o = l /\ GiveBack(t)
       \/ /\ ~Standing(l)
          /\ \E b \in tasks : b.kind = "borrow" /\ b.o = l /\ b.to # NONE /\ ReleaseBorrow(b)

(* Streaming follow (`Request::Import { follow: true }`): reads only       *)
(* committed (`shared`) blocks of running (non-moving) owner l (or remote  *)
(* l = NONE) into free positions ps of owner o, each from every committed  *)
(* block of l that holds its request positions (`LentAt`); a position some *)
(* of whose lent blocks are not committed waits. Uses the same `import`    *)
(* task lifecycle (`ImportEnd`, `ImportLost`, `LostEnd`), holding its      *)
(* source and destination units until `ImportEnd` (R9) and leaving zero    *)
(* block references once ended or cancelled.                               *)
Follow(o, ps, l) ==
    /\ Handoffs
    /\ ps # {}
    /\ ostate[o] = "live"
    /\ On("R1") => /\ ~Moving(o)
                   /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
    /\ l # NONE => /\ ostate[l] = "live"
                   /\ ~Moving(l)
                   /\ \A p \in ps : /\ LentAt(o, l, p) # {}
                                   /\ \A q \in LentAt(o, l, p) :
                                        table[l][q] # Empty /\ table[l][q].k = "shared"
    /\ \E w \in [ps -> RegionUnits(o)] :
         LET taken == {w[p] : p \in ps}
             reads == IF l = NONE THEN {}
                      ELSE {table[l][q].u : q \in UNION {LentAt(o, l, p) : p \in ps}}
         IN /\ \A p, q \in ps : p # q => w[p] # w[q]
            /\ taken \subseteq free
            /\ cache' = cache
            /\ free' = free \ taken
            /\ alloc' = [u \in AllUnits |-> IF u \in taken THEN o ELSE alloc[u]]
            /\ sharedKey' = [u \in AllUnits |-> IF u \in taken THEN NONE ELSE sharedKey[u]]
            /\ tasks' = tasks \cup
                 {[Task("import", NONE, NONE)
                     EXCEPT !.o = o, !.units = reads \cup taken, !.writes = taken,
                            !.places = {<<p, w[p]>> : p \in ps}]}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, trial, member, valid,
                   vis, plane>>

(* A5: the import's task ends after it stopped touching its blocks. When   *)
(* it copied every page and the owner is still there, the new blocks enter *)
(* the owner's table, private and valid where they lie for its group, and *)
(* the group's executor is handed them (`Imported`); otherwise they        *)
(* retire. Either way the task lets go of what it read.                    *)
\* @type: ($task, Bool) => Bool;
ImportEnd(t, ok) ==
    /\ t \in tasks /\ t.kind = "import"
    /\ tasks' = tasks \ {t}
    /\ IF ok /\ ostate[t.o] = "live"
       THEN LET at(p) == CHOOSE x \in t.places : x[1] = p
                tbl == [table EXCEPT ![t.o] =
                          [p \in Positions |->
                             IF \E x \in t.places : x[1] = p THEN Private(at(p)[2])
                             ELSE table[t.o][p]]]
            IN /\ table' = tbl
               /\ valid' = [u \in DOMAIN valid |->
                              IF u \in t.writes THEN {LiesIn(u, ogroup[t.o])} ELSE valid[u]]
               /\ DropWith(t.units, tbl, oslot, cache, hcache, deferred, copies, tasks')
               \* A1: an entry a stamped request under way names is not handed on.
               /\ GiveAll({[g |-> ogroup[t.o], o |-> t.o, p |-> x[1], u |-> x[2], w |-> TRUE] :
                              x \in t.places})
       ELSE \* Failed, or the owner was detached meanwhile: its blocks retire.
            /\ DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
            /\ UNCHANGED <<table, valid, dbt, handoff>>
    /\ UNCHANGED <<ostate, ogroup, oslot, cache, hcache, deferred, copies, ncopy, vis, trial, member,
                   launched, inflight, requests>>

(* `Lost`: the executor of the import `t` was lost before it reported the *)
(* task's end (the connection to the host whose Transfer Server copies it  *)
(* failed, or that Transfer Server did not see its copies end), which may  *)
(* still write the import's blocks and read the lent ones. The import      *)
(* fails now: its owner takes requests again and the blocks it wrote never *)
(* enter its table. R9 keeps every block it reads and writes until its end *)
(* is reported (`LostEnd`), which may never come; without the rule, or     *)
(* with hazard H16 (a lost import is ended at once), they are let go now.  *)
(* A lost task of the tiers is `Deadline`'s, and a lost crossing changes   *)
(* nothing the model states until its end.                                 *)
\* @type: ($task) => Bool;
ImportLost(t) ==
    /\ t \in tasks /\ t.kind = "import"
    /\ LET after == [t EXCEPT !.kind = "lost", !.held = On("R9") /\ "H16" \notin Hazards]
       IN /\ tasks' = (tasks \ {t}) \cup {after}
          /\ IF after.held
             THEN UNCHANGED <<free, alloc, sharedKey>>
             ELSE DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane>>

(* A5: the end of a lost import is reported after all (its host reported   *)
(* it, or the process that ran it exited): what it held is let go, and its *)
(* blocks retire.                                                          *)
\* @type: ($task) => Bool;
LostEnd(t) ==
    /\ t \in tasks /\ t.kind = "lost"
    /\ tasks' = tasks \ {t}
    /\ IF t.held
       THEN DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
       ELSE UNCHANGED <<free, alloc, sharedKey>>
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane>>

(* `SwapOut`: every position of the standing lend of owner o whose block   *)
(* lies on the device moves to host memory, the owner and its table kept.   *)
(* Refused while something reads the lend or a swap of it runs            *)
(* (`Cause::Copy`). All or none of the host blocks are taken, each a free  *)
(* host unit allocated to the owner, and the pool answers with one worker  *)
(* copy per position, of the owner's group, reading the position's device  *)
(* block and writing its host block; each lands by its `Finish`            *)
(* (`FinishDue`). The copies take the next numbers, one each (`id` maps    *)
(* the positions onto ncopy + 1 .. n). A group that copies with no host    *)
(* parts is refused (`Cause::Class`). The pool's session deduplication of  *)
(* shared host copies (one host copy per shared device block and session)  *)
(* is not stated: here each position takes a host block of its own.        *)
SwapOut(o) ==
    /\ Handoffs
    /\ Standing(o)
    /\ ~LendRead(o)
    /\ ~Swapping(o)
    /\ GroupParts[ogroup[o]] # {}
    /\ LET ps == {p \in Positions : table[o][p] # Empty}
       IN /\ ps # {}
          /\ \E n \in (ncopy + 1) .. MaxCopies :
             \E w \in [ps -> HostUnits], id \in [ps -> (ncopy + 1) .. n] :
               LET taken == {w[p] : p \in ps}
               IN /\ \A p, q \in ps : p # q => w[p] # w[q] /\ id[p] # id[q]
                  /\ \A i \in (ncopy + 1) .. n : \E p \in ps : id[p] = i
                  /\ taken \subseteq free
                  /\ free' = free \ taken
                  /\ alloc' = [u \in AllUnits |-> IF u \in taken THEN o ELSE alloc[u]]
                  /\ sharedKey' = [u \in AllUnits |-> IF u \in taken THEN NONE ELSE sharedKey[u]]
                  /\ copies' = copies \cup
                       {[Copy("swap", o, p, NONE, ogroup[o], table[o][p].u, w[p]) EXCEPT !.id = id[p]] :
                          p \in ps}
                  /\ ncopy' = n
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, tasks, trial, member, valid,
                   vis, plane>>

(* The transfer of a lend: the standing lend of owner o lies wholly in host *)
(* memory and nothing reads it. A borrow holds its host blocks for the      *)
(* session of epoch e that imports them, with their positions (`places`)   *)
(* and that session (`to`); then the lend ends as an importer's return     *)
(* ends it (`GiveBack`), and the old epoch is answered `Returned`, so it    *)
(* may end and retire as usual. An import of epoch e that names o reads     *)
(* the blocks from the borrow (`TransferImport`); the borrow is released   *)
(* when its importer returns it (`ReleaseBorrow`) or when e's session      *)
(* ends (`Lose`). Hazard H18: the old lend keeps the blocks as well.       *)
(* Hazard H19: no transfer, so a lend in host memory stands until an       *)
(* import reads it.                                                        *)
Transfer(o, e) ==
    /\ Handoffs
    /\ "H19" \notin Hazards
    /\ OnHost(o)
    /\ ~LendRead(o)
    /\ ~Transferred(o)
    /\ e \in Epochs \ lost
    /\ e # OwnerEpoch[o]
    /\ LET t == CHOOSE x \in tasks : x.kind = "lend" /\ x.o = o
           b == [Task("borrow", NONE, NONE)
                   EXCEPT !.o = o, !.to = e, !.units = t.units, !.places = t.places]
           \* Hazard H18: the old session's lend keeps its record of the blocks.
           tsk == IF "H18" \in Hazards THEN tasks \cup {b} ELSE (tasks \ {t}) \cup {b}
           tbl == [table EXCEPT ![o] = [p \in Positions |-> Empty]]
           slt == [oslot EXCEPT ![o] = NONE]
       IN /\ tasks' = tsk
          /\ table' = tbl
          /\ oslot' = slt
          /\ ostate' = [ostate EXCEPT ![o] = "gone"]
          /\ DropWith(({oslot[o]} \cup t.units) \ {NONE}, tbl, slt, cache, hcache, deferred, copies, tsk)
    /\ UNCHANGED <<ogroup, cache, hcache, deferred, copies, ncopy, valid, vis, trial, member, plane>>

(* An import by the name of a transferred lend's owner l: owner o of the   *)
(* importing session reads, for positions ps, the host blocks the borrow   *)
(* holds at the positions that hold their request positions (`LentAt`),    *)
(* into new private blocks, as `Import` does.                              *)
TransferImport(o, ps, l) ==
    /\ Handoffs
    /\ ps # {}
    /\ ostate[o] = "live"
    /\ On("R1") => /\ ~Moving(o)
                   /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
    /\ \E b \in tasks :
         /\ b.kind = "borrow" /\ b.o = l /\ b.to = OwnerEpoch[o]
         /\ \A p \in ps : LentAt(o, l, p) # {} /\ \A q \in LentAt(o, l, p) : HostAt(b, q)
         /\ \E w \in [ps -> RegionUnits(o)] :
              LET taken == {w[p] : p \in ps}
                  reads == {HostBlock(b, q) : q \in UNION {LentAt(o, l, p) : p \in ps}}
              IN /\ \A p, q \in ps : p # q => w[p] # w[q]
                 /\ taken \subseteq free
                 /\ cache' = cache
                 /\ free' = free \ taken
                 /\ alloc' = [u \in AllUnits |-> IF u \in taken THEN o ELSE alloc[u]]
                 /\ sharedKey' = [u \in AllUnits |-> IF u \in taken THEN NONE ELSE sharedKey[u]]
                 /\ tasks' = tasks \cup
                      {[Task("import", NONE, NONE)
                          EXCEPT !.o = o, !.units = reads \cup taken, !.writes = taken,
                                 !.places = {<<p, w[p]>> : p \in ps}]}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, hcache, deferred, copies, ncopy, trial, member, valid,
                   vis, plane>>

(* `Take`: owner o takes from the standing lend of owner l of its own      *)
(* session the blocks at positions ps, by their places and with no byte    *)
(* copied: the continuation of a lent request reads them in place, so each *)
(* is valid in the memory it lies in for o's group, and o's executor is    *)
(* handed them read-only. The positions are o's from then on and l's no    *)
(* longer. A block a swap moved to host memory is read by no step, and the *)
(* lend's table no longer names it: a take adopts none. The pool takes      *)
(* only committed blocks, which the model does not tell apart from other   *)
(* blocks of a lend no batch writes, and none a commit waits to share; it  *)
(* takes the positions it is asked for whatever their order. A take is not *)
(* refused while an import reads the lend: neither writes what it reads.   *)
(* Hazard H20: a take adopts host blocks too.                              *)
Take(o, l, ps) ==
    /\ Handoffs
    /\ HostUnits # {}
    /\ ps # {}
    /\ o # l
    /\ ostate[o] = "live"
    /\ OwnerEpoch[o] = OwnerEpoch[l]
    /\ On("R1") => /\ ~Moving(o)
                   /\ \A p \in ps : table[o][p] = Empty /\ ~CopyFor(o, p)
    /\ Standing(l)
    /\ ~Swapping(l)
    /\ LET t == CHOOSE x \in tasks : x.kind = "lend" /\ x.o = l
           host == IF "H20" \in Hazards THEN {p \in ps : HostAt(t, p)} ELSE {}
           block(p) == IF p \in host THEN Private(HostBlock(t, p)) ELSE table[l][p]
       IN /\ \A p \in ps \ host :
               /\ table[l][p] # Empty
               /\ LiesIn(table[l][p].u, ogroup[o]) \in valid[table[l][p].u]
               \* A block a commit of the lent owner waits to share is not taken.
               /\ ~\E d \in deferred : d.kind = "commit" /\ d.o = l /\ d.p = p
          /\ table' = [table EXCEPT
                         ![o] = [p \in Positions |-> IF p \in ps THEN block(p) ELSE table[o][p]],
                         ![l] = [p \in Positions |-> IF p \in ps THEN Empty ELSE table[l][p]]]
          /\ tasks' = IF host = {} THEN tasks
                      ELSE (tasks \ {t}) \cup
                             {[t EXCEPT !.units = @ \ {HostBlock(t, p) : p \in host},
                                        !.places = {x \in @ : x[1] \notin host}]}
          /\ alloc' = [u \in AllUnits |->
                         IF \E p \in ps : block(p) = Private(u) THEN o ELSE alloc[u]]
          /\ GiveAll({[g |-> ogroup[o], o |-> o, p |-> p, u |-> block(p).u, w |-> FALSE] : p \in ps})
    /\ UNCHANGED <<free, ostate, ogroup, oslot, cache, hcache, deferred, copies, ncopy, trial, member,
                   valid, vis, launched, inflight, requests, sharedKey>>

(* A crossing (`Replicate`): the block at an owner's position reaches the  *)
(* memory of a group that reads the owner's class. It is taken holding the *)
(* block (R1: an owner that does not move, a group that reads the class;   *)
(* R8: an epoch on trial fills no memory of a block others may use), waits *)
(* for its stamps (R3), runs as a task of the Transfer Server holding the  *)
(* block (R9), and at its end the block is valid in that memory and the    *)
(* reading group's executor is handed the entry (A1). R5: a crossing into  *)
(* memory that holds the block already is answered at once, and the        *)
(* reading group is handed the entry then.                                 *)
\* @type: ($req) => Bool;
TakeReplicate(r) ==
    /\ r \in requests /\ r.kind = "replicate" /\ Submittable(r)
    /\ requests' = requests \ {r}
    /\ LET u == table[r.o][r.p].u
           h == [g |-> r.to, o |-> r.o, p |-> r.p, u |-> u, w |-> FALSE]
       IN IF ~(/\ ostate[r.o] = "live"
               /\ table[r.o][r.p] # Empty
               /\ On("R1") => /\ OwnSession(r.o, r.e)
                              /\ ~Moving(r.o)
                              /\ r.to \in ReadersOf(r.o)
                              /\ GroupEpoch[r.to] = r.e
               /\ (On("R8") /\ table[r.o][r.p].k = "shared") =>
                    vis[sharedKey[u]].d = MadeBy(OwnerEpoch[r.o]))
          THEN /\ handoff' = Kept(r)
               /\ UNCHANGED <<deferred, dbt>>
          ELSE IF On("R5") /\ LiesIn(u, r.to) \in valid[u]
          THEN \* Answered at once: the entry is handed on as by Give, among
               \* the requests that remain under way.
               /\ UNCHANGED deferred
               /\ IF Eager
                  THEN /\ handoff' = Kept(r)
                       /\ dbt' = IF \E x \in requests' : Names(x, h)
                                 THEN dbt
                                 ELSE [dbt EXCEPT ![r.to][r.o][r.p] = [u |-> u, w |-> FALSE]]
                  ELSE /\ handoff' = Kept(r) \cup {h}
                       /\ dbt' = dbt
          ELSE /\ deferred' = deferred \cup
                    {[kind |-> "replicate", units |-> {u}, after |-> r.after,
                      o |-> r.o, p |-> r.p, k |-> NONE, c |-> 0, ok |-> FALSE,
                      g |-> ogroup[r.o], to |-> r.to]}
               /\ handoff' = Kept(r)
               /\ UNCHANGED dbt
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, tasks, trial, member, valid, vis,
                   launched, inflight, alloc, sharedKey>>

(* The crossing comes due when `completed` of every stamping group reached  *)
(* its stamp (R3). Its task starts while the owner still holds the block at *)
(* its position and nothing else fills that memory of it. A block that    *)
(* became valid in that memory meanwhile is not copied (R5): the            *)
(* reading group is handed the entry at once. Otherwise the crossing lets  *)
(* go of the block.                                                        *)
\* @type: ($def) => Bool;
ReplicateDue(d) ==
    /\ d \in deferred /\ d.kind = "replicate"
    /\ On("R3") => Reached(d.after)
    /\ LET u == CHOOSE x \in d.units : TRUE
           held == ostate[d.o] = "live" /\ table[d.o][d.p].u = u
           there == On("R5") /\ LiesIn(u, d.to) \in valid[u]
       IN /\ ~\E c \in copies : c.fill /\ c.write = u /\ LiesIn(c.write, c.g) = LiesIn(u, d.to)
          /\ ~\E t \in tasks :
               t.kind = "replicate" /\ LiesIn(u, t.to) = LiesIn(u, d.to) /\ u \in t.writes
          /\ deferred' = deferred \ {d}
          /\ IF held /\ ~there
             THEN /\ tasks' = tasks \cup
                       {[kind |-> "replicate", k |-> NONE, h |-> NONE,
                         expired |-> FALSE, p |-> d.p,
                         o |-> d.o, to |-> d.to, held |-> TRUE,
                         units |-> {u}, writes |-> {u}, places |-> {}]}
                  /\ UNCHANGED <<free, alloc, sharedKey, dbt, handoff>>
             ELSE /\ Drop(d.units, table, oslot, cache, hcache, deferred', copies)
                  /\ UNCHANGED tasks
                  /\ IF held
                     THEN Give([g |-> d.to, o |-> d.o, p |-> d.p, u |-> u, w |-> FALSE])
                     ELSE UNCHANGED <<dbt, handoff>>
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, copies, ncopy, valid, vis, trial, member,
                   launched, inflight, requests>>

(* A5: the crossing's task ends after it stopped touching its block. On     *)
(* success the block is valid in the reading group's memory, and that       *)
(* group's executor is handed the entry while the owner holds it there.     *)
\* @type: ($task, Bool) => Bool;
ReplicateEnd(t, ok) ==
    /\ t \in tasks /\ t.kind = "replicate"
    /\ tasks' = tasks \ {t}
    /\ LET u == CHOOSE x \in t.units : TRUE
       IN IF ok
          THEN /\ valid' = [valid EXCEPT ![u] = @ \cup {LiesIn(u, t.to)}]
               /\ IF ostate[t.o] = "live" /\ table[t.o][t.p].u = u
                  THEN Give([g |-> t.to, o |-> t.o, p |-> t.p, u |-> u, w |-> FALSE])
                  ELSE UNCHANGED <<dbt, handoff>>
          ELSE UNCHANGED <<valid, dbt, handoff>>
    /\ DropWith(t.units, table, oslot, cache, hcache, deferred, copies, tasks')
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, vis, trial, member,
                   launched, inflight, requests>>

(* Hazard H14: a reading group in another memory is handed an entry when it *)
(* is allocated, as a reader in the writer's process is, before any        *)
(* crossing made it valid there.                                           *)
MapEarly(g, o, p) ==
    /\ "H14" \in Hazards
    /\ ostate[o] = "live" /\ g \in ReadersOf(o)
    /\ table[o][p].k = "private"
    /\ dbt[g][o][p].u = NONE
    /\ ~\E r \in requests : Names(r, [g |-> g, o |-> o, p |-> p, u |-> table[o][p].u, w |-> FALSE])
    /\ dbt' = [dbt EXCEPT ![g][o][p] = [u |-> table[o][p].u, w |-> FALSE]]
    /\ UNCHANGED <<pool, launched, inflight, handoff, requests, alloc, sharedKey>>

(* The prefetches and remote stores in flight.                             *)
TierTasks == {t \in tasks : t.kind \in {"prefetch", "put"}}

(* `Prefetch`: a task brings a key into a new host block from the remote   *)
(* store, on the host parts of the group whose admission asked for it      *)
(* (`g`).                                                                  *)
Prefetch(k, g) ==
    /\ Cardinality(TierTasks) < MaxTasks
    /\ hcache[k] = NONE
    /\ ~\E t \in tasks : t.kind = "prefetch" /\ t.k = k
    /\ \E h \in free \cap HostUnits :
         /\ free' = free \ {h}
         /\ alloc' = [alloc EXCEPT ![h] = "task"]
         /\ tasks' = tasks \cup {[Task("prefetch", k, h) EXCEPT !.to = g]}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane, sharedKey, rare>>

(* `Store` to the remote store: the connector's task reads the host copy.  *)
StoreRemote(k) ==
    /\ Cardinality(TierTasks) < MaxTasks
    /\ hcache[k] # NONE
    /\ On("R8") => vis[k].h = NONE
    /\ k \notin remote
    /\ ~\E t \in tasks : t.kind = "put" /\ t.k = k
    /\ tasks' = tasks \cup {Task("put", k, hcache[k])}
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                   trial, member, valid, vis, plane, alloc, sharedKey, rare>>

(* A task passes its deadline, or its remote put is given up: the request  *)
(* is answered with what was found. R9: the block the task holds is        *)
(* released only on the task's completion; without the rule, now.          *)
\* @type: ($task) => Bool;
Deadline(t) ==
    \* Hazard H6: a stage of the tier walk has no deadline.
    /\ "H6" \notin Hazards
    /\ t \in TierTasks /\ ~t.expired
    /\ LET after == [t EXCEPT !.expired = TRUE, !.held = On("R9")]
       IN /\ tasks' = (tasks \ {t}) \cup {after}
          /\ IF On("R9") \/ t.kind = "put"
             THEN UNCHANGED <<free, alloc, sharedKey>>
             ELSE DropWith({t.h}, table, oslot, cache, hcache, deferred, copies, tasks')
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, trial,
                   member, valid, vis, plane, rare>>

(* A5: a task's completion is produced only after it stopped touching its  *)
(* blocks. A prefetch that found its key before its deadline caches the    *)
(* host block.                                                             *)
\* @type: ($task, Bool) => Bool;
PrefetchEnd(t, found) ==
    /\ t \in tasks /\ t.kind = "prefetch"
    /\ tasks' = tasks \ {t}
    /\ IF found /\ ~t.expired /\ t.held /\ hcache[t.k] = NONE
       THEN /\ hcache' = [hcache EXCEPT ![t.k] = t.h]
            /\ free' = free
            /\ alloc' = [alloc EXCEPT ![t.h] = "shared"]
            /\ sharedKey' = [sharedKey EXCEPT ![t.h] = t.k]
            /\ bad' = bad
            \* What the remote store holds is what every epoch may use.
            /\ vis' = [vis EXCEPT ![t.k].h = NONE]
            \* The connector wrote the asking group's host parts.
            /\ valid' = [valid EXCEPT ![t.h] = GroupParts[t.to]]
       ELSE /\ IF t.held
               THEN DropWith({t.h}, table, oslot, cache, hcache, deferred, copies, tasks')
               ELSE UNCHANGED <<free, alloc, sharedKey>>
            /\ UNCHANGED <<hcache, bad, vis, valid>>
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, deferred, copies, ncopy, trial, member,
                   plane, remote, lost>>

(* The connector's put ends: the remote store holds the key's copy. A put  *)
(* whose host block was let go and reused wrote other content.             *)
\* @type: ($task, Bool) => Bool;
PutEnd(t, stored) ==
    /\ t \in tasks /\ t.kind = "put"
    /\ tasks' = tasks \ {t}
    /\ IF stored /\ ~t.expired
       THEN /\ remote' = remote \cup {t.k}
            /\ bad' = IF hcache[t.k] = t.h THEN bad ELSE bad \cup {<<t.k, "remote">>}
       ELSE UNCHANGED <<remote, bad>>
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                   trial, member, valid, vis, plane, alloc, sharedKey, lost>>

(* Hazard H11: an `Evict` is answered as done and the block stays cached.   *)
EvictNot(k) ==
    /\ "H11" \in Hazards
    /\ cache[k] # NONE /\ Evictable(cache[k])
    /\ bad' = bad \cup {<<k, "evicted">>}
    /\ UNCHANGED <<pool, plane, alloc, sharedKey, remote, lost>>

(* Hazard H4: a key is taken to be on the host when its store is asked,    *)
(* before any copy ran.                                                    *)
StoreOffered(k) ==
    /\ "H4" \in Hazards
    /\ cache[k] # NONE /\ hcache[k] = NONE
    /\ bad' = bad \cup {<<k, "stored">>}
    /\ UNCHANGED <<pool, plane, alloc, sharedKey, remote, lost>>

(* A7: an engine whose processes have exited runs no batch. The buffer     *)
(* pool sees them exit: its batches and copies are over, the copies as     *)
(* failed; every stamp of its groups counts as reached; its commits, lends *)
(* and crossings that waited are dropped; its owners are detached and      *)
(* their lends end. What it committed stays cached, and what its tasks and *)
(* the borrows of its lends hold stays held (R9).                          *)
Lose(e) ==
    /\ e \in Losable \ lost
    /\ lost' = lost \cup {e}
    /\ LET mine(g) == GroupEpoch[g] = e
           \* Whether the loss detaches owner o: a test of one owner, where TLC
           \* builds `gone` from every owner anew at each `o \in gone` it meets
           \* reading the tables and slots after the loss.
           goes(o) == OwnerEpoch[o] = e /\ ostate[o] = "live"
           gone == {o \in Owners : goes(o)}
           cps == {c \in copies : ~mine(c.g)}
           dfr == {d \in deferred :
                     /\ ~(d.kind = "finish" /\ \E c \in copies \ cps : c.id = d.c)
                     /\ ~(d.kind \in {"commit", "lend", "replicate"} /\ OwnerEpoch[d.o] = e)}
           \* The epoch's lends end, with the host blocks a swap gave them, and
           \* the borrows a transfer holds for the epoch's session are released.
           tsk == {t \in tasks : /\ ~(t.kind = "lend" /\ OwnerEpoch[t.o] = e)
                                 /\ ~(t.kind = "borrow" /\ t.to = e)}
           tbl == [o \in Owners |-> IF goes(o) THEN [p \in Positions |-> Empty] ELSE table[o]]
           slt == [o \in Owners |-> IF goes(o) THEN NONE ELSE oslot[o]]
           dropped == (UNION {{table[o][p].u : p \in Positions} \cup {oslot[o]} : o \in gone})
                        \cup (UNION {{c.read, c.write} : c \in copies \ cps})
                        \cup (UNION {d.units : d \in deferred \ dfr})
                        \cup (UNION {t.units : t \in tasks \ tsk})
       IN /\ inflight' = {b \in inflight : ~mine(b.g)}
          /\ dbt' = [g \in Groups |->
                       IF mine(g) THEN [o \in Owners |-> [p \in Rows |-> NoEntry]] ELSE dbt[g]]
          /\ handoff' = {h \in handoff : ~mine(h.g)}
          /\ requests' = {r \in requests : r.e # e}
          /\ copies' = cps
          /\ deferred' = dfr
          /\ table' = tbl
          /\ oslot' = slt
          /\ ostate' = [o \in Owners |-> IF goes(o) THEN "gone" ELSE ostate[o]]
          /\ tasks' = tsk
          /\ DropWith(dropped \ {NONE}, tbl, slt, cache, hcache, dfr, cps, tsk)
    /\ UNCHANGED <<ogroup, cache, hcache, ncopy, trial, member, valid, vis, launched,
                   remote, bad>>

(* `Resize`, a shrink: a free unit leaves its region. A device unit's      *)
(* memory returns to the deployment's free quota on the device; a slot row *)
(* stays memory of the ranks' own processes and a host unit stays in the   *)
(* numbering the host pool was created with, each outside its region. A    *)
(* shrink takes no block that anything holds and no slot row an owner      *)
(* holds; a shared block without a pin leaves by `Evict` first, or on the  *)
(* host by `EvictHost`. The Rust pool takes those `Evict` steps itself at  *)
(* a shrink of an arena, for each cached block past the new end that only  *)
(* the cache holds, before the shrink: each is an `Evict` of this model.   *)
Shrink(u) ==
    /\ u \in free \cap Movable
    /\ free' = free \ {u}
    /\ member' = member \ {u}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks,
                   valid, vis, trial, plane, alloc, sharedKey>>

(* `Resize`, a grow: a unit joins its region. R10: a device unit's memory  *)
(* has left every other region. No other region occupies the memory of a   *)
(* slot row or of a host unit, so neither has a chunk. The Rust pool grows *)
(* a region a free range at a time (`Region::grow` takes the leading units *)
(* of an outside run that one free range of the quota holds whole, lowest  *)
(* first, and stops at the first unit none holds whole): one such grow is  *)
(* as many `Grow` steps, one per unit in its order, each of whose states   *)
(* is a state of this model.                                               *)
Grow(u) ==
    /\ u \in Movable \ member
    /\ On("R10") /\ u \in Units => \A v \in member \cap Units : UnitChunk[v] # UnitChunk[u]
    /\ free' = free \cup {u}
    /\ member' = member \cup {u}
    /\ UNCHANGED <<ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy, tasks,
                   valid, vis, trial, plane, alloc, sharedKey>>

(* The update of an epoch on trial is committed: what it committed is     *)
(* visible to every epoch.                                                 *)
CommitUpdate(e) ==
    /\ trial[e] = "yes"
    /\ trial' = [trial EXCEPT ![e] = "no"]
    /\ vis' = [k \in Keys |-> [d |-> IF vis[k].d = e THEN NONE ELSE vis[k].d,
                               h |-> IF vis[k].h = e THEN NONE ELSE vis[k].h]]
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                   tasks, valid, member, plane, alloc, sharedKey>>

(* The update is rolled back once the epoch's engine is gone: what it      *)
(* committed stays visible to it alone until it is evicted.                *)
Rollback(e) ==
    /\ trial[e] = "yes"
    /\ \A o \in Owners : OwnerEpoch[o] = e => ostate[o] # "live"
    /\ trial' = [trial EXCEPT ![e] = "rolled"]
    /\ UNCHANGED <<free, ostate, ogroup, oslot, table, cache, hcache, deferred, copies, ncopy,
                   tasks, valid, vis, member, plane, alloc, sharedKey>>

-----------------------------------------------------------------------------

Init ==
    /\ free = InitialUnits
    /\ member = InitialUnits
    /\ ostate = [o \in Owners |-> "new"]
    /\ ogroup = [o \in Owners |-> NONE]
    /\ oslot = [o \in Owners |-> NONE]
    /\ table = [o \in Owners |-> [p \in Positions |-> Empty]]
    /\ cache = [k \in Keys |-> NONE]
    /\ hcache = [k \in Keys |-> NONE]
    /\ deferred = {}
    /\ copies = {}
    /\ ncopy = 0
    /\ tasks = {}
    /\ valid = [u \in Units \cup HostUnits |-> {}]
    /\ vis = [k \in Keys |-> [d |-> NONE, h |-> NONE]]
    /\ trial = [e \in Epochs |-> IF e \in TrialEpochs THEN "yes" ELSE "no"]
    /\ dbt = [g \in Groups |-> [o \in Owners |-> [p \in Rows |-> NoEntry]]]
    /\ launched = [g \in Groups |-> 0]
    /\ inflight = {}
    /\ handoff = {}
    /\ requests = {}
    /\ alloc = [u \in AllUnits |-> NONE]
    /\ sharedKey = [u \in AllUnits |-> NONE]
    /\ remote = {}
    /\ lost = {}
    /\ bad = {}

(* The requests, the control plane and the deferred work.                   *)
Serving ==
    \/ \E o \in Owners, g \in Groups : Attach(o, g)
    \/ \E o \in Owners, p \in Positions : Allocate(o, p)
    \/ \E o \in Owners, p \in Positions, k \in Keys : Pin(o, p, k) \/ Clone(o, p, k) \/ Load(o, p, k)
    \/ \E o \in Owners, k \in Keys : Save(o, k) \/ Restore(o, k)
    \/ \E g \in Groups, k \in Keys : Store(g, k)
    \/ \E k \in Keys : Evict(k) \/ EvictHost(k)
    \/ Issue
    \/ \E g \in Groups, r \in requests : ExecStamp(g, r)
    \/ \E h \in handoff : ExecMap(h) \/ DropCompletion(h)
    \/ \E g \in Groups : Launch(g)
    \/ \E b \in inflight : EndBatch(b)
    \/ \E c \in copies, ok \in BOOLEAN : ExecFinish(c, ok)
    \/ \E r \in requests :
         TakeRelease(r) \/ TakeDetach(r) \/ TakeCommit(r) \/ TakeFinish(r) \/ TakeLend(r)
           \/ TakeReplicate(r)
    \/ \E d \in deferred :
         ReleaseDue(d) \/ CommitDue(d) \/ FinishDue(d) \/ LendDue(d) \/ ReplicateDue(d)
    \/ \E o \in Owners, ps \in SUBSET Positions, l \in Owners \cup {NONE} : Import(o, ps, l) \/ Follow(o, ps, l)
    \/ \E o, l \in Owners : ImportReturn(o, l)
    \/ \E o \in Owners : Borrow(o)
    \/ \E t \in tasks : GiveBack(t) \/ ReleaseBorrow(t) \/ BorrowerGone(t) \/ Revoked(t)
    \/ \E t \in tasks : ImportLost(t) \/ LostEnd(t)
    \/ \E t \in tasks, ok \in BOOLEAN : ImportEnd(t, ok) \/ ReplicateEnd(t, ok)
    \/ \E o \in Owners : SwapOut(o)
    \/ \E o \in Owners, e \in Epochs : Transfer(o, e)
    \/ \E o, l \in Owners, ps \in SUBSET Positions : TransferImport(o, ps, l) \/ Take(o, l, ps)
    \/ \E g \in Groups, o \in Owners, p \in Positions : MapEarly(g, o, p)
    \/ \E e \in Epochs : CommitUpdate(e) \/ Rollback(e)
    \/ \E u \in AllUnits : Shrink(u) \/ Grow(u)

Next ==
    \/ Serving /\ UNCHANGED rare
    \/ \E k \in Keys, g \in Groups : Prefetch(k, g)
    \/ \E k \in Keys : StoreRemote(k)
    \/ \E t \in tasks : Deadline(t)
    \/ \E t \in tasks, ok \in BOOLEAN : PrefetchEnd(t, ok) \/ PutEnd(t, ok)
    \/ \E e \in Epochs : Lose(e)
    \/ \E k \in Keys : EvictNot(k) \/ StoreOffered(k)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* What a property may speak about: who holds                              *)
(* each unit, and the values the variables take. The properties are in the *)
(* modules KvP1 to KvP6, one each.                                         *)

Held(u) == HeldIn(u, table, oslot, cache, hcache, deferred, copies, tasks)
TableHolders(u) ==
    {x \in Owners \X Positions : table[x[1]][x[2]] = Private(u)}
        \cup {x \in Owners \X {SLOT} : oslot[x[1]] = u}
CopyWriters(u) == {c \in copies : c.write = u /\ ~c.fill}
CacheKeys(u) == {k \in Keys : cache[k] = u \/ hcache[k] = u}
(* A device unit, a slot row or a host unit is in its region while it is a *)
(* member.                                                                 *)
InRegion(u) == u \in member

TypeOK ==
    /\ free \subseteq AllUnits
    /\ member \subseteq AllUnits
    /\ ostate \in [Owners -> {"new", "live", "gone"}]
    /\ ogroup \in [Owners -> Groups \cup {NONE}]
    /\ oslot \in [Owners -> Slots \cup {NONE}]
    /\ \A o \in Owners, p \in Positions :
         /\ table[o][p].k \in {"none", "private", "shared"}
         /\ table[o][p].u \in Units \cup {NONE}
    /\ cache \in [Keys -> Units \cup {NONE}]
    /\ hcache \in [Keys -> HostUnits \cup {NONE}]
    /\ ncopy \in 0 .. MaxCopies
    /\ valid \in [Units \cup HostUnits -> SUBSET (Memories \cup HostParts)]
    /\ \A u \in Units : valid[u] \subseteq Memories
    /\ \A h \in HostUnits : valid[h] \subseteq HostParts
    /\ \A k \in Keys : vis[k].d \in Epochs \cup {NONE} /\ vis[k].h \in Epochs \cup {NONE}
    /\ trial \in [Epochs -> {"no", "yes", "rolled"}]
    /\ launched \in [Groups -> 0 .. MaxBatch]
    /\ alloc \in [AllUnits -> Owners \cup {NONE, "shared", "copy", "task"}]
    /\ remote \subseteq Keys
    /\ lost \subseteq Epochs
    /\ sharedKey \in [AllUnits -> Keys \cup {NONE}]
=============================================================================
