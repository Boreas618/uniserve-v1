----------------------------- MODULE KvInductive -----------------------------
(***************************************************************************)
(* The inductive invariant of KvCore under the design: every rule in force *)
(* and no hazard switched on. It states, beyond the properties, what the   *)
(* buffer pool's state and the control plane's state say about each other: *)
(* whom every unit is allocated to, what each deferred item, copy and task *)
(* holds, what an executor's table may still name, and what covers every   *)
(* unit a batch in flight addresses. A group that reads an owner's class   *)
(* in a memory of its own holds entries of that owner's blocks only where  *)
(* a crossing made them valid, and only to read them.                      *)
(***************************************************************************)
EXTENDS KvSafety

Live(o) == ostate[o] = "live"
TableUnits(o) == {table[o][p].u : p \in Positions} \ {NONE}
HoldsAt(o, p, u) == IF p = SLOT THEN oslot[o] = u ELSE table[o][p].u = u

(* Whether stamped request r, of owner o's session, names row p of o: to   *)
(* take it away, or as the entry it commits.                               *)
\* @type: ($req, Str, Str) => Bool;
TakesRow(r, o, p) ==
    /\ r.e = OwnerEpoch[o] /\ r.o = o
    /\ CASE r.kind = "release" -> p \in r.ps
         [] r.kind \in {"detach", "lend"} -> TRUE
         [] OTHER -> FALSE
(* Whether stamped request r, of owner o's session, makes row p of o read- *)
(* only: it commits it, or it replicates it.                               *)
\* @type: ($req, Str, Str) => Bool;
FreezesRow(r, o, p) ==
    r.kind \in {"commit", "replicate"} /\ r.e = OwnerEpoch[o] /\ r.o = o /\ r.p = p

(* Whether an entry of row p of owner o in group g's table, of unit u and *)
(* writable when w, is a reader's: g reads o's class in a memory of its   *)
(* own, in which u is valid, and only reads it.                           *)
ReaderRow(g, o, p, u, w) == g \in ReadersOf(o) /\ p \in Positions /\ ~w /\ LiesIn(u, g) \in valid[u]

(* The values every variable takes.                                        *)
Stamps == [Groups -> 0 .. MaxBatch]
TypeInv ==
    /\ TypeOK
    /\ DOMAIN table = Owners
    /\ \A o \in Owners :
         /\ DOMAIN table[o] = Positions
         /\ \A p \in Positions :
              table[o][p] \in {Empty} \cup {Private(u) : u \in Units} \cup {Shared(u) : u \in Units}
    /\ DOMAIN dbt = Groups
    /\ \A g \in Groups :
         /\ DOMAIN dbt[g] = Owners
         /\ \A o \in Owners :
              /\ DOMAIN dbt[g][o] = Rows
              /\ \A p \in Rows : dbt[g][o][p].u \in AllUnits \cup {NONE}
    /\ vis \in [Keys -> [d : Epochs \cup {NONE}, h : Epochs \cup {NONE}]]
    /\ trial \in [Epochs -> {"no", "yes", "rolled"}]
    /\ remote \subseteq Keys
    /\ lost \subseteq Epochs
    /\ \A d \in deferred :
         /\ d.units \subseteq AllUnits /\ d.after \in Stamps
         /\ d.o \in Owners \cup {NONE} /\ d.p \in Positions \cup {NONE} /\ d.k \in Keys \cup {NONE}
         /\ d.c \in 0 .. MaxCopies /\ d.g \in Groups \cup {NONE} /\ d.to \in Groups \cup {NONE}
    /\ \A c \in copies :
         /\ c.seq \in 0 .. MaxBatch /\ c.k \in Keys \cup {NONE}
         \* A swap copy writes a position's block to the host, under no key.
         /\ c.kind # "swap" => c.k \in Keys
         /\ c.o \in Owners \cup {NONE} /\ c.p \in Positions \cup {NONE}
         /\ c.read \in AllUnits /\ c.write \in AllUnits /\ c.parts \subseteq HostParts
    /\ \A t \in tasks :
         /\ t.units \subseteq AllUnits /\ t.writes \subseteq AllUnits
         /\ t.k \in Keys \cup {NONE} /\ t.h \in HostUnits \cup {NONE}
         /\ t.o \in Owners \cup {NONE} /\ t.to \in Groups \cup Epochs \cup {NONE}
         \* Only a transfer's borrow names an epoch: the session it holds blocks for.
         /\ t.kind # "borrow" => t.to \in Groups \cup {NONE}
         /\ t.p \in Positions \cup {NONE}
         \* A lend and a transfer's borrow place host blocks; an import places device blocks.
         /\ t.places \subseteq Positions \X (Units \cup HostUnits)
         /\ t.kind \in {"import", "lost"} => t.places \subseteq Positions \X Units
         /\ t.kind \in {"import", "lend", "borrow", "replicate", "lost"} <=> t.k = NONE
         /\ t.kind = "prefetch" => t.to \in Groups
    /\ \A r \in requests :
         /\ r.e \in Epochs /\ r.after \in Stamps /\ r.ps \subseteq Positions
         /\ r.o \in Owners \cup {NONE} /\ r.p \in Positions \cup {NONE} /\ r.k \in Keys \cup {NONE}
         /\ r.c \in 0 .. MaxCopies /\ r.to \in Groups \cup {NONE}
         /\ r.kind # "finish" => r.o \in Owners
         /\ r.kind = "commit" => r.p \in Positions /\ r.k \in Keys
         /\ r.kind = "replicate" => r.p \in Positions /\ r.to \in Groups
    /\ \A b \in inflight :
         /\ b.reads \subseteq Owners \X AllUnits
         /\ b.cr \subseteq AllUnits /\ b.cw \subseteq AllUnits
    /\ \A h \in handoff :
         h.g \in Groups /\ h.o \in Owners /\ h.p \in Rows /\ h.u \in AllUnits
    \* A copy, a task and a stamped request are records of their fields alone, so a
    \* record changed with EXCEPT keeps the others.
    /\ \A c \in copies :
         c = [id |-> c.id, kind |-> c.kind, o |-> c.o, p |-> c.p, k |-> c.k, g |-> c.g,
              read |-> c.read, write |-> c.write, fill |-> c.fill, parts |-> c.parts,
              seq |-> c.seq, done |-> c.done, stopped |-> c.stopped]
    /\ \A t \in tasks :
         t = [kind |-> t.kind, k |-> t.k, h |-> t.h,
              expired |-> t.expired, p |-> t.p, o |-> t.o, to |-> t.to, held |-> t.held,
              units |-> t.units, writes |-> t.writes, places |-> t.places]
    /\ \A r \in requests :
         r = [kind |-> r.kind, e |-> r.e, o |-> r.o, ps |-> r.ps, p |-> r.p, k |-> r.k,
              c |-> r.c, ok |-> r.ok, to |-> r.to, after |-> r.after, by |-> r.by, sg |-> r.sg]

-----------------------------------------------------------------------------
(* The buffer pool: whom each unit is allocated to.                        *)

FreeClean == \A u \in free : alloc[u] = NONE /\ sharedKey[u] = NONE /\ ~Held(u)
(* A unit outside its region is allocated to nobody, so it joins its       *)
(* region free.                                                            *)
Outside == \A u \in AllUnits \ member : alloc[u] = NONE /\ sharedKey[u] = NONE
Regions == member \subseteq AllUnits /\ free \subseteq member /\ OneRegion

(* A unit is allocated only to an owner that was attached.                 *)
AllocOwner == \A u \in AllUnits : alloc[u] \in Owners => ostate[alloc[u]] # "new"

SharedIff == \A u \in AllUnits : (sharedKey[u] # NONE) <=> (alloc[u] = "shared")
SharedCached ==
    \A u \in AllUnits :
        alloc[u] = "shared" => cache[sharedKey[u]] = u \/ hcache[sharedKey[u]] = u
CacheShared ==
    \A k \in Keys :
        /\ cache[k] # NONE => cache[k] \in Units /\ sharedKey[cache[k]] = k
        /\ hcache[k] # NONE => hcache[k] \in HostUnits /\ sharedKey[hcache[k]] = k

Tables ==
    \A o \in Owners, p \in Positions :
        /\ table[o][p].k = "none" => table[o][p].u = NONE
        /\ table[o][p].k = "private" => table[o][p].u \in Units /\ alloc[table[o][p].u] = o
        /\ table[o][p].k = "shared" => table[o][p].u \in Units /\ alloc[table[o][p].u] = "shared"
        /\ table[o][p].k # "none" => Live(o)
        \* A private block is at one position of its owner's table.
        /\ \A q \in Positions :
             (table[o][p].k = "private" /\ table[o][q].u = table[o][p].u) => p = q
        \* A block is valid in its holder's memory.
        /\ table[o][p].u # NONE => LiesIn(table[o][p].u, ogroup[o]) \in valid[table[o][p].u]

OwnersOk ==
    \A o \in Owners :
        /\ Live(o) =>
             /\ ogroup[o] \in Groups
             /\ GroupEpoch[ogroup[o]] = OwnerEpoch[o]
             /\ OwnerEpoch[o] \notin lost
             /\ trial[OwnerEpoch[o]] # "rolled"
             /\ oslot[o] \in Slots
             /\ alloc[oslot[o]] = o
             /\ SlotGroup[oslot[o]] = ogroup[o]
        /\ ~Live(o) => oslot[o] = NONE /\ \A p \in Positions : table[o][p] = Empty

DeferredOk ==
    \A d \in deferred :
        /\ d.kind \in {"release", "commit", "finish", "lend", "replicate"}
        \* A release holds device blocks, slot rows and the host blocks of a lend
        \* its detach ended; the end of a copy and a lend that waits hold nothing;
        \* a crossing that waits, CrossingsOk.
        /\ d.kind = "release" =>
             /\ d.units \subseteq AllUnits
             \* The host blocks it holds are those of a lent owner's lend.
             /\ \A u \in d.units : u \in HostUnits => alloc[u] \in Owners
             \* What a release holds left its owner: no owner holds it as a private
             \* block or as its slot row.
             /\ \A o \in Owners :
                  /\ oslot[o] \notin d.units
                  /\ \A p \in Positions : table[o][p].k = "private" => table[o][p].u \notin d.units
             \* Nor the new block a clone or a load writes, which is the copy's alone.
             /\ \A c \in copies : ~c.fill => c.write \notin d.units
        /\ d.kind \in {"finish", "lend"} => d.units = {}
        /\ d.kind = "commit" =>
             /\ d.o \in Owners /\ d.p \in Positions /\ d.k \in Keys
             /\ OwnerEpoch[d.o] \notin lost
             /\ \E u \in Units : d.units = {u} /\ alloc[u] = d.o
             \* The block is at its position in its owner's table, or in no table.
             /\ \A o \in Owners, p \in Positions :
                  table[o][p].u \in d.units => o = d.o /\ p = d.p /\ table[o][p].k = "private"
             /\ \A e \in deferred : (e.kind = "commit" /\ e.units = d.units) => e = d
             \* No copy writes the block a commit waits to share.
             /\ \A c \in copies : c.write \notin d.units
        /\ d.kind = "finish" =>
             /\ \E c \in copies :
                  /\ c.id = d.c
                  \* The stamp covers the batch the copy ran with; a copy that
                  \* did not start never will.
                  /\ c.seq > 0 => d.after[c.g] >= c.seq
                  /\ c.seq = 0 => c.stopped
             /\ \A e \in deferred : (e.kind = "finish" /\ e.c = d.c) => e = d
        \* A lend that waits is of an owner that does not import.
        /\ d.kind = "lend" =>
             /\ d.o \in Owners /\ ostate[d.o] # "new"
             /\ ~Importing(d.o)

CopiesOk ==
    \A c \in copies :
        /\ c.id \in 1 .. ncopy
        /\ \A x \in copies : x.id = c.id => x = c
        /\ c.g \in Groups /\ GroupEpoch[c.g] \notin lost
        /\ c.seq <= launched[c.g]
        /\ c.done => c.seq > 0
        /\ c.kind \in {"clone", "load", "store", "save", "restore", "swap"}
        \* What it reads is shared, or the slot of the owner that saves, or the
        \* device block of the lent owner's position a swap moves to the host.
        /\ IF c.kind = "save" THEN c.read \in Slots /\ alloc[c.read] = c.o
           ELSE IF c.kind = "swap" THEN c.read \in Units /\ alloc[c.read] \in {c.o, "shared"}
           ELSE alloc[c.read] = "shared"
        \* Its owner is of its group's session.
        /\ c.o \in Owners => OwnerEpoch[c.o] = GroupEpoch[c.g]
        /\ ~c.fill =>
             /\ c.kind \in {"clone", "load", "store", "save", "swap"}
             /\ c.kind \in {"clone", "load"} => c.write \in Units /\ alloc[c.write] = c.o
             \* Nor does a task hold the new block a clone, a load or a swap writes,
             \* nor another copy read the new block a clone or a load writes.
             /\ c.kind \in {"clone", "load", "swap"} => \A t \in tasks : c.write \notin t.units
             /\ c.kind \in {"clone", "load"} => \A x \in copies : x.read # c.write
             /\ c.kind \in {"store", "save"} => c.write \in HostUnits /\ alloc[c.write] = "copy"
             /\ c.kind = "swap" => c.write \in HostUnits /\ alloc[c.write] = c.o
             /\ \A o \in Owners, p \in Positions : table[o][p].u # c.write
             /\ \A x \in copies : x.write = c.write => x = c
        /\ c.fill =>
             \/ /\ c.kind = "load"
                /\ cache[c.k] = c.write
                /\ LiesIn(c.write, c.g) \notin valid[c.write]
                \* Nothing else fills that memory.
                /\ \A x \in copies : (x.write = c.write /\ LiesIn(x.write, x.g) = LiesIn(c.write, c.g)) => x = c
             \/ c.kind = "restore" /\ c.write \in Slots /\ alloc[c.write] = c.o
             \* A store fills host parts of its key's host block, which nothing
             \* else fills.
             \/ /\ c.kind = "store"
                /\ c.write \in HostUnits /\ hcache[c.k] = c.write
                /\ \A x \in copies : x.write = c.write => x = c
        /\ c.kind \in {"clone", "load"} =>
             /\ c.o \in Owners /\ c.p \in Positions
             /\ table[c.o][c.p] = Empty
             /\ \A x \in copies : (x.o = c.o /\ x.p = c.p) => x = c
        /\ c.kind \in {"save", "restore"} => c.o \in Owners
        \* A swap moves one position of a lent owner to host parts of its group:
        \* while the owner is attached its lend stands and the position still
        \* names the block the swap reads, and a commit that holds that block is
        \* the owner's.
        /\ c.kind = "swap" =>
             /\ c.o \in Owners /\ c.p \in Positions
             /\ GroupParts[c.g] # {}
             /\ Live(c.o) => /\ \E t \in tasks : t.kind = "lend" /\ t.o = c.o
                             /\ table[c.o][c.p].u = c.read
             /\ \A d \in deferred : (d.kind = "commit" /\ c.read \in d.units) => d.o = c.o
             /\ \A x \in copies : (x.kind = "swap" /\ x.o = c.o /\ x.p = c.p) => x = c
        /\ c.o \in Owners => ostate[c.o] # "new"
        \* An owner a copy writes for is not lent, but the owner whose lend a swap
        \* moves to the host.
        /\ (c.o \in Owners /\ Live(c.o)) => ogroup[c.o] = c.g /\ (c.kind # "swap" => ~Lending(c.o))

(* The blocks an import or a borrow reads, or a lost import may still     *)
(* read: those of a lend.                                                  *)
\* @type: ($task) => Set(Str);
Reads(t) == IF t.kind \in {"import", "borrow", "lost"} THEN t.units \ t.writes ELSE {}

(* The host blocks a lend holds since swaps moved its positions to the     *)
(* host, or a transfer's borrow holds for the session that imports them:   *)
(* one per position of `places`, each its owner's, holding content on host *)
(* parts, and held by no deferred work and no copy.                        *)
\* @type: ($task) => Bool;
HostHeld(t) ==
    /\ t.places \subseteq Positions \X HostUnits
    /\ t.units = {x[2] : x \in t.places}
    /\ \A x, y \in t.places : (x[1] = y[1] \/ x[2] = y[2]) => x = y
    /\ \A u \in t.units :
         /\ alloc[u] = t.o
         /\ valid[u] # {}
         /\ \A d \in deferred : u \notin d.units
         /\ \A c \in copies : c.read # u /\ c.write # u

TasksOk ==
    \A t \in tasks :
        /\ t.held
        \* A crossing's task, CrossingsOk.
        /\ t.kind \in {"import", "lend", "borrow", "prefetch", "put", "replicate", "lost"}
        /\ t.kind \in {"import", "lend", "borrow", "lost"} =>
             /\ t.h = NONE /\ t.p = NONE /\ (t.kind # "borrow" => t.to = NONE)
             /\ t.o \in Owners /\ ostate[t.o] # "new"
             /\ t.units \subseteq Units \cup HostUnits /\ t.writes \subseteq Units
        /\ t.kind \in {"lend", "borrow"} => t.writes = {}
        \* A lend stands for a live owner, once, and its owner neither imports
        \* nor waits for another lend. It holds the host blocks swaps moved its
        \* positions to, at positions its owner's table leaves empty.
        /\ t.kind = "lend" =>
             /\ Live(t.o)
             /\ \A x \in tasks : (x.kind = "lend" /\ x.o = t.o) => x = t
             /\ ~\E d \in deferred : d.kind = "lend" /\ d.o = t.o
             /\ ~Importing(t.o)
             /\ HostHeld(t)
             /\ \A x \in t.places : table[t.o][x[1]] = Empty
        \* Another host's borrow reads a lend that stands while its owner is
        \* attached.
        /\ (t.kind = "borrow" /\ t.to = NONE) =>
             /\ t.places = {}
             /\ Live(t.o) => \E x \in tasks : x.kind = "lend" /\ x.o = t.o
        \* A transfer's borrow holds the host blocks of a lend that ended, for the
        \* session of a live epoch, once per owner.
        /\ (t.kind = "borrow" /\ t.to # NONE) =>
             /\ ~Live(t.o) /\ t.to \in Epochs \ lost
             /\ HostHeld(t)
             /\ \A x \in tasks : (x.kind = "borrow" /\ x.to # NONE /\ x.o = t.o) => x = t
        \* An import holds the new blocks it writes, one per position, which are
        \* its owner's and held by nothing else, for positions its owner keeps
        \* free; its owner is not lent.
        /\ t.kind = "import" =>
             /\ t.writes = {x[2] : x \in t.places} /\ t.writes \subseteq t.units
             /\ \A x, y \in t.places : (x[1] = y[1] \/ x[2] = y[2]) => x = y
             /\ \A u \in t.writes :
                  /\ alloc[u] = t.o
                  /\ \A o \in Owners, p \in Positions : table[o][p].u # u
                  /\ \A k \in Keys : cache[k] # u
                  /\ \A d \in deferred : u \notin d.units
                  /\ \A c \in copies : c.read # u /\ c.write # u
                  /\ \A x \in tasks : x # t => u \notin x.units
             /\ \A x \in tasks : (x.kind = "import" /\ x.o = t.o) => x = t
             /\ ~Lending(t.o)
             /\ Live(t.o) => \A x \in t.places : table[t.o][x[1]] = Empty /\ ~CopyFor(t.o, x[1])
        \* A lost import holds the new blocks it wrote, one per position, which are its
        \* owner's and held by nothing else; its owner takes requests again.
        /\ t.kind = "lost" =>
             /\ t.writes = {x[2] : x \in t.places} /\ t.writes \subseteq t.units
             /\ \A x, y \in t.places : (x[1] = y[1] \/ x[2] = y[2]) => x = y
             /\ \A u \in t.writes :
                  /\ alloc[u] = t.o
                  /\ \A o \in Owners, p \in Positions : table[o][p].u # u
                  /\ \A k \in Keys : cache[k] # u
                  /\ \A d \in deferred : u \notin d.units
                  /\ \A c \in copies : c.read # u /\ c.write # u
                  /\ \A x \in tasks : x # t => u \notin x.units
        \* What an import or a borrow reads is shared or an owner's, holds content,
        \* and is a host block only of an owner's lend or transfer. A block it reads
        \* is named writable by no executor (TablesMapped, HandoffOk).
        /\ \A u \in Reads(t) :
             /\ alloc[u] \in Owners \cup {"shared"}
             /\ valid[u] # {}
             /\ u \in HostUnits => alloc[u] \in Owners
        /\ t.kind \in {"prefetch", "put"} => t.units = {} /\ t.writes = {} /\ t.places = {}
        /\ t.kind = "prefetch" =>
             /\ t.h \in HostUnits /\ alloc[t.h] = "task"
             /\ \A x \in tasks : (x.kind = "prefetch" /\ x.h = t.h) => x = t
        /\ t.kind = "put" => t.h \in HostUnits /\ hcache[t.k] = t.h /\ vis[t.k].h = NONE

(* An owner whose lend waits or stands is named in no executor's table.    *)
LendingUnmapped ==
    \A o \in Owners :
        Lending(o)
            => /\ \A g \in Groups, p \in Rows : dbt[g][o][p].u = NONE
               /\ \A h \in handoff : h.o # o
               /\ \A d, e \in deferred :
                    (d.kind = "lend" /\ e.kind = "lend" /\ d.o = o /\ e.o = o) => d = e

LostOk ==
    /\ \A g \in Groups :
         GroupEpoch[g] \in lost =>
             /\ \A o \in Owners, p \in Rows : dbt[g][o][p].u = NONE
             /\ ~\E b \in inflight : b.g = g
             /\ ~\E h \in handoff : h.g = g
    /\ \A r \in requests : r.e \notin lost

-----------------------------------------------------------------------------
(* The control plane: what an executor's table may name, and the stamps.   *)

(* A1: an entry of an executor's table is its owner's, in the group the    *)
(* owner is attached to or a reader's, and writable only while the block   *)
(* is private and no commit or crossing of it waits or runs.               *)
TablesMapped ==
    \A g \in Groups, o \in Owners, p \in Rows :
        dbt[g][o][p].u # NONE =>
            /\ Live(o) /\ (ogroup[o] = g \/ ReaderRow(g, o, p, dbt[g][o][p].u, dbt[g][o][p].w))
            /\ HoldsAt(o, p, dbt[g][o][p].u)
            /\ (p \in Positions /\ dbt[g][o][p].w) =>
                 /\ table[o][p].k = "private"
                 /\ ~\E d \in deferred :
                       d.kind \in {"commit", "replicate"} /\ dbt[g][o][p].u \in d.units
                 /\ ~\E t \in tasks : t.kind = "replicate" /\ dbt[g][o][p].u \in t.units
                 /\ ~\E t \in tasks : dbt[g][o][p].u \in Reads(t)

(* A completion not yet handed on that no request under way names is as    *)
(* good as an entry.                                                       *)
HandoffOk ==
    \A h \in handoff :
        /\ h.o \in Owners /\ h.g \in Groups /\ GroupEpoch[h.g] = OwnerEpoch[h.o]
        /\ (~\E r \in requests : Names(r, h)) =>
             /\ Live(h.o) /\ (ogroup[h.o] = h.g \/ ReaderRow(h.g, h.o, h.p, h.u, h.w))
             /\ HoldsAt(h.o, h.p, h.u)
             /\ (h.p \in Positions /\ h.w) =>
                  /\ table[h.o][h.p].k = "private"
                  /\ ~\E d \in deferred : d.kind \in {"commit", "replicate"} /\ h.u \in d.units
                  /\ ~\E t \in tasks : t.kind = "replicate" /\ h.u \in t.units
                  /\ ~\E t \in tasks : h.u \in Reads(t)

(* A2: a request is stamped by the groups fixed at its issue; a group that *)
(* stamped it applied it; an entry it names is in the table of a group     *)
(* that stamps it.                                                         *)
RequestsOk ==
    \A r \in requests :
        /\ r.by \subseteq r.sg /\ r.sg \subseteq Groups
        /\ \A g \in r.sg : GroupEpoch[g] = r.e
        /\ \A g \in Groups : r.after[g] <= launched[g] /\ (g \notin r.by => r.after[g] = 0)
        /\ r.kind \in {"release", "detach", "commit", "lend", "replicate", "finish"}
        /\ r.kind # "finish" =>
             \A g \in Groups, p \in Rows :
                 (dbt[g][r.o][p].u # NONE /\ (TakesRow(r, r.o, p) \/ FreezesRow(r, r.o, p))) =>
                     /\ g \in r.sg
                     /\ g \in r.by => FreezesRow(r, r.o, p) /\ ~dbt[g][r.o][p].w
        /\ r.kind = "finish" => r.c \in 1 .. ncopy
        /\ r.kind = "finish" =>
             \A c \in copies :
                 (c.id = r.c /\ GroupEpoch[c.g] = r.e) =>
                     /\ c.g \in r.sg
                     /\ c.g \in r.by =>
                          /\ c.seq > 0 => r.after[c.g] >= c.seq
                          /\ c.seq = 0 => c.stopped

(* A3, A4: a batch in flight. Every unit it addresses is still the block   *)
(* its row named: its owner, attached to the batch's group or to a group   *)
(* whose class the batch's group reads, holds it at a row that no stamped  *)
(* request has taken away without a stamp that covers the batch, or a      *)
(* release that waits for the batch holds it.                              *)
\* @type: ($batch, Str, Str) => Bool;
Covered(b, o, u) ==
    \/ /\ Live(o) /\ (ogroup[o] = b.g \/ b.g \in ReadersOf(o))
       /\ \E p \in Rows :
            /\ HoldsAt(o, p, u)
            /\ \A r \in requests :
                 TakesRow(r, o, p) => b.g \in r.sg /\ (b.g \in r.by => r.after[b.g] >= b.seq)
       /\ \A d \in deferred : (d.kind = "lend" /\ d.o = o) => d.after[b.g] >= b.seq
       /\ ~\E t \in tasks : t.kind = "lend" /\ t.o = o
    \/ \E d \in deferred : d.kind = "release" /\ u \in d.units /\ d.after[b.g] >= b.seq

BatchesOk ==
    \A b \in inflight :
        /\ b.g \in Groups /\ GroupEpoch[b.g] \notin lost
        /\ b.seq \in 1 .. launched[b.g]
        /\ \A x \in inflight : (x.g = b.g /\ x.seq = b.seq) => x = b
        /\ b.writes \subseteq b.reads
        /\ \A x \in b.reads :
             /\ x[1] \in Owners
             /\ x[2] \notin free
             \* P9: no batch addresses a host block.
             /\ x[2] \notin HostUnits
             /\ alloc[x[2]] \in {x[1], "shared"}
             /\ x[2] \in Units => LiesIn(x[2], b.g) \in valid[x[2]]
             /\ Covered(b, x[1], x[2])
        /\ \A x \in b.writes :
             /\ alloc[x[2]] = x[1]
             \* A commit or a crossing of the block waits for the batch.
             /\ \A d \in deferred :
                  (d.kind \in {"commit", "replicate"} /\ x[2] \in d.units) =>
                      d.after[b.g] >= b.seq
             /\ \A r \in requests, p \in Positions :
                  (FreezesRow(r, x[1], p) /\ table[x[1]][p].u = x[2]) =>
                      b.g \in r.sg /\ (b.g \in r.by => r.after[b.g] >= b.seq)
        \* The copies it runs are still in flight.
        /\ \A u \in b.cw : \E c \in copies : c.write = u /\ c.g = b.g /\ c.seq = b.seq
        /\ \A u \in b.cr : \E c \in copies : c.read = u /\ c.g = b.g /\ c.seq = b.seq

-----------------------------------------------------------------------------
(* Crossings. One that waits holds the block at its owner's position, which *)
(* its owner holds privately or which is shared, for a group that reads    *)
(* the owner's class; its owner does not move. One that runs holds and     *)
(* writes that one block, which is not valid in its target memory and      *)
(* which no other task and no load fills there.                            *)

CrossingsOk ==
    /\ \A d \in deferred :
         d.kind = "replicate" =>
             /\ d.o \in Owners /\ d.p \in Positions /\ d.to \in Groups
             /\ ostate[d.o] # "new" /\ OwnerEpoch[d.o] \notin lost
             /\ d.to \in ReadersOf(d.o)
             /\ \E u \in Units : d.units = {u} /\ (alloc[u] = d.o \/ alloc[u] = "shared")
             /\ ~Lending(d.o)
             \* No copy writes it as a new block.
             /\ \A c \in copies : ~c.fill => c.write \notin d.units
             \* R8, as TrialVisibility states it of the crossing's task.
             /\ \A k \in Keys : cache[k] \in d.units => vis[k].d = MadeBy(OwnerEpoch[d.o])
    /\ \A t \in tasks :
         t.kind = "replicate" =>
             /\ t.h = NONE /\ t.places = {}
             /\ t.o \in Owners /\ t.p \in Positions /\ t.to \in Groups
             /\ ostate[t.o] # "new" /\ t.to \in ReadersOf(t.o)
             /\ \E u \in Units : t.units = {u} /\ t.writes = {u}
             /\ \A u \in t.writes :
                  LiesIn(u, t.to) \notin valid[u] /\ (alloc[u] = t.o \/ alloc[u] = "shared")
             /\ ~Lending(t.o)
             \* One memory of a block is filled by one task or load at a time.
             /\ \A x \in tasks : \A u \in t.writes :
                  (x.kind = "replicate" /\ x # t /\ LiesIn(u, x.to) = LiesIn(u, t.to)) =>
                      u \notin x.writes
             /\ \A c \in copies :
                  (c.fill /\ c.kind = "load" /\ LiesIn(c.write, c.g) = LiesIn(c.write, t.to)) =>
                      c.write \notin t.writes

-----------------------------------------------------------------------------

NoBad == bad = {}

IndInv ==
    /\ TypeInv
    /\ FreeClean /\ NoLeak /\ Outside /\ Regions
    /\ AllocOwner /\ SharedIff /\ SharedCached /\ CacheShared
    /\ Tables /\ OwnersOk /\ DeferredOk /\ CopiesOk /\ TasksOk
    /\ LendingUnmapped /\ LostOk
    /\ TablesMapped /\ HandoffOk /\ RequestsOk /\ BatchesOk
    /\ CrossingsOk
    /\ TrialVisibility /\ CopiesPlaced /\ CrossingsPlaced /\ ImportsPlaced
    /\ NoBad
=============================================================================
