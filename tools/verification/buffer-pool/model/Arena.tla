------------------------------- MODULE Arena -------------------------------
(* The arena section of the buffer pool's model: the ledger of one owner's *)
(* arenas (core/src/buffer_pool/arena/mod.rs). Each arena holds ranges of      *)
(* cells, each a block's live page, bytes a page left that wait for their  *)
(* readers' stamp, or the destination of a move in flight. The allocator   *)
(* is any: an answer is any offset (or none) for each page asked, and a    *)
(* `migrate` answer any move. The ledger checks every offset and move      *)
(* against I1 and refuses the others.                                      *)
(*                                                                         *)
(* One group's stamps stand for every group's: a step's batch is stamped   *)
(* `writers` + 1, and `completed` is the last batch that ended. A block    *)
(* is one or two pages, placed whole or not at all; a page's alignment is  *)
(* its length.                                                             *)
(*                                                                         *)
(* With a name in `Hazards`, a check of the ledger is left out:            *)
(*   "NoFit"      an offset is accepted inside its arena, whatever it      *)
(*                meets (I1 is not checked);                               *)
(*   "EarlyFree"  an Advance or a Return returns every retired range, its  *)
(*                readers' stamp reached or not (I2 is not checked);       *)
(*   "EarlyMove"  a move's destination becomes its block's page when the   *)
(*                move starts (I3's repointing on its end is not kept);    *)
(*   "EarlyShrink" a resize takes its size whatever reaches past it (the   *)
(*                arena shrinks under ranges it holds);                    *)
(*   "OneReach"   a step asks pages for a block of any context class up to *)
(*                the furthest position it reaches in any class, not the   *)
(*                position it reaches in the block's own class;            *)
(*   "UnawaitedCopy" `completed` passes the batch a move was carried with  *)
(*                whatever the device did with the move's copy (a batch    *)
(*                with no rows, or a failed one, ends without waiting for  *)
(*                the copy it carried).                                    *)
(*                                                                         *)
(* A move's copy runs on the device (`Copied`) after the worker issued it  *)
(* with a batch and before `completed` passes that batch: its end is       *)
(* stamped with the batch, so its readers' stamp covers the copy only as   *)
(* long as the executor's `completed` waits for the copy (A3 for moves).   *)
(*                                                                         *)
(* A block is the block at index `IndexOf[b]` of context class            *)
(* `ClassOf[b]`. A step states, for each class, the position it reaches   *)
(* in it (a `Grow` item's reaches), in blocks, and asks pages only for a  *)
(* block below its own class's reach.                                      *)
(*                                                                         *)
(* An arena's size changes when its quota does (`Resize`): it grows freely *)
(* and shrinks only once no range it holds reaches past its new end.       *)
EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS Arenas,    \* the owner's arenas
          Cells,     \* the most cells of an arena
          Sizes,     \* the sizes, in cells, an arena may be resized to
          Blocks,    \* the blocks the owner's steps ask pages for
          Lengths,   \* the lengths of a page, in cells
          MaxStamp,  \* the last batch stamp
          MaxId,     \* the last number of a question or a move
          Classes,   \* the context classes of the owner's blocks
          ClassOf,   \* each block's class
          IndexOf,   \* each block's index in its class
          MaxReach,  \* the furthest reach, in blocks, a step states for a class
          Hazards

VARIABLES held,       \* per arena, the set of held ranges
          completed,  \* the last batch that ended
          writers,    \* the last batch stated to write the owner's pages
          flights,    \* the moves in flight
          question,   \* the question open, or the episode waiting
          nextId,     \* the next number of a question or a move
          freed,      \* the places the step deallocated (for DeallocFree)
          size,       \* per arena, its cells
          reached,    \* per class, the furthest reach a step stated for it
          copying     \* the copies of moves that ended well which the device has not
                      \* run: each its source, its destination and the batch it was
                      \* carried with

vars == <<held, completed, writers, flights, question, nextId, freed, size, reached, copying>>

NONE == "none"
(* A move to a tier: its destination is no place of an arena.              *)
Tier == [arena |-> "tier", off |-> 0, len |-> 0]
(* The stamp of a move whose block was not released while it moved.        *)
Unreleased == MaxStamp + 1

Live(b) == [kind |-> "live", block |-> b, at |-> 0]
Retired(s) == [kind |-> "retired", block |-> NONE, at |-> s]
Moving(m) == [kind |-> "moving", block |-> NONE, at |-> m]

Range(o, l, h) == [off |-> o, len |-> l, hold |-> h]
Place(a, o, l) == [arena |-> a, off |-> o, len |-> l]
PlaceOf(a, r) == Place(a, r.off, r.len)

Apart(r, o, l) == r.off + r.len <= o \/ o + l <= r.off
Within(a, o, l) == o + l <= size[a] /\ o % l = 0
Free(a, o, l, extra) == \A r \in held[a] \cup extra : Apart(r, o, l)
FreePlace(p) == Free(p.arena, p.off, p.len, {})

Idle == [kind |-> "idle"]
IsIdle == question.kind = "idle"

Max(x, y) == IF x >= y THEN x ELSE y

LiveOf(b) == {<<a, r>> \in Arenas \X UNION {held[x] : x \in Arenas} :
                r \in held[a] /\ r.hold = Live(b)}
Sources == {f.from : f \in flights}

TypeOK ==
    /\ \A a \in Arenas : \A r \in held[a] :
         r.off \in 0 .. Cells - 1 /\ r.len \in Lengths
    /\ completed \in 0 .. MaxStamp
    /\ writers \in 0 .. MaxStamp
    /\ nextId \in 0 .. MaxId + 1
    /\ \A a \in Arenas : size[a] \in Sizes \cup {Cells}
    /\ reached \in [Classes -> 0 .. MaxReach]
    /\ \A c \in copying : c.at \in 0 .. MaxStamp

Init ==
    /\ held = [a \in Arenas |-> {}]
    /\ completed = 0
    /\ writers = 0
    /\ flights = {}
    /\ question = Idle
    /\ nextId = 0
    /\ freed = {}
    /\ size = [a \in Arenas |-> Cells]
    /\ reached = [c \in Classes |-> 0]
    /\ copying = {}

(* The position, in blocks, up to which a step that reaches `rs` asks     *)
(* pages of block `b`'s class.                                             *)
ReachOf(rs, b) ==
    IF "OneReach" \in Hazards
    THEN CHOOSE m \in {rs[c] : c \in Classes} : \A c \in Classes : rs[c] <= m
    ELSE rs[ClassOf[b]]

(* A step of the owner's group: its batch writes the owner's pages, and it *)
(* states the position it reaches in each class; it asks pages for a block *)
(* that holds none below its class's reach, when no question is open.     *)
Step ==
    /\ writers < MaxStamp
    /\ writers' = writers + 1
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, flights, size, copying>>
    /\ \E rs \in [Classes -> 0 .. MaxReach] :
         /\ reached' = [c \in Classes |-> Max(reached[c], rs[c])]
         /\ \/ /\ IsIdle
               /\ nextId <= MaxId
               /\ \E b \in Blocks, pages \in {<<p>> : p \in Arenas \X Lengths}
                                            \cup {<<p, q>> : p, q \in Arenas \X Lengths} :
                    /\ IndexOf[b] < ReachOf(rs, b)
                    /\ LiveOf(b) = {}
                    /\ \A f \in flights : f.block # b
                    /\ question' = [kind |-> "allocate", id |-> nextId, block |-> b,
                                    pages |-> pages, second |-> FALSE]
                    /\ nextId' = nextId + 1
            \/ UNCHANGED <<question, nextId>>

(* The pages of an answer the ledger accepts, in order: each inside its    *)
(* arena at its alignment and apart from what the arena holds and what the *)
(* answer accepted before it.                                              *)
RECURSIVE Accepted(_, _, _)
Accepted(pages, offs, i) ==
    IF i = 0 THEN {}
    ELSE LET before == Accepted(pages, offs, i - 1)
             a == pages[i][1]
             l == pages[i][2]
             o == offs[i]
             prior == {r[2] : r \in {x \in before : x[1] = a}}
         IN IF Within(a, o, l)
               /\ ("NoFit" \in Hazards \/ Free(a, o, l, prior))
            THEN before \cup {<<a, Range(o, l, NONE)>>}
            ELSE before

(* The allocator's offsets for the open `allocate` question. A block every *)
(* page of which is accepted is placed; otherwise its pages are undone,    *)
(* and the episode asks `migrate` after a first question and ends short    *)
(* after a second.                                                         *)
Answer ==
    /\ question.kind = "allocate"
    (* An offset of `Cells` stands for none: no room, or a page left out.   *)
    /\ \E offs \in [1 .. Len(question.pages) -> 0 .. Cells] :
         LET acc == Accepted(question.pages, offs, Len(question.pages))
             whole == Cardinality(acc) = Len(question.pages)
             b == question.block
         IN /\ held' = IF whole
                       THEN [a \in Arenas |-> held[a] \cup
                               {Range(x[2].off, x[2].len, Live(b)) : x \in {y \in acc : y[1] = a}}]
                       ELSE held
            /\ freed' = IF whole THEN {} ELSE {Place(x[1], x[2].off, x[2].len) : x \in acc}
            /\ IF whole \/ question.second
               THEN question' = Idle /\ UNCHANGED nextId
               ELSE /\ nextId <= MaxId
                    /\ question' = [kind |-> "migrate", id |-> nextId, block |-> b,
                                    pages |-> question.pages]
                    /\ nextId' = nextId + 1
    /\ UNCHANGED <<completed, writers, flights, size, reached, copying>>

(* The allocator's moves for the open `migrate` question: at most one, from *)
(* a live page that does not move, to a tier or to free cells of an arena  *)
(* at the page's alignment. The ledger refuses any other.                  *)
Migrated ==
    /\ question.kind = "migrate"
    /\ \E accept \in BOOLEAN :
         \/ /\ ~accept
            /\ UNCHANGED <<held, flights, nextId>>
            /\ IF question.block = NONE
               THEN question' = Idle
               ELSE question' = [kind |-> "allocate", id |-> question.id, block |-> question.block,
                                 pages |-> question.pages, second |-> TRUE]
         \/ /\ accept
            /\ nextId <= MaxId
            /\ \E src \in Arenas, r \in UNION {held[x] : x \in Arenas},
                  to \in (Arenas \X (0 .. Cells - 1)) \cup {<<"tier", 0>>} :
                 /\ r \in held[src]
                 /\ r.hold.kind = "live"
                 /\ Place(src, r.off, r.len) \notin Sources
                 /\ to[1] # "tier" => Within(to[1], to[2], r.len) /\ Free(to[1], to[2], r.len, {})
                 /\ LET f == [id |-> nextId, block |-> r.hold.block,
                              from |-> PlaceOf(src, r),
                              to |-> IF to[1] = "tier" THEN Tier ELSE Place(to[1], to[2], r.len),
                              after |-> writers, released |-> Unreleased]
                    IN /\ flights' = flights \cup {f}
                       /\ held' = IF to[1] = "tier" THEN held
                                  ELSE IF "EarlyMove" \in Hazards
                                  THEN [held EXCEPT ![to[1]] = @ \cup {Range(to[2], r.len, Live(f.block))}]
                                  ELSE [held EXCEPT ![to[1]] = @ \cup {Range(to[2], r.len, Moving(nextId))}]
                 /\ nextId' = nextId + 1
            /\ question' = IF question.block = NONE THEN Idle
                           ELSE [kind |-> "waiting", block |-> question.block,
                                 pages |-> question.pages, flight |-> nextId]
    /\ freed' = {}
    /\ UNCHANGED <<completed, writers, size, reached, copying>>

(* A move ended, `ok` or not, with the stamp of the last batch launched    *)
(* with the page's old place. A move that ended well was carried with that *)
(* batch, a batch launched: its copy runs on the device from then on, and  *)
(* has run once `completed` reached the batch (unless "UnawaitedCopy").    *)
Finish ==
    /\ \E f \in flights, ok \in BOOLEAN, after \in 0 .. MaxStamp :
         /\ ok => after <= writers
         /\ copying' = IF ok /\ ("UnawaitedCopy" \in Hazards \/ after > completed)
                       THEN copying \cup {[from |-> f.from, to |-> f.to, at |-> after]}
                       ELSE copying
         /\ LET readers == IF f.released = Unreleased THEN after ELSE Max(after, f.released)
                retire == ok \/ f.released # Unreleased
                src == f.from
                srcRange == Range(src.off, src.len, Live(f.block))
                dstHold == IF ok /\ f.released = Unreleased THEN Live(f.block) ELSE Retired(readers)
            IN /\ flights' = flights \ {f}
               /\ held' = [a \in Arenas |->
                    LET s1 == IF retire /\ a = src.arena
                              THEN (held[a] \ {srcRange}) \cup {Range(src.off, src.len, Retired(readers))}
                              ELSE held[a]
                    IN IF f.to # Tier /\ a = f.to.arena
                       THEN LET d == {r \in s1 : r.off = f.to.off /\ r.len = f.to.len}
                            IN IF ok THEN (s1 \ d) \cup {Range(f.to.off, f.to.len, dstHold)}
                               ELSE s1 \ d
                       ELSE s1]
               /\ freed' = IF ~ok /\ f.to # Tier THEN {f.to} ELSE {}
               /\ question' = IF question.kind = "waiting" /\ question.flight = f.id
                              THEN [kind |-> "allocate", id |-> question.flight, block |-> question.block,
                                    pages |-> question.pages, second |-> TRUE]
                              ELSE question
    /\ UNCHANGED <<completed, writers, nextId, size, reached>>

(* The block gives its pages up; `after` is the stamp of the last batch    *)
(* that may read them. A page that moves is marked and waits for the move. *)
Release ==
    /\ \E b \in Blocks, after \in writers .. MaxStamp :
         /\ LiveOf(b) # {}
         /\ held' = [a \in Arenas |->
              {IF r.hold = Live(b) /\ Place(a, r.off, r.len) \notin Sources
               THEN Range(r.off, r.len, Retired(after)) ELSE r : r \in held[a]}]
         /\ flights' = {IF f.block = b /\ f.released = Unreleased THEN [f EXCEPT !.released = after] ELSE f
                        : f \in flights}
    /\ freed' = {}
    /\ UNCHANGED <<completed, writers, question, nextId, size, reached, copying>>

(* The device runs the copy of a move that ended well: it reads its source *)
(* and writes its destination no more.                                      *)
Copied ==
    /\ \E c \in copying : copying' = copying \ {c}
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, flights, question, nextId, size, reached>>

(* A batch ends: every retired range whose readers' stamp it reaches        *)
(* returns; with no question open, the allocator is asked for its moves.   *)
(* It ends once the device ran the copies of the moves carried with it     *)
(* (unless "UnawaitedCopy").                                               *)
Advance ==
    /\ completed < writers
    /\ "UnawaitedCopy" \in Hazards \/ \A c \in copying : c.at > completed + 1
    /\ completed' = completed + 1
    /\ LET due(r) == r.hold.kind = "retired" /\ ("EarlyFree" \in Hazards \/ r.hold.at <= completed + 1)
       IN /\ held' = [a \in Arenas |-> {r \in held[a] : ~due(r)}]
          /\ freed' = UNION {{PlaceOf(a, r) : r \in {x \in held[a] : due(x)}} : a \in Arenas}
    /\ IF IsIdle /\ nextId <= MaxId
       THEN /\ question' = [kind |-> "migrate", id |-> nextId, block |-> NONE, pages |-> <<>>]
            /\ nextId' = nextId + 1
       ELSE UNCHANGED <<question, nextId>>
    /\ UNCHANGED <<writers, flights, size, reached, copying>>

(* The pool reads a word the ledger holds again, at the end of an input   *)
(* that gave pages up (`BufferPool::return_due`): no word rises, every     *)
(* retired range whose readers' stamp is reached returns, and nothing is   *)
(* asked of the allocator. A page given up under stamps already reached   *)
(* (no batch reads it) returns at once, not at the next batch's end.      *)
Return ==
    /\ LET due(r) == r.hold.kind = "retired" /\ ("EarlyFree" \in Hazards \/ r.hold.at <= completed)
       IN /\ \E a \in Arenas : \E r \in held[a] : due(r)
          /\ held' = [a \in Arenas |-> {r \in held[a] : ~due(r)}]
          /\ freed' = UNION {{PlaceOf(a, r) : r \in {x \in held[a] : due(x)}} : a \in Arenas}
    /\ UNCHANGED <<completed, writers, flights, question, nextId, size, reached, copying>>

(* The quota of an arena changed: it takes the new size when no range it   *)
(* holds reaches past it, and keeps its size otherwise.                    *)
Resize ==
    /\ \E a \in Arenas, n \in Sizes \cup {Cells} :
         size' = [size EXCEPT ![a] =
                    IF "EarlyShrink" \in Hazards \/ \A r \in held[a] : r.off + r.len <= n
                    THEN n ELSE @]
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, flights, question, nextId, reached, copying>>

Next == Step \/ Answer \/ Migrated \/ Finish \/ Release \/ Copied \/ Advance \/ Return \/ Resize

Spec == Init /\ [][Next]_vars

---------------------------------------------------------------------------
(* I1: the held ranges of an arena are pairwise apart, inside its size,   *)
(* aligned.                                                                *)
I1 ==
    \A a \in Arenas : \A r \in held[a] :
        /\ Within(a, r.off, r.len)
        /\ \A s \in held[a] : s # r => Apart(s, r.off, r.len)

(* One holder: a place is held by one range, and a live range by one block. *)
OneHolder ==
    \A a \in Arenas : \A r, s \in held[a] :
        (r.off = s.off /\ r.len = s.len) => r = s

(* A move's source is its block's live page, its destination held for it.  *)
MovesHeld ==
    \A f \in flights :
        /\ Range(f.from.off, f.from.len, Live(f.block)) \in held[f.from.arena]
        /\ f.to # Tier => Range(f.to.off, f.to.len, Moving(f.id)) \in held[f.to.arena]

(* A live page belongs to a block below the reach a step stated for its   *)
(* class: no class grows past its own reach.                               *)
WithinReach ==
    \A b \in Blocks : LiveOf(b) # {} => IndexOf[b] < reached[ClassOf[b]]

(* A `Deallocate` names free places.                                       *)
DeallocFree == \A p \in freed : FreePlace(p)

(* I2 and deferred release, as properties of every step:                   *)
(*   a retired range returns only once its readers' stamp is reached;      *)
(*   a range is placed only in cells no range held before the step meets. *)
ReturnedAfterReaders ==
    [][\A a \in Arenas : \A r \in held[a] :
         (r.hold.kind = "retired" /\ r \notin held'[a]) => r.hold.at <= completed']_vars

(* A move's copy and returned ranges, as a property of every step: no step *)
(* returns the source or the destination of a move's copy the device has   *)
(* not run, so no allocator places them again while the copy reads or      *)
(* writes them.                                                            *)
ReturnedAfterCopy ==
    [][\A c \in copying : c.from \notin freed' /\ c.to \notin freed']_vars

PlacedInFree ==
    [][\A a \in Arenas : \A r \in held'[a] :
         (~\E s \in held[a] : s.off = r.off /\ s.len = r.len) => \A s \in held[a] : Apart(s, r.off, r.len)]_vars

(* I3: a move's destination becomes its block's page only when the move   *)
(* ends well, its source then retired; a live page turns only by its       *)
(* block's release or its move's end, and never into another block's.     *)
RepointedOnEnd ==
    [][\A a \in Arenas : \A r \in held'[a] :
         (r.hold.kind = "live" /\ \E s \in held[a] : s.off = r.off /\ s.len = r.len /\ s.hold.kind = "moving")
         => \E f \in flights : f.to = PlaceOf(a, r) /\ f.released = Unreleased /\ \A g \in flights' : g.id # f.id]_vars

LiveKeepsItsBlock ==
    [][\A a \in Arenas : \A r \in held[a] : \A s \in held'[a] :
         (r.hold.kind = "live" /\ s.off = r.off /\ s.len = r.len /\ s.hold.kind = "live")
         => s.hold.block = r.hold.block]_vars

(* A move carries the stamp of the last batch stated to write the owner's  *)
(* pages.                                                                  *)
MoveAfterWriters ==
    [][\A f \in flights' : (\A g \in flights : g.id # f.id) => f.after = writers]_vars
=============================================================================
