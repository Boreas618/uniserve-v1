----------------------------- MODULE ArenaLease -----------------------------
(* The lease of an arena ledger (core/src/buffer_pool/arena/mod.rs, pages.rs,  *)
(* sessions.rs): one ledger per arena, whichever sessions name it, and the *)
(* right to place its pages lent to one principal at a time, the lessee.   *)
(*                                                                         *)
(* A principal is a session's queue pair. Every principal that opens a     *)
(* layout naming the arena maps it: its tables name the pages of its own   *)
(* blocks, which its batches read and write. The first principal to open   *)
(* it, or the first after the lessee's session closed, is granted the      *)
(* lease at its admission; another takes it by `Lease` (a promotion: a     *)
(* standby after the serving engine, a target at its switch, the previous *)
(* epoch at a rollback). Only the lessee's allocator answers: a step of   *)
(* any principal that maps the arena asks the ledger, which asks the       *)
(* lessee's allocator. The ledger keeps names: the principals whose       *)
(* tables name a block's pages. A block is fixed while a principal other   *)
(* than the lessee names it, and no move of a fixed block starts: only the *)
(* workers of the lessee repoint tables when a move ends. A step of       *)
(* another principal names the block it asks pages for (the previous      *)
(* lessee steps its running requests while it drains). `Lease` revokes    *)
(* the previous lessee's loan: its open question is withdrawn (its        *)
(* demands end short, a later answer to it names no question open), and,  *)
(* while its session is open, the previous lessee names every block live  *)
(* at that moment, since its tables may name their pages. The close of a  *)
(* session takes its names away. A block is released by the principal    *)
(* that owns it, whoever holds the lease, and the close of a session      *)
(* releases its blocks; a closed lessee holds the lease until another     *)
(* principal opens the arena or takes it. The ledger keeps the names of a *)
(* released page set, whose number no step uses again; the model, whose   *)
(* blocks are used again, drops them with the block's last reference.     *)
(*                                                                         *)
(* The ledger's own checks are those of `Arena`: every offset against I1,  *)
(* retired bytes until their readers' stamp, a move's destination until   *)
(* its end. With a name in `Hazards`, a rule of the lease is left out:     *)
(*   "SecondLedger"  a principal that opens the arena while another holds  *)
(*                   its lease gets a ledger of its own over the same      *)
(*                   bytes: its steps ask its own allocator, whose offsets *)
(*                   are checked against its own blocks alone;             *)
(*   "ForeignMove"   the lessee may move the page of a fixed block;        *)
(*   "KeepQuestion"  `Lease` leaves the previous lessee's question open,   *)
(*                   and the previous lessee's allocator may still answer  *)
(*                   it;                                                   *)
(*   "ForeignStep"   a step of a principal that does not hold the lease    *)
(*                   does not name the block it asks pages for;            *)
(*   "ResumeToLessee" a pool resumed from its image hands the token of     *)
(*                   every move in flight to the lessee, not to the        *)
(*                   principal whose allocator named it;                   *)
(*   "PinMovable"    a principal that does not hold the lease does not     *)
(*                   name the block it pins;                               *)
(*   "PinMoving"     a principal pins a block a page of which another      *)
(*                   principal's workers move;                             *)
(*   "StaleCarriedAfterLease" retiring a move source after lease handover  *)
(*                   notifies only the new lessee, leaving the previous    *)
(*                   mover's carried mapping stale when the offset reuses. *)
(*                                                                         *)
(* A principal pins a live block (a prefix hit of a key another session,  *)
(* or itself, published): its tables name the block's pages, and the     *)
(* block lives until its owner and every pinning principal let it go. A   *)
(* principal that does not hold the lease names the block it pins, and no *)
(* principal pins a block whose page another principal's workers move:    *)
(* only the moving principal's tables are repointed.                      *)
(*                                                                         *)
(* A move is carried out by the workers of the principal whose allocator  *)
(* named it (`by`): they hold its token, copy the page, repoint their     *)
(* own tables and report its end, which reaches the ledger by the move's  *)
(* number whoever holds the lease by then. A pool resumed from its image  *)
(* (`Resume`) hands each token back to that principal, and the close of   *)
(* its session ends each move it carries unfinished: the destination is   *)
(* released and the source kept, or retired with its block.              *)
EXTENDS Arena

CONSTANTS Principals  \* the sessions' queue pairs that may name the arena

VARIABLES lessee,     \* the principal whose allocator answers, or NONE before any opened
          opened,     \* the principals whose sessions are open and name the arena
          ownerOf,    \* each block's principal: whose tables name its pages
          named,      \* per principal, the <<block, place>> pairs its tables name
          names,      \* per block, the principals whose tables name its pages, as the ledger keeps them
          asker,      \* the principal whose step asked the open question
          answerer,   \* the principal whose allocator answers the open question
          pinned,     \* per principal, the <<block, place>> pairs its tables name for blocks it pins
          carried,    \* per principal, move source places carried in its tables awaiting retirement
          retMover    \* retired move sources whose mover must be notified upon deallocation

leaseVars == <<lessee, opened, ownerOf, named, names, asker, answerer, pinned, carried, retMover>>
allVars == <<vars, leaseVars>>

LTypeOK ==
    /\ TypeOK
    /\ lessee \in Principals \cup {NONE}
    /\ opened \subseteq Principals
    /\ ownerOf \in [Blocks -> Principals \cup {NONE}]
    /\ names \in [Blocks -> SUBSET Principals]
    /\ asker \in Principals \cup {NONE}
    /\ answerer \in Principals \cup {NONE}
    /\ \A p \in Principals : \A pl \in carried[p] :
         pl.arena \in Arenas /\ pl.off \in 0 .. Cells - 1 /\ pl.len \in Lengths
    /\ \A m \in retMover :
         m.place.arena \in Arenas /\ m.place.off \in 0 .. Cells - 1
           /\ m.place.len \in Lengths /\ m.mover \in Principals

LInit ==
    /\ Init
    /\ lessee = NONE
    /\ opened = {}
    /\ ownerOf = [b \in Blocks |-> NONE]
    /\ named = [p \in Principals |-> {}]
    /\ names = [b \in Blocks |-> {}]
    /\ asker = NONE
    /\ answerer = NONE
    /\ pinned = [p \in Principals |-> {}]
    /\ carried = [p \in Principals |-> {}]
    /\ retMover = {}

(* Retires carried move-source notifications when `dealloc` places return. *)
(* Under the design, both the current lessee and every open previous mover *)
(* recorded in `retMover` clear their carried entry (`pages.rs:843`).      *)
(* Under `"StaleCarriedAfterLease"`, only the current lessee is notified.  *)
RetireCarried(dealloc) ==
    /\ carried' = [p \in Principals |->
         IF p = lessee
         THEN carried[p] \ dealloc
         ELSE IF "StaleCarriedAfterLease" \in Hazards
         THEN carried[p]
         ELSE carried[p] \ {m.place : m \in {x \in retMover : x.mover = p /\ x.place \in dealloc}}]
    /\ retMover' = {m \in retMover : m.place \notin dealloc}

(* A principal's own blocks: their ranges are the ones its ledger checks  *)
(* an offset against when it has a ledger of its own ("SecondLedger").     *)
OwnHeld(p, a) == {r \in held[a] : r.hold.kind = "live" /\ ownerOf[r.hold.block] = p}

(* The principals that pin block `b`, and every place principal `p`'s     *)
(* tables name: its own blocks' and the blocks it pins.                    *)
Pinners(b) == {q \in Principals : \E x \in pinned[q] : x[1] = b}
Tables(p) == named[p] \cup pinned[p]

(* The last reference to block `b` goes, its readers' stamp `after`: its  *)
(* live pages are retired, but for a page that moves, which its move's    *)
(* end retires, marked with the stamp.                                     *)
DroppedHeld(b, after) ==
    [a \in Arenas |-> {IF r.hold = Live(b) /\ Place(a, r.off, r.len) \notin Sources
                       THEN Range(r.off, r.len, Retired(after)) ELSE r : r \in held[a]}]
DroppedFlights(b, after) ==
    {IF f.block = b /\ f.released = Unreleased THEN [f EXCEPT !.released = after] ELSE f : f \in flights}

(* Block `b` is fixed: a principal other than the lessee names it.        *)
Fixed(b) == \E q \in names[b] : q # lessee

(* Principal `p` names block `b` from now on.                              *)
Named(b, p) == [names EXCEPT ![b] = @ \cup {p}]

(* The pages the answer `offs` places, as `Accepted` states them, checked *)
(* against `against[a]` in each arena `a`.                                 *)
RECURSIVE AcceptedIn(_, _, _, _)
AcceptedIn(pages, offs, i, against) ==
    IF i = 0 THEN {}
    ELSE LET before == AcceptedIn(pages, offs, i - 1, against)
             a == pages[i][1]
             l == pages[i][2]
             o == offs[i]
             prior == {r[2] : r \in {x \in before : x[1] = a}}
         IN IF Within(a, o, l) /\ (\A r \in against[a] : Apart(r, o, l)) /\ (\A r \in prior : Apart(r, o, l))
            THEN before \cup {<<a, Range(o, l, NONE)>>}
            ELSE before

(* The lease passes to `p`: the previous lessee's open question is         *)
(* withdrawn, its demands short (an answer to it names no question open   *)
(* from now on), and while its session is open the previous lessee names  *)
(* every block live now.                                                   *)
Handover(p) ==
    /\ lessee' = p
    /\ names' = IF lessee \in opened
                THEN [b \in Blocks |-> IF LiveOf(b) # {} THEN names[b] \cup {lessee} ELSE names[b]]
                ELSE names
    /\ IF "KeepQuestion" \in Hazards
       THEN UNCHANGED <<question, asker, answerer>>
       ELSE /\ question' = Idle
            /\ asker' = NONE
            /\ answerer' = NONE

(* A session opens a layout naming the arena. It is granted the lease when *)
(* no principal held it or the lessee's session closed (the evidence of   *)
(* its end); otherwise it maps the arena and places nothing.              *)
Open(p) ==
    /\ p \notin opened
    /\ opened' = opened \cup {p}
    /\ IF lessee = NONE \/ lessee \notin opened
       THEN Handover(p)
       ELSE UNCHANGED <<lessee, names, question, asker, answerer>>
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, flights, nextId, size, reached, ownerOf, named, pinned, copying, carried, retMover>>

(* `Lease`: an open principal that maps the arena takes the lease (a      *)
(* promotion), from a lessee whose session is open or closed.              *)
Lease(p) ==
    /\ p \in opened
    /\ p # lessee
    /\ Handover(p)
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, flights, nextId, size, reached, opened, ownerOf, named, pinned, copying, carried, retMover>>

(* A session closes: it lets go of every block it owns or pins, and each  *)
(* block it held the last reference to is released under the last batch   *)
(* stated (its batches all ended with it, and the readers' stamp is still *)
(* waited for); its tables are gone. Every move it carries ends        *)
(* unfinished (its token's holder is gone): its destination is released, *)
(* and its source is retired when its block is released, now or before,  *)
(* and kept otherwise. A lessee that closes keeps the lease, which no      *)
(* allocator answers until another principal opens the arena or takes it. *)
(* Its names go, and so do those of each block released. A question its   *)
(* step asked stays open to the lessee's allocator, but the pool waits for *)
(* its pages no more: they are no session's (a principal that opens again *)
(* is a new session), and the answer's pages return to the allocator.     *)
Close(p) ==
    /\ p \in opened
    /\ opened' = opened \ {p}
    /\ LET mine == {b \in Blocks : ownerOf[b] = p}
           last == {b \in mine \cup {x[1] : x \in pinned[p]} : ownerOf[b] \in {p, NONE} /\ Pinners(b) \subseteq {p}}
           rel(f) == IF f.block \in last /\ f.released = Unreleased
                     THEN [f EXCEPT !.released = writers] ELSE f
           ending == {f \in flights : f.by = p}
           kept == flights \ ending
           endingIds == {f.id : f \in ending}
           keptSources == {f.from : f \in kept}
           endsAt(a, r) == {f \in ending : f.from = PlaceOf(a, r)}
           stays(a, r) == ~(r.hold.kind = "moving" /\ r.hold.at \in endingIds)
       IN /\ held' = [a \in Arenas |->
                {IF r.hold.kind = "live" /\ endsAt(a, r) # {}
                 THEN LET f == rel(CHOOSE g \in endsAt(a, r) : TRUE)
                      IN IF f.released # Unreleased THEN Range(r.off, r.len, Retired(f.released)) ELSE r
                 ELSE IF r.hold.kind = "live" /\ r.hold.block \in last /\ PlaceOf(a, r) \notin keptSources
                 THEN Range(r.off, r.len, Retired(writers))
                 ELSE r
                 : r \in {x \in held[a] : stays(a, x)}}]
          /\ flights' = {rel(f) : f \in kept}
          /\ freed' = {f.to : f \in {g \in ending : g.to # Tier}}
          /\ question' = IF question.kind = "waiting" /\ question.flight \in endingIds
                         THEN [kind |-> "allocate", id |-> question.flight, block |-> question.block,
                               pages |-> question.pages, second |-> TRUE]
                         ELSE question
          /\ ownerOf' = [b \in Blocks |-> IF b \in mine THEN NONE ELSE ownerOf[b]]
          /\ names' = [b \in Blocks |-> IF b \in last THEN {} ELSE names[b] \ {p}]
    /\ named' = [named EXCEPT ![p] = {}]
    /\ pinned' = [pinned EXCEPT ![p] = {}]
    /\ carried' = [carried EXCEPT ![p] = {}]
    /\ retMover' = {m \in retMover : m.mover # p}
    /\ asker' = IF asker = p THEN NONE ELSE asker
    /\ UNCHANGED <<completed, writers, nextId, size, reached, lessee, answerer, copying>>

(* A step of principal `p`'s group: its batch writes its pages, and it    *)
(* asks pages for a block when no question is open. The ledger asks the   *)
(* lessee's allocator; another principal names the block of its step from *)
(* now on. With "SecondLedger", a principal that does not hold the lease  *)
(* asks its own allocator.                                                 *)
LStep(p) ==
    /\ p \in opened
    /\ Step
    /\ IF question' # question
       THEN /\ asker' = p
            /\ answerer' = IF "SecondLedger" \in Hazards THEN p ELSE lessee
            /\ \A b \in Blocks : question'.block = b => ownerOf[b] \in {NONE, p}
            /\ names' = IF p # lessee /\ "ForeignStep" \notin Hazards /\ "SecondLedger" \notin Hazards
                        THEN Named(question'.block, p)
                        ELSE names
       ELSE UNCHANGED <<asker, answerer, names>>
    /\ UNCHANGED <<lessee, opened, ownerOf, named, pinned, carried, retMover>>

(* The allocator of the principal the open question was asked of answers  *)
(* it, while that principal's session is open. Its offsets are checked     *)
(* against the arena's ledger, which holds every principal's ranges; with *)
(* "SecondLedger", the asker's own ledger holds its own ranges alone. The  *)
(* placed block is the asker's, whose tables name the new pages. The pool *)
(* waits for no page set of a question whose asker closed, and no table   *)
(* names its pages: the pool releases them as they are placed, with no    *)
(* reader, so they return to the allocator at once, as an undone answer's *)
(* do.                                                                     *)
LAnswer ==
    /\ question.kind = "allocate"
    /\ answerer \in opened
    /\ \E offs \in [1 .. Len(question.pages) -> 0 .. Cells] :
         LET against == IF "SecondLedger" \in Hazards
                        THEN [a \in Arenas |-> OwnHeld(asker, a)]
                        ELSE held
             acc == AcceptedIn(question.pages, offs, Len(question.pages), against)
             whole == Cardinality(acc) = Len(question.pages)
             b == question.block
             places == {Place(x[1], x[2].off, x[2].len) : x \in acc}
             kept == whole /\ asker \in opened
         IN /\ held' = IF kept
                       THEN [a \in Arenas |-> held[a] \cup
                               {Range(x[2].off, x[2].len, Live(b)) : x \in {y \in acc : y[1] = a}}]
                       ELSE held
            /\ freed' = IF kept THEN {} ELSE places
            /\ ownerOf' = IF kept THEN [ownerOf EXCEPT ![b] = asker] ELSE ownerOf
            /\ named' = IF kept
                        THEN [named EXCEPT ![asker] = @ \cup {<<b, pl>> : pl \in places}]
                        ELSE named
            /\ IF whole \/ question.second
               THEN /\ question' = Idle /\ UNCHANGED nextId
                    /\ asker' = NONE /\ answerer' = NONE
               ELSE /\ nextId <= MaxId
                    /\ question' = [kind |-> "migrate", id |-> nextId, block |-> b,
                                    pages |-> question.pages]
                    /\ nextId' = nextId + 1
                    /\ UNCHANGED <<asker, answerer>>
    /\ UNCHANGED <<completed, writers, flights, size, reached, lessee, opened, names, pinned, copying, carried, retMover>>

(* The lessee's allocator answers the open `migrate` question with at most *)
(* one move of a live page that does not move, of a block that is not     *)
(* fixed (with "ForeignMove", of any live page). The move is carried out by the       *)
(* workers of the principal that answered: they repoint its tables.       *)
LMigrated ==
    /\ question.kind = "migrate"
    /\ answerer \in opened
    /\ \E accept \in BOOLEAN :
         \/ /\ ~accept
            /\ UNCHANGED <<held, flights, nextId>>
            /\ IF question.block = NONE
               THEN question' = Idle /\ asker' = NONE /\ answerer' = NONE
               ELSE /\ question' = [kind |-> "allocate", id |-> question.id, block |-> question.block,
                                    pages |-> question.pages, second |-> TRUE]
                    /\ UNCHANGED <<asker, answerer>>
         \/ /\ accept
            /\ nextId <= MaxId
            /\ \E src \in Arenas, r \in UNION {held[x] : x \in Arenas},
                  to \in (Arenas \X (0 .. Cells - 1)) \cup {<<"tier", 0>>} :
                 /\ r \in held[src]
                 /\ r.hold.kind = "live"
                 /\ "ForeignMove" \in Hazards \/ ~Fixed(r.hold.block)
                 /\ Place(src, r.off, r.len) \notin Sources
                 /\ to[1] # "tier" => Within(to[1], to[2], r.len) /\ Free(to[1], to[2], r.len, {})
                 /\ LET f == [id |-> nextId, block |-> r.hold.block,
                              from |-> PlaceOf(src, r),
                              to |-> IF to[1] = "tier" THEN Tier ELSE Place(to[1], to[2], r.len),
                              after |-> writers, released |-> Unreleased, by |-> answerer]
                    IN /\ flights' = flights \cup {f}
                       /\ held' = IF to[1] = "tier" THEN held
                                  ELSE [held EXCEPT ![to[1]] = @ \cup {Range(to[2], r.len, Moving(nextId))}]
                 /\ nextId' = nextId + 1
            /\ IF question.block = NONE
               THEN question' = Idle /\ asker' = NONE /\ answerer' = NONE
               ELSE /\ question' = [kind |-> "waiting", block |-> question.block,
                                    pages |-> question.pages, flight |-> nextId]
                    /\ UNCHANGED <<asker, answerer>>
    /\ freed' = {}
    /\ UNCHANGED <<completed, writers, size, reached, lessee, opened, ownerOf, named, names, pinned, copying, carried, retMover>>

(* A move ends: the workers of the principal that carries it, whose       *)
(* session is open, report its end by its number, and repoint their own  *)
(* tables, for the blocks it owns and those it pins, when it ended well   *)
(* (to its destination, or to none for a tier); no other principal's     *)
(* tables change.                                                          *)
LFinish ==
    /\ \E f \in flights :
         /\ f.by \in opened
         /\ Finish
         /\ f \notin flights'
         /\ LET src == Range(f.from.off, f.from.len, Live(f.block))
                repoint(s) ==
                    LET moved == {x \in s : x[1] = f.block /\ x[2] = f.from}
                        arrived == IF f.to # Tier /\ moved # {} THEN {<<f.block, f.to>>} ELSE {}
                    IN (s \ moved) \cup arrived
            IN IF src \in held'[f.from.arena]
               THEN UNCHANGED <<named, pinned, carried, retMover>>
               ELSE /\ named' = [named EXCEPT ![f.by] = repoint(@)]
                    /\ pinned' = [pinned EXCEPT ![f.by] = repoint(@)]
                    /\ IF f.to # Tier /\ f.to \notin freed'
                       THEN /\ carried' = [carried EXCEPT ![f.by] = @ \cup {f.from}]
                            /\ retMover' = retMover \cup {[place |-> f.from, mover |-> f.by]}
                       ELSE UNCHANGED <<carried, retMover>>
    /\ UNCHANGED <<lessee, opened, ownerOf, names, asker, answerer>>

(* The principal that owns a block lets it go, whoever holds the lease:   *)
(* its tables name its pages no more. The block's pages are released, and *)
(* its names go, when no principal pins it; they stay its live pages      *)
(* otherwise.                                                              *)
LRelease ==
    /\ \E b \in Blocks, after \in writers .. MaxStamp :
         /\ LiveOf(b) # {}
         /\ ownerOf[b] \in opened
         /\ named' = [named EXCEPT ![ownerOf[b]] = {x \in @ : x[1] # b}]
         /\ ownerOf' = [ownerOf EXCEPT ![b] = NONE]
         /\ IF Pinners(b) = {}
            THEN /\ held' = DroppedHeld(b, after)
                 /\ flights' = DroppedFlights(b, after)
                 /\ names' = [names EXCEPT ![b] = {}]
            ELSE UNCHANGED <<held, flights, names>>
    /\ freed' = {}
    /\ UNCHANGED <<completed, writers, question, nextId, size, reached, lessee, opened, asker, answerer, pinned,
                   copying, carried, retMover>>

(* Principal `q` pins a live block that the owner or a pin still holds:   *)
(* its tables name the block's pages as they are. A principal that does   *)
(* not hold the lease names the block from now on (with "PinMovable", it  *)
(* does not), and no page of the block moves by another principal's       *)
(* workers (with "PinMoving", one may).                                   *)
Pin(q) ==
    /\ q \in opened
    /\ \E b \in Blocks :
         /\ LiveOf(b) # {}
         /\ ownerOf[b] # NONE \/ Pinners(b) # {}
         /\ "PinMoving" \in Hazards \/ \A f \in flights : f.block = b => f.by = q
         /\ pinned' = [pinned EXCEPT ![q] = @ \cup {<<b, PlaceOf(x[1], x[2])>> : x \in LiveOf(b)}]
         /\ names' = IF q # lessee /\ "PinMovable" \notin Hazards THEN Named(b, q) ELSE names
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, flights, question, nextId, size, reached,
                   lessee, opened, ownerOf, named, asker, answerer, copying, carried, retMover>>

(* Principal `q` lets a block it pins go: its tables name it no more. The *)
(* block's pages are released, and its names go, when no owner and no     *)
(* other pin holds it.                                                     *)
Unpin(q) ==
    /\ \E b \in Blocks, after \in writers .. MaxStamp :
         /\ \E x \in pinned[q] : x[1] = b
         /\ pinned' = [pinned EXCEPT ![q] = {x \in @ : x[1] # b}]
         /\ IF ownerOf[b] = NONE /\ Pinners(b) = {q}
            THEN /\ held' = DroppedHeld(b, after)
                 /\ flights' = DroppedFlights(b, after)
                 /\ names' = [names EXCEPT ![b] = {}]
            ELSE UNCHANGED <<held, flights, names>>
    /\ freed' = {}
    /\ UNCHANGED <<completed, writers, question, nextId, size, reached, lessee, opened, ownerOf, named,
                   asker, answerer, copying, carried, retMover>>

(* A batch ends: every retired range whose readers' stamp it reaches      *)
(* returns; with no question open and an open lessee, the lessee's        *)
(* allocator is asked for its moves. It ends once the device ran the       *)
(* copies of the moves carried with it (unless "UnawaitedCopy").           *)
LAdvance ==
    /\ completed < writers
    /\ "UnawaitedCopy" \in Hazards \/ \A c \in copying : c.at > completed + 1
    /\ completed' = completed + 1
    /\ LET due(r) == r.hold.kind = "retired" /\ r.hold.at <= completed + 1
           dealloc == UNION {{PlaceOf(a, r) : r \in {x \in held[a] : due(x)}} : a \in Arenas}
       IN /\ held' = [a \in Arenas |-> {r \in held[a] : ~due(r)}]
          /\ freed' = dealloc
          /\ RetireCarried(dealloc)
    /\ IF IsIdle /\ nextId <= MaxId /\ lessee \in opened
       THEN /\ question' = [kind |-> "migrate", id |-> nextId, block |-> NONE, pages |-> <<>>]
            /\ nextId' = nextId + 1
            /\ asker' = lessee
            /\ answerer' = lessee
       ELSE UNCHANGED <<question, nextId, asker, answerer>>
    /\ UNCHANGED <<writers, flights, size, reached, lessee, opened, ownerOf, named, names, pinned,
                   copying>>

LResize ==
    /\ Resize
    /\ UNCHANGED leaseVars

(* The device runs a move's copy (`Copied`).                                *)
LCopied ==
    /\ Copied
    /\ UNCHANGED leaseVars

(* The pool reads a word again at the end of an input that gave pages up:  *)
(* the retired ranges whose readers' stamp is reached return (`Return`).   *)
LReturn ==
    /\ Return
    /\ RetireCarried(freed')
    /\ UNCHANGED <<lessee, opened, ownerOf, named, names, asker, answerer, pinned>>

(* The pool is resumed from its image (a Storage Server's exec): the       *)
(* tokens of the moves in flight are held again, each for the principal   *)
(* whose allocator named the move, which the image states; with            *)
(* "ResumeToLessee", for the lessee.                                       *)
Resume ==
    /\ flights' = IF "ResumeToLessee" \in Hazards /\ lessee # NONE
                  THEN {[f EXCEPT !.by = lessee] : f \in flights}
                  ELSE flights
    /\ freed' = {}
    /\ UNCHANGED <<held, completed, writers, question, nextId, size, reached, copying>>
    /\ UNCHANGED leaseVars

LNext ==
    \/ \E p \in Principals : Open(p) \/ Lease(p) \/ Close(p) \/ LStep(p) \/ Pin(p) \/ Unpin(p)
    \/ LAnswer \/ LMigrated \/ LFinish \/ LRelease \/ LCopied \/ LAdvance \/ LReturn \/ LResize \/ Resume

LSpec == LInit /\ [][LNext]_allVars

---------------------------------------------------------------------------
(* Isolation: every place a principal's tables name, for one of its own  *)
(* blocks or a block it pins, is that block's live page in the ledger: no *)
(* move relocates a page a principal other than its carrier names. A      *)
(* principal's batches read and write only bytes that no other block      *)
(* holds and that no allocator may place again.                            *)
TablesHeld ==
    \A p \in Principals : \A x \in Tables(p) :
        \E r \in held[x[2].arena] :
            r.off = x[2].off /\ r.len = x[2].len /\ r.hold = Live(x[1])

(* Conservation: a block's pages are named by the tables of the one       *)
(* principal that owns it.                                                 *)
OneTable ==
    \A p, q \in Principals : \A x \in named[p] :
        p # q => \A y \in named[q] : x[1] # y[1]

(* A move of a live page is carried by the principal whose tables name    *)
(* its source: only that principal's workers repoint them at its end.     *)
MovedByTables ==
    \A f \in flights : f.released = Unreleased => <<f.block, f.from>> \in Tables(f.by)

(* Every move in flight is carried by a principal whose session is open:  *)
(* its end can reach the ledger, and its destination is released or       *)
(* becomes its block's page; a move whose carrier closed has ended.       *)
MovedByOpen ==
    \A f \in flights : f.by \in opened

(* Only the lessee's allocator answers a question the ledger has open.     *)
AnsweredByLessee ==
    question.kind \in {"allocate", "migrate"} => answerer = lessee

(* No move starts for a fixed block: a flight under a new number is of a  *)
(* block that was not fixed.                                               *)
NoFixedMove ==
    [][\A f \in flights' : f.id \notin {g.id : g \in flights} => ~Fixed(f.block)]_allVars

(* NoStaleCarryReuse: no open principal holds a live placed page at an     *)
(* offset whose earlier carried move entry has not yet been retired for    *)
(* that principal (`pages.rs:843` notifies previous mover before reuse).   *)
NoStaleCarryReuse ==
    \A p \in opened : \A x \in named[p] : x[2] \notin carried[p]
=============================================================================
