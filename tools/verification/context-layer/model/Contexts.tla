------------------------------ MODULE Contexts ------------------------------
(***************************************************************************)
(* The design model of the context layer of specs/design.md §6.2 to §6.4:  *)
(* the base's operations on the contexts a model declares, stated as       *)
(* actions over the blocks of the buffer pool.                             *)
(*                                                                         *)
(* A model declares each context of a request once: `append` (a step adds  *)
(* positions at the end, never changed once written) or `overwrite` (one   *)
(* value written in place by every step), with `window(n)` (positions      *)
(* older than n are not read again) and `content` (a position depends on   *)
(* the inputs of the call that wrote it alone). The base performs every    *)
(* operation by the declaration: it maps the shared positions a prefix's   *)
(* keys name when a request is admitted, adds private positions before a   *)
(* step, keeps the positions the step committed and drops the others,     *)
(* publishes appended blocks that filled, keeps a snapshot of overwritten  *)
(* contexts at a block boundary, drops positions outside a window, and     *)
(* releases a request's private positions and its references when it ends, *)
(* is preempted, its declaration changes, or the step it was computing is  *)
(* lost. A request that changes groups has its blocks moved.               *)
(*                                                                         *)
(* The buffer pool below is abstracted to its contract (P1 to P3 of the    *)
(* buffer pool model): a block is free, private (one request's, writable)  *)
(* or shared (keyed, read-only, held by any number of requests), lies in   *)
(* one group's memory, and each group holds at most `Cap` blocks. A        *)
(* block holds `B` positions of an appended context, or one value of an    *)
(* overwritten one in its first position. A position's content is the      *)
(* value the model's computation gives it, written as a tuple of the       *)
(* declaration's version, the context and what the position depends on:   *)
(* the token prefix through it, or for `content` the call's input alone.   *)
(* The model's sampling is the deterministic `NextToken`; a step may       *)
(* carry drafted tokens, and a draft stands only when it equals the token  *)
(* the model samples at the position before it (§5.2).                     *)
(*                                                                         *)
(* Each hazard is behaviour of an implementation that breaks one rule,     *)
(* switched on by its name in `Hazards`; the suite shows each violates     *)
(* the property stated for it, so no guard of the model is idle.           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Requests,    \* request identifiers
    Prompt,      \* [Requests -> Seq(tokens)]: each request's prompt
    Vocab,       \* the tokens a draft may propose
    NextToken(_),\* the token the model samples after a token sequence
    B,           \* positions per block
    MaxLen,      \* a request ends when its record holds this many tokens
    MaxDrafts,   \* drafted tokens a step may verify
    Contexts,    \* the contexts the model declares
    Kind,        \* [Contexts -> {"append", "overwrite"}]
    Window,      \* [Contexts -> Nat]: the window's positions; 0 for none
    ByContent,   \* [Contexts -> BOOLEAN]: whether `content` is declared
    Blocks,      \* the blocks of every group's memory
    Groups,      \* the groups a request may compute on
    Cap,         \* [Groups -> Nat]: the blocks a group's memory holds
    Home,        \* [Requests -> Groups]: where a request arrives
    MaxVersions, \* declarations the deployment's packages go through (a bound)
    MaxFaults,   \* steps lost to a trap of a package or a lost engine (a bound)
    MaxMoves,    \* changes of group (a bound)
    MaxPreempts, \* preemptions (a bound)
    Hazards      \* the hazards switched on

None == "none"     \* no block
Nothing == <<>>    \* no content in a position, no key

\* Block indices: block k holds positions (k-1)*B+1 .. k*B.
Indices == 1 .. ((MaxLen + B - 1) \div B)
Slots == 1 .. B
Appended == {c \in Contexts : Kind[c] = "append"}
Overwritten == {c \in Contexts : Kind[c] = "overwrite"}

Min(x, y) == IF x < y THEN x ELSE y
Max(S) == CHOOSE x \in S : \A y \in S : y <= x
Prefix(s, i) == SubSeq(s, 1, i)
BlockOf(i) == (i - 1) \div B + 1
SlotOf(i) == ((i - 1) % B) + 1

(***************************************************************************)
(* Contents and keys.                                                      *)
(***************************************************************************)

\* The content of position i of an appended context computed over the
\* token sequence s by the declaration of version v.
PosContent(v, c, s, i) ==
    IF ByContent[c] THEN <<v, c, <<s[i]>>>> ELSE <<v, c, Prefix(s, i)>>

\* The value of an overwritten context after the first d tokens of s.
StateAt(v, c, s, d) == <<v, c, Prefix(s, d)>>

\* A key carries the version of the declaration (the digest of the code that
\* writes the block, §5.4); `Versionless` leaves it out.
KeyVersion(v) == IF "Versionless" \in Hazards THEN 1 ELSE v

\* The key of block k of an appended context: the digest of the prefix
\* through it, or with `content` of the block's own inputs.
BlockKey(v, c, s, k) ==
    IF ByContent[c]
    THEN <<KeyVersion(v), c, "content", SubSeq(s, (k - 1) * B + 1, k * B)>>
    ELSE <<KeyVersion(v), c, "prefix", Prefix(s, k * B)>>

\* The key of the snapshot of an overwritten context at depth d.
SnapKey(v, c, s, d) == <<KeyVersion(v), c, "snapshot", Prefix(s, d)>>

\* What a key names: the content every block under it must hold.
KeyContent(key) ==
    LET v == key[1]  c == key[2]  form == key[3]  x == key[4] IN
    CASE form = "content" -> [j \in Slots |-> <<v, c, <<x[j]>>>>]
      [] form = "prefix" ->
            [j \in Slots |-> <<v, c, Prefix(x, Len(x) - B + j)>>]
      [] form = "snapshot" ->
            [j \in Slots |-> IF j = 1 THEN <<v, c, x>> ELSE Nothing]

Blank == [j \in Slots |-> Nothing]

VARIABLES
    phase,    \* [Requests -> {"waiting", "running", "done"}]
    rec,      \* [Requests -> Seq(tokens)]: the request record's committed tokens
    n,        \* [Requests -> Nat]: the positions a running request's contexts hold
    grp,      \* [Requests -> Groups]
    tab,      \* [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]: an
              \* appended context's block per index; an overwritten context's
              \* snapshot at depth k*B per index
    live,     \* [Requests -> [Contexts -> Blocks \cup {None}]]: an overwritten
              \* context's private value
    step,     \* [Requests -> step record, NoStep when none]: the step a request computes
    bstate,   \* [Blocks -> {"free", "private", "shared"}]
    bkey,     \* [Blocks -> key, Nothing when none]
    bval,     \* [Blocks -> [Slots -> content, Nothing when none]]
    bgrp,     \* [Blocks -> Groups \cup {None}]
    ver,      \* the version of the declaration the serving packages make
    faults, moves, preempts,
    ever,     \* every token prefix some request committed (history)
    seen      \* the behaviours reached, some by request (history, for the witnesses)

vars == <<phase, rec, n, grp, tab, live, step, bstate, bkey, bval, bgrp, ver,
          faults, moves, preempts, ever, seen>>
blockVars == <<bstate, bkey, bval, bgrp>>

(***************************************************************************)
(* Blocks.                                                                 *)
(***************************************************************************)

Holds(r, b) ==
    \/ \E c \in Contexts, k \in Indices : tab[r][c][k] = b
    \/ \E c \in Contexts : live[r][c] = b

HoldersOf(b) == {r \in Requests : Holds(r, b)}

Held(r) == ({tab[r][c][k] : c \in Contexts, k \in Indices}
                \cup {live[r][c] : c \in Contexts}) \ {None}

FreeBlocks == {b \in Blocks : bstate[b] = "free"}
Used(g) == Cardinality({b \in Blocks : bstate[b] # "free" /\ bgrp[b] = g})
Room(g, m) == Used(g) + m <= Cap[g] /\ Cardinality(FreeBlocks) >= m

\* The shared block of a group under a key; at most one exists (`Publish`
\* and `Move` map an existing one rather than add a second).
Lookup(g, key) ==
    {b \in Blocks : bstate[b] = "shared" /\ bgrp[b] = g /\ bkey[b] = key}
Found(g, key) == Lookup(g, key) # {}
TheBlock(g, key) == CHOOSE b \in Lookup(g, key) : TRUE

Injective(f) == \A x, y \in DOMAIN f : x # y => f[x] # f[y]

Empty == [c \in Contexts |-> [k \in Indices |-> None]]
NoLive == [c \in Contexts |-> None]
NoTab == [r \in Requests |-> Empty]

\* No step under way: a record of the same fields, so that steps compare.
NoStep == [on |-> FALSE, base |-> 0, top |-> 0, inputs |-> <<>>, fwd |-> FALSE,
           blk |-> [c \in Appended |-> [k \in Indices |-> None]]]

\* The blocks freed when a request gives up everything it holds: its private
\* blocks. Its shared blocks lose a holder and stay until reclaimed.
PrivateOf(r) == {b \in Held(r) : bstate[b] = "private"}

FreeState(S) == [b \in Blocks |-> IF b \in S THEN "free" ELSE bstate[b]]
FreeKey(S) == [b \in Blocks |-> IF b \in S THEN Nothing ELSE bkey[b]]
FreeVal(S) == [b \in Blocks |-> IF b \in S THEN Blank ELSE bval[b]]
FreeGrp(S) == [b \in Blocks |-> IF b \in S THEN None ELSE bgrp[b]]

\* A request gives up its contexts: it keeps its record and waits.
ReleaseAll(R) ==
    LET S == UNION {PrivateOf(r) : r \in R} IN
    /\ tab' = [r \in Requests |-> IF r \in R THEN Empty ELSE tab[r]]
    /\ live' = [r \in Requests |-> IF r \in R THEN NoLive ELSE live[r]]
    /\ bstate' = FreeState(S)
    /\ bkey' = FreeKey(S)
    /\ bval' = FreeVal(S)
    /\ bgrp' = FreeGrp(S)

(***************************************************************************)
(* Admission: the base looks the prefix up by the declaration.            *)
(***************************************************************************)

\* Whether context c of request r can start at depth d in group g: every
\* block of an appended context the window still reads at d is found by its
\* key; an overwritten context has its snapshot at d.
Reaches(r, g, c, d) ==
    IF Kind[c] = "append"
    THEN \A k \in 1 .. (d \div B) :
            (Window[c] = 0 \/ k * B > d - Window[c])
                => Found(g, BlockKey(ver, c, rec[r], k))
    ELSE d = 0 \/ Found(g, SnapKey(ver, c, rec[r], d))

Depths(r) == {d \in 0 .. (Len(rec[r]) - 1) : d % B = 0}
Deepest(r, g, c) == Max({d \in Depths(r) : Reaches(r, g, c, d)})

\* With several contexts the request starts from the deepest position every
\* one of them reaches. `MapDeepest` starts it where the deepest one reaches.
Start(r, g) ==
    IF "MapDeepest" \in Hazards
    THEN Max({Deepest(r, g, c) : c \in Contexts})
    ELSE Max({d \in Depths(r) : \A c \in Contexts : Reaches(r, g, c, d)})

Admit(r) ==
    LET g == grp[r]
        d == Start(r, g)
        \* The depth each overwritten context's value is copied from.
        from(c) == IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d
        mapped(c, k) ==
            IF Kind[c] = "append"
            THEN IF k * B <= d
                    /\ (Window[c] = 0 \/ k * B > d - Window[c])
                    /\ Found(g, BlockKey(ver, c, rec[r], k))
                 THEN TheBlock(g, BlockKey(ver, c, rec[r], k)) ELSE None
            ELSE IF from(c) > 0 /\ k * B = from(c)
                 THEN TheBlock(g, SnapKey(ver, c, rec[r], from(c))) ELSE None
    IN
    /\ phase[r] = "waiting"
    /\ ~step[r].on
    /\ Room(g, Cardinality(Overwritten))
    \* Each overwritten context's value is copied from its snapshot into a
    \* private block of the request: copy-on-write.
    /\ \E f \in [Overwritten -> FreeBlocks] :
        /\ Injective(f)
        /\ phase' = [phase EXCEPT ![r] = "running"]
        /\ n' = [n EXCEPT ![r] = d]
        /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]]
        /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> IF c \in Overwritten THEN f[c] ELSE None]]
        /\ bstate' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN "private" ELSE bstate[b]]
        /\ bval' = [b \in Blocks |->
                       IF \E c \in Overwritten : f[c] = b
                       THEN LET c == CHOOSE c \in Overwritten : f[c] = b IN
                            [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], from(c)) ELSE Nothing]
                       ELSE bval[b]]
        /\ bgrp' = [b \in Blocks |-> IF \E c \in Overwritten : f[c] = b THEN g ELSE bgrp[b]]
        /\ bkey' = bkey
        /\ seen' = seen \cup (IF d > 0 THEN {"hit"} \cup (IF Overwritten # {} THEN {"snapshotHit"} ELSE {}) ELSE {})
    /\ UNCHANGED <<rec, grp, step, ver, faults, moves, preempts, ever>>

(***************************************************************************)
(* A step: the schedule gives a request tokens; the base adds that many    *)
(* private positions (Pick); the runner computes them (Forward); the base  *)
(* keeps what the step committed (Commit).                                 *)
(***************************************************************************)

\* The indices of an appended context a step writes from position base+1 to top.
StepIndices(base, top) == {k \in Indices : (k - 1) * B < top /\ k * B > base}

Pick(r) ==
    LET L == Len(rec[r]) IN
    /\ phase[r] = "running"
    /\ ~step[r].on
    /\ \E k \in 1 .. (MaxLen - n[r]), d \in 0 .. MaxDrafts :
        LET top == n[r] + k
            need == {<<c, i>> \in Appended \X StepIndices(n[r], top) : tab[r][c][i] = None}
        IN
        \* Positions past the record are drafts: a prefill chunk carries none.
        /\ IF d = 0 THEN top <= L ELSE top = L + d
        /\ Room(grp[r], Cardinality(need))
        /\ \E ds \in [1 .. d -> Vocab], f \in [need -> FreeBlocks] :
            /\ Injective(f)
            /\ LET t == [c \in Contexts |-> [i \in Indices |->
                           IF <<c, i>> \in need THEN f[<<c, i>>] ELSE tab[r][c][i]]]
               IN
               /\ tab' = [tab EXCEPT ![r] = t]
               /\ step' = [step EXCEPT ![r] =
                     [on |-> TRUE, base |-> n[r], top |-> top,
                      inputs |-> Prefix(rec[r], Min(L, top)) \o ds,
                      fwd |-> FALSE,
                      blk |-> [c \in Appended |-> t[c]]]]
            /\ bstate' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN "private" ELSE bstate[b]]
            /\ bgrp' = [b \in Blocks |-> IF \E x \in need : f[x] = b THEN grp[r] ELSE bgrp[b]]
            /\ UNCHANGED <<bkey, bval>>
    /\ UNCHANGED <<phase, rec, n, grp, live, ver, faults, moves, preempts, ever, seen>>

\* The runner writes the step's positions of every appended context into the
\* blocks the step was given, and each overwritten context's value in place.
Forward(r) ==
    LET s == step[r]
        writes == {<<s.blk[c][BlockOf(i)], SlotOf(i), PosContent(ver, c, s.inputs, i)>> :
                     c \in Appended, i \in (s.base + 1) .. s.top}
                  \cup {<<live[r][c], 1, StateAt(ver, c, s.inputs, s.top)>> :
                          c \in {c \in Overwritten : live[r][c] # None}}
        target(b, j) == {w \in writes : w[1] = b /\ w[2] = j}
    IN
    /\ s.on
    /\ ~s.fwd
    \* A preempted request's step is discarded before it runs; `PreemptStep`
    \* preempts a request whose step is under way and lets the step run.
    /\ phase[r] = "running" \/ "PreemptStep" \in Hazards
    /\ bval' = [b \in Blocks |-> [j \in Slots |->
                   IF target(b, j) # {} THEN (CHOOSE w \in target(b, j) : TRUE)[3] ELSE bval[b][j]]]
    /\ step' = [step EXCEPT ![r] = IF phase[r] = "running" THEN [s EXCEPT !.fwd = TRUE] ELSE NoStep]
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, bstate, bkey, bgrp, ver, faults, moves, preempts, ever, seen>>

\* How many drafted positions stand: a draft stands while every draft before
\* it stood and it equals the token the model samples after its prefix.
Accepted(s, L) ==
    Max({a \in 0 .. (IF s.top > L THEN s.top - L ELSE 0) :
            \A j \in 1 .. a : s.inputs[L + j] = NextToken(Prefix(s.inputs, L + j - 1))})

Commit(r) ==
    LET s == step[r]
        g == grp[r]
        L == Len(rec[r])
        m == IF s.top < L THEN s.top ELSE L + Accepted(s, L)
        \* The record gains the accepted drafts and the token sampled after them.
        r2 == IF s.top < L THEN rec[r]
              ELSE Prefix(s.inputs, m) \o <<NextToken(Prefix(s.inputs, m))>>
        \* `CommitAll` keeps every position of the step.
        kept == IF "CommitAll" \in Hazards THEN s.top ELSE m
        dropped(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] # None
            /\ bstate[tab[r][c][k]] = "private"
            /\ \/ (k - 1) * B >= kept
               \/ /\ Window[c] > 0
                  /\ k * B <= kept - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
        unheld(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] # None
            /\ Window[c] > 0
            /\ k * B <= kept - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
        full(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] # None
            /\ bstate[tab[r][c][k]] = "private"
            /\ k * B <= kept
            /\ ~unheld(c, k)
        pubKey(c, k) == BlockKey(ver, c, r2, k)
        \* A filled block whose key a shared block of the group holds already
        \* maps that block, and its own is freed.
        dup(c, k) == full(c, k) /\ Found(g, pubKey(c, k))
        freed == {tab[r][c][k] : c \in Appended, k \in Indices}
                    \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                              tab[r][c][k] = b /\ (dropped(c, k) \/ dup(c, k))}
        published == {tab[r][c][k] : c \in Appended, k \in Indices}
                    \cap {b \in Blocks : \E c \in Appended, k \in Indices :
                              tab[r][c][k] = b /\ full(c, k) /\ ~dup(c, k)}
        keyOf(b) == LET x == CHOOSE x \in Appended \X Indices : tab[r][x[1]][x[2]] = b
                    IN pubKey(x[1], x[2])
        \* Positions past what was kept are dropped from the blocks that stay.
        clear(b, j) == \E c \in Appended, k \in Indices :
                           tab[r][c][k] = b /\ (k - 1) * B + j > kept /\ (k - 1) * B + j <= s.top
        \* The snapshot: at the deepest block boundary the step crossed and
        \* committed. `SnapshotDraft` takes it at a boundary the step only computed.
        reach == IF "SnapshotDraft" \in Hazards THEN s.top ELSE m
        boundary == IF (reach \div B) * B > s.base THEN (reach \div B) * B ELSE 0
        newTab(c, k) ==
            IF dropped(c, k) \/ unheld(c, k) THEN None
            ELSE IF dup(c, k) THEN TheBlock(g, pubKey(c, k))
            ELSE tab[r][c][k]
        done == Len(r2) >= MaxLen
        rejected == s.top > L /\ m < s.top
    IN
    /\ phase[r] = "running"
    /\ s.on
    /\ s.fwd
    /\ \E snaps \in SUBSET Overwritten :
        \* A snapshot is taken where the group has room for it; one it lacks
        \* room for is skipped (sharing is an optimization). One under a key
        \* the group holds is mapped.
        LET newSnaps == {c \in snaps : ~Found(g, SnapKey(ver, c, s.inputs, boundary))} IN
        /\ boundary > 0 \/ snaps = {}
        /\ Room(g, Cardinality(newSnaps))
        /\ \E f \in [newSnaps -> FreeBlocks \ freed] :
            /\ Injective(f)
            /\ LET snapBlock(c) == IF c \in newSnaps THEN f[c]
                                   ELSE TheBlock(g, SnapKey(ver, c, s.inputs, boundary))
                   isSnap(b) == \E c \in newSnaps : f[c] = b
                   snapOf(b) == CHOOSE c \in newSnaps : f[c] = b
                   t == [c \in Contexts |-> [k \in Indices |->
                           IF c \in snaps /\ k * B = boundary THEN snapBlock(c)
                           ELSE IF c \in Appended THEN newTab(c, k)
                           ELSE tab[r][c][k]]]
                   \* An overwritten value returns to the last committed
                   \* position: the step's value at it. `KeepLive` keeps the
                   \* value the step left, past rejected drafts.
                   liveVal(c) == IF "KeepLive" \in Hazards THEN bval[live[r][c]][1]
                                 ELSE StateAt(ver, c, s.inputs, m)
                   isLive(b) == \E c \in Overwritten : live[r][c] = b
                   liveOf(b) == CHOOSE c \in Overwritten : live[r][c] = b
                   ownFreed == IF done THEN (freed \cup PrivateOf(r)) \ published ELSE freed
               IN
               /\ bstate' = [b \in Blocks |->
                     IF isSnap(b) THEN "shared"
                     ELSE IF b \in ownFreed THEN "free"
                     ELSE IF b \in published THEN "shared"
                     ELSE bstate[b]]
               /\ bkey' = [b \in Blocks |->
                     IF isSnap(b) THEN SnapKey(ver, snapOf(b), s.inputs, boundary)
                     ELSE IF b \in ownFreed THEN Nothing
                     ELSE IF b \in published THEN keyOf(b)
                     ELSE bkey[b]]
               /\ bval' = [b \in Blocks |->
                     IF isSnap(b)
                     THEN [j \in Slots |-> IF j = 1 THEN StateAt(ver, snapOf(b), s.inputs, boundary) ELSE Nothing]
                     ELSE IF b \in ownFreed THEN Blank
                     ELSE IF isLive(b) THEN [j \in Slots |-> IF j = 1 THEN liveVal(liveOf(b)) ELSE Nothing]
                     ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
               /\ bgrp' = [b \in Blocks |->
                     IF isSnap(b) THEN g ELSE IF b \in ownFreed THEN None ELSE bgrp[b]]
               /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
               /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
    /\ phase' = [phase EXCEPT ![r] = IF done THEN "done" ELSE "running"]
    /\ rec' = [rec EXCEPT ![r] = r2]
    /\ n' = [n EXCEPT ![r] = IF done THEN 0 ELSE kept]
    /\ step' = [step EXCEPT ![r] = NoStep]
    /\ ever' = ever \cup {Prefix(r2, i) : i \in 1 .. m}
    /\ seen' = seen
              \cup (IF rejected THEN {"rejected"} ELSE {})
              \cup (IF done THEN {"done"} ELSE {})
              \cup (IF \E c \in Appended, k \in Indices : unheld(c, k) THEN {"window"} ELSE {})
              \cup (IF \E c \in Appended, k \in Indices : dup(c, k) THEN {"deduplicated"} ELSE {})
              \cup (IF ("moved" \o r) \in seen THEN {"movedCommit"} ELSE {})
              \cup (IF ("faultKept" \o r) \in seen THEN {"faultCommit"} ELSE {})
    /\ UNCHANGED <<grp, ver, faults, moves, preempts>>

(***************************************************************************)
(* What else happens to a request's contexts.                              *)
(***************************************************************************)

\* The schedule names a request as a victim: it gives up its private
\* positions and continues later from shared blocks. `PreemptStep` preempts a
\* request whose step was given positions and lets the step run.
Preempt(r) ==
    /\ phase[r] = "running"
    /\ ~step[r].on \/ ("PreemptStep" \in Hazards /\ ~step[r].fwd)
    /\ preempts < MaxPreempts
    /\ ReleaseAll({r})
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ n' = [n EXCEPT ![r] = 0]
    /\ preempts' = preempts + 1
    /\ UNCHANGED <<rec, grp, step, ver, faults, moves, ever, seen>>

\* The schedule names a shared block as a victim (`Victim::Block`): the base
\* takes it only when no request holds it. `ReclaimHeld` takes a held one.
Reclaim(b) ==
    /\ bstate[b] = "shared"
    /\ HoldersOf(b) = {} \/ "ReclaimHeld" \in Hazards
    /\ bstate' = [bstate EXCEPT ![b] = "free"]
    /\ bkey' = [bkey EXCEPT ![b] = Nothing]
    /\ bval' = [bval EXCEPT ![b] = Blank]
    /\ bgrp' = [bgrp EXCEPT ![b] = None]
    /\ seen' = seen \cup {"reclaimed"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, step, ver, faults, moves, preempts, ever>>

\* The steps under way are lost: a package trapped in them, or the engine
\* process computing them was lost. The positions they were given are
\* dropped; a request whose overwritten value the lost step already wrote in
\* place has lost it and starts again from what it can map. `FaultKeep` keeps
\* that value; `FaultReleases` makes every request with a step start again.
Fault ==
    LET lost == {r \in Requests : step[r].on /\ phase[r] = "running"}
        invalid == {r \in lost :
                       IF "FaultReleases" \in Hazards THEN TRUE
                       ELSE step[r].fwd /\ Overwritten # {} /\ "FaultKeep" \notin Hazards}
        kept == lost \ invalid
        stepBlocks(r) == {tab[r][c][k] : c \in Appended,
                              k \in {k \in Indices : (k - 1) * B >= step[r].base}} \ {None}
        S == (UNION {PrivateOf(r) : r \in invalid}) \cup (UNION {stepBlocks(r) : r \in kept})
        clear(b, j) == \E r \in kept, c \in Appended, k \in Indices :
                           tab[r][c][k] = b /\ (k - 1) * B + j > step[r].base
    IN
    /\ faults < MaxFaults
    /\ lost # {}
    /\ tab' = [r \in Requests |->
                 IF r \in invalid THEN Empty
                 ELSE IF r \in kept
                 THEN [c \in Contexts |-> [k \in Indices |->
                         IF c \in Appended /\ (k - 1) * B >= step[r].base THEN None ELSE tab[r][c][k]]]
                 ELSE tab[r]]
    /\ live' = [r \in Requests |-> IF r \in invalid THEN NoLive ELSE live[r]]
    /\ bstate' = FreeState(S)
    /\ bkey' = FreeKey(S)
    /\ bval' = [b \in Blocks |-> IF b \in S THEN Blank
                   ELSE [j \in Slots |-> IF clear(b, j) THEN Nothing ELSE bval[b][j]]]
    /\ bgrp' = FreeGrp(S)
    /\ phase' = [r \in Requests |-> IF r \in invalid THEN "waiting" ELSE phase[r]]
    /\ n' = [r \in Requests |-> IF r \in invalid THEN 0 ELSE n[r]]
    /\ step' = [r \in Requests |-> IF r \in lost THEN NoStep ELSE step[r]]
    /\ faults' = faults + 1
    /\ seen' = seen \cup {("faultKept" \o r) : r \in {r \in kept : n[r] > 0}}
    /\ UNCHANGED <<rec, grp, ver, moves, preempts, ever>>

\* The deployment's packages are replaced at a step boundary by ones whose
\* declaration changed: every context is dropped, and each running request
\* looks its prefix up by the new declaration.
Replace ==
    LET running == {r \in Requests : phase[r] = "running"} IN
    /\ ver < MaxVersions
    /\ \A r \in Requests : ~step[r].on
    /\ ReleaseAll(running)
    /\ ver' = ver + 1
    /\ phase' = [r \in Requests |-> IF r \in running THEN "waiting" ELSE phase[r]]
    /\ n' = [r \in Requests |-> IF r \in running THEN 0 ELSE n[r]]
    /\ seen' = seen \cup {"replaced"}
    /\ UNCHANGED <<rec, grp, step, faults, moves, preempts, ever>>

\* A request changes groups at a step boundary (the schedule returned it in
\* another group's batch). Its blocks are brought to the other group's
\* memory: a shared block the group holds under the same key is mapped, every
\* other block is copied, private ones to private ones; the snapshots and the
\* overwritten values travel as the appended blocks do. `MoveAppended` moves
\* the appended contexts alone and the request starts again there.
Move(r, g2) ==
    LET H == Held(r)
        N == {b \in H : bstate[b] = "private" \/ ~Found(g2, bkey[b])}
    IN
    /\ g2 # grp[r]
    /\ moves < MaxMoves
    /\ ~step[r].on
    /\ phase[r] # "done"
    /\ grp' = [grp EXCEPT ![r] = g2]
    /\ moves' = moves + 1
    /\ IF phase[r] = "waiting"
       THEN UNCHANGED <<phase, n, tab, live, bstate, bkey, bval, bgrp, seen>>
       ELSE IF "MoveAppended" \in Hazards /\ Overwritten # {}
       THEN /\ ReleaseAll({r})
            /\ phase' = [phase EXCEPT ![r] = "waiting"]
            /\ n' = [n EXCEPT ![r] = 0]
            /\ UNCHANGED seen
       ELSE /\ Room(g2, Cardinality(N))
            /\ \E f \in [N -> FreeBlocks] :
                /\ Injective(f)
                /\ LET to(b) == IF b = None THEN None
                                ELSE IF b \in N THEN f[b] ELSE TheBlock(g2, bkey[b])
                       S == {b \in H : bstate[b] = "private"}
                       isNew(b) == \E x \in N : f[x] = b
                       src(b) == CHOOSE x \in N : f[x] = b
                   IN
                   /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> to(tab[r][c][k])]]]
                   /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> to(live[r][c])]]
                   /\ bstate' = [b \in Blocks |-> IF isNew(b) THEN bstate[src(b)]
                                    ELSE IF b \in S THEN "free" ELSE bstate[b]]
                   /\ bkey' = [b \in Blocks |-> IF isNew(b) THEN bkey[src(b)]
                                  ELSE IF b \in S THEN Nothing ELSE bkey[b]]
                   /\ bval' = [b \in Blocks |-> IF isNew(b) THEN bval[src(b)]
                                  ELSE IF b \in S THEN Blank ELSE bval[b]]
                   /\ bgrp' = [b \in Blocks |-> IF isNew(b) THEN g2
                                  ELSE IF b \in S THEN None ELSE bgrp[b]]
            /\ UNCHANGED <<phase, n>>
            /\ seen' = seen \cup (IF n[r] > 0 THEN {("moved" \o r)} ELSE {})
    /\ UNCHANGED <<rec, step, ver, faults, preempts, ever>>

(***************************************************************************)
(* The specification.                                                      *)
(***************************************************************************)

Init ==
    /\ phase = [r \in Requests |-> "waiting"]
    /\ rec = Prompt
    /\ n = [r \in Requests |-> 0]
    /\ grp = Home
    /\ tab = NoTab
    /\ live = [r \in Requests |-> NoLive]
    /\ step = [r \in Requests |-> NoStep]
    /\ bstate = [b \in Blocks |-> "free"]
    /\ bkey = [b \in Blocks |-> Nothing]
    /\ bval = [b \in Blocks |-> Blank]
    /\ bgrp = [b \in Blocks |-> None]
    /\ ver = 1
    /\ faults = 0
    /\ moves = 0
    /\ preempts = 0
    /\ ever = {}
    /\ seen = {}

Next ==
    \/ \E r \in Requests :
          \/ Admit(r) \/ Pick(r) \/ Forward(r) \/ Commit(r) \/ Preempt(r)
          \/ \E g \in Groups : Move(r, g)
    \/ \E b \in Blocks : Reclaim(b)
    \/ Fault
    \/ Replace

Spec == Init /\ [][Next]_vars

=============================================================================
