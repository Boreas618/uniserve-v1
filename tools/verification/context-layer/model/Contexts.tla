------------------------------ MODULE Contexts ------------------------------
(***************************************************************************)
(* The design model of the context layer (`core/src/contexts/`):           *)
(* the base's operations on the contexts a model declares, stated over the *)
(* positions of each request.                                              *)
(*                                                                         *)
(* A model declares each context of a request once: `append` (a step adds  *)
(* positions at the end, never changed once written) or `overwrite` (one   *)
(* value written in place by every step), with `window(n)` (positions      *)
(* older than n are not read again), `content` (a position depends on the  *)
(* inputs of the call that wrote it alone), `ahead(n)` (a step writes the  *)
(* context at up to n positions past its bound, a drafter's chain) and     *)
(* `after(1)` (a position depends on the token after it too). The base     *)
(* performs every operation by the declaration: it maps the shared blocks  *)
(* a prefix's keys name when a request is admitted, reserves private       *)
(* positions before a step, keeps the positions the step committed and     *)
(* drops the others, publishes appended blocks that filled, keeps a        *)
(* snapshot of overwritten contexts at a block boundary, drops positions   *)
(* outside a window, and releases a request's private positions and its    *)
(* references when it ends, is preempted, its declaration changes, or the  *)
(* step it was computing is lost. A request a decode host admits imports  *)
(* the positions a prefill host computed as one step of its own, which     *)
(* the ordinary commit lands (P/D disaggregation). A request that leaves   *)
(* keeps the partial last block of its committed positions as a tail,      *)
(* which a request that continues the same tokens copies into a private    *)
(* block of its own and computes past (`KeepTail`, `Admit`).               *)
(*                                                                         *)
(* The layer speaks positions only. The buffer pool below it owns pages,   *)
(* frames, capacity and the identities of the blocks it names; the layer   *)
(* keeps, per request, which of its positions are private (`own`) and      *)
(* which lie in a shared block it names by key (`ref`), and the shared     *)
(* blocks of each group it knows (`shared`). A private reservation is      *)
(* placed by the pool (`Placed`), or the pool cannot place it (`Short`);   *)
(* a step runs only over positions the pool placed. The pool states a      *)
(* shared block it holds (`Learned`), such as a block copied to another     *)
(* group or a tier. A position's content is the value the model's          *)
(* computation gives it, written as a tuple of the declaration's version,  *)
(* the context and what the position depends on: the token prefix through  *)
(* it (and the token after it, with `after`), or for `content` the call's  *)
(* input alone. The model's sampling is the deterministic `NextToken`.     *)
(*                                                                         *)
(* A request's steps overlap: the schedule gives a running request a step  *)
(* of at most `bound` positions past its committed positions and every     *)
(* step still in flight, each step reserving its whole bound and its       *)
(* contexts' `ahead`; the steps run on the device in issue order, each     *)
(* from the progress the one before it left there, and their results land  *)
(* in that order, each committing the positions that stood. A step         *)
(* computes the record's tokens it reaches and, past them, tokens the      *)
(* device proposed; a proposal stands only when it equals the token the    *)
(* model samples at the position before it. The base never learns the      *)
(* proposals: a step's result is the tokens it committed. The device's     *)
(* progress (`DevRec`, `DevN`) runs ahead of the request's record by the   *)
(* steps that ran and have not landed. The newest step that has not run    *)
(* can be withdrawn.                                                       *)
(*                                                                         *)
(* Each hazard is behaviour of an implementation that breaks one rule,     *)
(* switched on by its name in `Hazards`; the suite shows each violates     *)
(* the property stated for it, so no guard of the model is idle.           *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Requests,    \* request slots
    Prompt,      \* [Requests -> Seq(tokens)]: each slot's prompt
    Salt,        \* [Requests -> salts]: each slot's isolation key (an adapter, a cache salt)
    Vocab,       \* the tokens a draft may propose
    NextToken(_),\* the token the model samples after a token sequence
    B,           \* positions per block
    MaxLen,      \* a request ends when its record holds this many tokens
    MaxBound,    \* the positions one step reserves at most
    MaxInFlight, \* the steps a request may have in flight (a bound)
    Contexts,    \* the contexts the model declares
    Kind,        \* [Contexts -> {"append", "overwrite"}]
    Window,      \* [Contexts -> Nat]: the window's positions; 0 for none
    ByContent,   \* [Contexts -> BOOLEAN]: whether `content` is declared
    Ahead,       \* [Contexts -> Nat]: positions past a step's bound it writes (R3)
    After,       \* [Contexts -> 0 .. 1]: tokens past a position its content depends on (R4)
    Groups,      \* the groups a request may compute on
    Home,        \* [Requests -> Groups]: where a request arrives
    MaxVersions, \* computation identities the deployment's packages may take (a bound)
    MaxReplaces, \* replacements (a bound)
    MaxFaults,   \* steps lost to a trap of a package or a lost engine (a bound)
    MaxMoves,    \* changes of group (a bound)
    MaxPreempts, \* preemptions (a bound)
    MaxForgets,  \* slots of ended requests made reusable (a bound)
    MaxTier,     \* blocks the host tier holds at most (a bound; 0 for no tier)
    Imports,     \* the requests a decode host admits with a prompt a prefill host computed
    SkipReading, \* the requests that skip reading the prefix cache (vLLM's
                 \* `skip_reading_prefix_cache`: a policy that reads nothing, a scored prompt)
    NoWrite,     \* the requests whose commits publish nothing (a cache policy that writes
                 \* nothing): their filled blocks stay their own
    CanPause,    \* whether publication may be paused and resumed (generation trials)
    Hazards      \* the hazards switched on

\* A position cell: no position, a private one of the request, or one of the
\* shared block of the request's group under a key.
None == <<"none">>
Own == <<"own">>
Ref(key) == <<"ref", key>>
IsRef(x) == x[1] = "ref"
KeyOf(x) == x[2]

Nothing == <<>>    \* no content in a position

Min(x, y) == IF x < y THEN x ELSE y
Max(S) == CHOOSE x \in S : \A y \in S : y <= x
Least(S) == CHOOSE x \in S : \A y \in S : x <= y
Prefix(s, i) == SubSeq(s, 1, i)
BlockOf(i) == (i - 1) \div B + 1
SlotOf(i) == ((i - 1) % B) + 1

\* The positions a step may write past the committed ones reach MaxLen and,
\* past it, the drafter's chain of the context with the largest `ahead`.
MaxAhead == Max({0} \cup {Ahead[c] : c \in Contexts})

\* Block indices: block k holds positions (k-1)*B+1 .. k*B.
Indices == 1 .. ((MaxLen + MaxAhead + B - 1) \div B)
Slots == 1 .. B
Appended == {c \in Contexts : Kind[c] = "append"}
Overwritten == {c \in Contexts : Kind[c] = "overwrite"}
\* The contexts whose partial last block can be kept as a tail: an appended
\* context whose positions depend on the prefix through them alone (neither
\* `content` nor `after`). A model with any other context takes no tail hit.
TailContexts == {c \in Appended : ~ByContent[c] /\ After[c] = 0}

(***************************************************************************)
(* Contents and keys.                                                      *)
(***************************************************************************)

\* The content of position i of an appended context computed over the
\* token sequence s by the declaration of version v: the prefix through it
\* and, with `after`, the token after it.
PosContent(v, c, s, i) ==
    IF ByContent[c] THEN <<v, c, <<s[i]>>>> ELSE <<v, c, Prefix(s, i + After[c])>>

\* What a drafter's chain leaves past a step's bound: no position's content.
Draft(v, c) == <<v, c, <<>>>>

\* The value of an overwritten context after the first d tokens of s.
StateAt(v, c, s, d) == <<v, c, Prefix(s, d)>>

\* A key carries the version of the declaration (the digest of the code that
\* writes the block); `Versionless` leaves it out.
KeyVersion(v) == IF "Versionless" \in Hazards THEN 1 ELSE v

\* A key carries the isolation key of the request that computes the block
\* (an adapter's identity, a client's cache salt): requests of different
\* isolation keys never share a block. `Saltless` leaves it out.
KeySalt(x) == IF "Saltless" \in Hazards THEN "unsalted" ELSE x

\* A key of a context declared `after` covers the token after the block;
\* `KeyShort` keys the block by its own positions' tokens alone.
KeyAfter(c) == IF "KeyShort" \in Hazards THEN 0 ELSE After[c]

\* The key of block k of an appended context of a request of isolation key x:
\* the prefix through it and, with `after`, the token after it, or with
\* `content` the block's own inputs. The isolation key is the key's fifth
\* component; what the key names (`KeyContent`) depends on the first four.
BlockKey(v, c, x, s, k) ==
    IF ByContent[c]
    THEN <<KeyVersion(v), c, "content", SubSeq(s, (k - 1) * B + 1, k * B), KeySalt(x)>>
    ELSE <<KeyVersion(v), c, "prefix", Prefix(s, k * B + KeyAfter(c)), KeySalt(x)>>

\* The key of the snapshot of an overwritten context at depth d.
SnapKey(v, c, x, s, d) == <<KeyVersion(v), c, "snapshot", Prefix(s, d), KeySalt(x)>>

\* The key of a tail: the partial last block of a tail context of a request
\* that holds e positions, e not a multiple of B, named by the prefix through
\* its last position. Its form is no block key's, so it never names a full
\* block of the same prefix, and no key is chained from it: a tail is a leaf.
TailKey(v, c, x, s, e) == <<KeyVersion(v), c, "tail", Prefix(s, e), KeySalt(x)>>

\* The isolation key a key carries.
SaltOf(key) == key[5]

\* What a key names: the content every block under it must hold. A prefix
\* key's tokens reach `after` past its block, so slot j holds the prefix that
\* ends B - j tokens before the key's last.
KeyContent(key) ==
    LET v == key[1]  c == key[2]  form == key[3]  x == key[4] IN
    CASE form = "content" -> [j \in Slots |-> <<v, c, <<x[j]>>>>]
      [] form = "prefix" ->
            [j \in Slots |-> <<v, c, Prefix(x, Len(x) - B + j)>>]
      [] form = "snapshot" ->
            [j \in Slots |-> IF j = 1 THEN <<v, c, x>> ELSE Nothing]
      \* A tail holds the R positions of its partial block, R the positions
      \* past the last block boundary of its prefix; its other slots nothing.
      [] form = "tail" ->
            LET R == ((Len(x) - 1) % B) + 1 IN
            [j \in Slots |-> IF j <= R THEN <<v, c, Prefix(x, Len(x) - R + j)>> ELSE Nothing]

Blank == [j \in Slots |-> Nothing]

VARIABLES
    phase,    \* [Requests -> {"waiting", "running", "done", "free"}]
    rec,      \* [Requests -> Seq(tokens)]: the request record's committed tokens
    n,        \* [Requests -> Nat]: the positions a running request's contexts hold
    published, \* [Requests -> Nat]: the positions through which a commit handed the pool
              \* every block the request filled in a context without a window: `n`
              \* but across commits that landed while publication was paused, which
              \* leave it behind (a value past `n` would mean `n`)
    grp,      \* [Requests -> Groups]
    tab,      \* [Requests -> [Contexts -> [Indices -> cell]]]: an appended
              \* context's cell per block index; an overwritten context's
              \* snapshot at depth k*B per index
    live,     \* [Requests -> [Contexts -> BOOLEAN]]: an overwritten context's
              \* private value is held
    pval,     \* [Requests -> [Contexts -> [Indices -> [Slots -> content]]]]:
              \* what the private positions hold (history of the device's writes)
    lval,     \* [Requests -> [Contexts -> content]]: the private overwritten value
    steps,    \* [Requests -> Seq(step record)]: the steps in flight, in issue order
    shared,   \* the shared blocks the layer knows: <<group, key, content>>
    ver,      \* the computation identity of the serving packages (an element of 1..MaxVersions)
    publishing, \* BOOLEAN: whether commits and `KeepTail` publish filled blocks
    replaces, faults, moves, preempts, forgets,
    ever,     \* every token prefix some request committed (history)
    pubs,     \* every key a request published (history: what the pool may state)
    skipped,  \* every key filled while publication was paused (ghost, for C13 `Filled`)
    tier,     \* the blocks the host tier holds: <<key, content>>, one per key
    seen      \* the behaviours reached, some by request (history, for the witnesses)

vars == <<phase, rec, n, published, grp, tab, live, pval, lval, steps, shared, ver, publishing,
          replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier, seen>>

(***************************************************************************)
(* Shared blocks and what a request's positions hold.                      *)
(***************************************************************************)

\* The shared block of a group under a key; at most one exists (publishing,
\* `Learned` and `Move` map an existing one rather than add a second).
Lookup(g, key) == {s \in shared : s[1] = g /\ s[2] = key}
Found(g, key) == Lookup(g, key) # {}
ValOf(g, key) == IF Found(g, key) THEN (CHOOSE s \in Lookup(g, key) : TRUE)[3] ELSE Blank

Holds(r, key) == \E c \in Contexts, k \in Indices : tab[r][c][k] = Ref(key)
HoldersOf(g, key) == {r \in Requests : grp[r] = g /\ Holds(r, key)}

\* What position i of context c of request r holds.
Content(r, c, i) ==
    LET x == tab[r][c][BlockOf(i)] IN
    IF x = Own THEN pval[r][c][BlockOf(i)][SlotOf(i)]
    ELSE IF IsRef(x) THEN ValOf(grp[r], KeyOf(x))[SlotOf(i)]
    ELSE Nothing

\* The host tier: whether it holds a block under a key, and what it holds.
InTier(key) == \E t \in tier : t[1] = key
TierVal(key) == (CHOOSE t \in tier : t[1] = key)[2]

Empty == [c \in Contexts |-> [k \in Indices |-> None]]
NoLive == [c \in Contexts |-> FALSE]
BlankTab == [c \in Contexts |-> [k \in Indices |-> Blank]]
NoVal == [c \in Contexts |-> Nothing]

(***************************************************************************)
(* Steps in flight.                                                        *)
(***************************************************************************)

\* A step the schedule gave: its bound, whether the pool placed its
\* reservation, and what the device fills in when it runs: the positions it
\* computed from `base`, through `top`, over `inputs`, the positions `m` that
\* stood and the record `out` they leave. Its reservation is stated per
\* context: `watermark` is the context's reach before the step reserved
\* (`UpperC`), below which the pool held every private block of the request;
\* `grew` the blocks the reservation itself made private, which the pool's
\* placement of it grows and gives up when it cannot place it.
Picked(k, w, g) == [bound |-> k, placed |-> FALSE, fwd |-> FALSE, base |-> 0,
                    top |-> 0, inputs |-> <<>>, m |-> 0, out |-> <<>>,
                    watermark |-> w, grew |-> g]

\* Sum of the bounds of a sequence of steps (written as a recursive function
\* rather than a `RECURSIVE` operator so TLC and TLAPS check the same module).
SumBounds(s) ==
    LET f[i \in 0 .. Len(s)] == IF i = 0 THEN 0 ELSE f[i - 1] + s[i].bound
    IN f[Len(s)]

\* The positions a request's steps are reserved through: past its committed
\* positions, every step in flight at its bound.
Upper(r) == n[r] + SumBounds(steps[r])

\* Per appended context, the reservation reaches the context's `ahead` past
\* the newest step's bound while a step is in flight.
UpperC(r, c) == Upper(r) + (IF steps[r] # <<>> THEN Ahead[c] ELSE 0)

\* The steps that ran on the device: a prefix of the steps in flight.
Ran(r) == {i \in 1 .. Len(steps[r]) : steps[r][i].fwd}
LastRan(r) == IF Ran(r) = {} THEN 0 ELSE Max(Ran(r))

\* The steps the pool has not placed: a suffix of the steps in flight.
Placing(r) == {i \in 1 .. Len(steps[r]) : ~steps[r][i].placed}

\* The device's progress: the record and the positions the steps that ran
\* left, which the request's own lag by the steps that have not landed.
DevRec(r) == IF LastRan(r) = 0 THEN rec[r] ELSE steps[r][LastRan(r)].out
DevN(r) == IF LastRan(r) = 0 THEN n[r] ELSE steps[r][LastRan(r)].m

\* A request gives up its contexts: it keeps its record and waits. Its
\* private positions go back to the pool; its shared blocks lose a holder and
\* stay until reclaimed.
ReleaseAll(R) ==
    /\ tab' = [r \in Requests |-> IF r \in R THEN Empty ELSE tab[r]]
    /\ live' = [r \in Requests |-> IF r \in R THEN NoLive ELSE live[r]]
    /\ pval' = [r \in Requests |-> IF r \in R THEN BlankTab ELSE pval[r]]
    /\ lval' = [r \in Requests |-> IF r \in R THEN NoVal ELSE lval[r]]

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
                => Found(g, BlockKey(ver, c, Salt[r], rec[r], k))
    ELSE d = 0 \/ Found(g, SnapKey(ver, c, Salt[r], rec[r], d))

Depths(r) == {d \in 0 .. (Len(rec[r]) - 1) : d % B = 0}
Deepest(r, g, c) == Max({d \in Depths(r) : Reaches(r, g, c, d)})

\* With several contexts the request starts from the deepest position every
\* one of them reaches. `MapDeepest` starts it where the deepest one reaches.
\* A request that skips reading the prefix cache starts at 0, mapping nothing;
\* it still publishes what it commits.
Start(r, g) ==
    IF "MapDeepest" \in Hazards
    THEN Max({Deepest(r, g, c) : c \in Contexts})
    ELSE IF r \in SkipReading
    THEN 0
    ELSE Max({d \in Depths(r) : \A c \in Contexts : Reaches(r, g, c, d)})

\* Past the deepest block boundary d every context reaches, the positions a
\* tail every context holds extends the start to: the ends inside the block
\* after d, within the record but short of its last token, at which the
\* group knows a tail of every context under the request's own keys. None
\* when a context takes no tail, or for a request that skips reading.
TailEnds(r, g, d) ==
    IF r \in SkipReading \/ TailContexts # Contexts \/ "MapDeepest" \in Hazards
    THEN {}
    ELSE {e \in (d + 1) .. Min(d + B - 1, Len(rec[r]) - 1) :
             \A c \in Contexts : Found(g, TailKey(ver, c, Salt[r], rec[r], e))}

\* Each overwritten context's value is copied from its snapshot into a
\* private value of the request: copy-on-write. Past the block boundary the
\* request starts at, it continues from the deepest tail every context holds:
\* the block after the boundary becomes a private block of the request into
\* which each context's tail is copied (a clone), so the request writes its
\* copy and never the shared tail. The window keeps the blocks it reads from
\* where the request starts. `TailHeld` maps the tail itself instead.
Admit(r) ==
    LET g == grp[r]
        d == Start(r, g)
        ends == TailEnds(r, g, d)
        at == IF ends = {} THEN d ELSE Max(ends)
        k0 == d \div B + 1
        \* The depth each overwritten context's value is copied from.
        from(c) == IF "MapDeepest" \in Hazards THEN Deepest(r, g, c) ELSE d
        mapped(c, k) ==
            IF Kind[c] = "append"
            THEN IF k * B <= d
                    /\ (Window[c] = 0 \/ k * B > at - Window[c])
                    /\ Found(g, BlockKey(ver, c, Salt[r], rec[r], k))
                 THEN Ref(BlockKey(ver, c, Salt[r], rec[r], k))
                 ELSE IF at > d /\ k = k0
                 THEN IF "TailHeld" \in Hazards THEN Ref(TailKey(ver, c, Salt[r], rec[r], at)) ELSE Own
                 ELSE None
            ELSE IF from(c) > 0 /\ k * B = from(c)
                 THEN Ref(SnapKey(ver, c, Salt[r], rec[r], from(c))) ELSE None
    IN
    /\ phase[r] = "waiting"
    /\ steps[r] = <<>>
    /\ phase' = [phase EXCEPT ![r] = "running"]
    /\ n' = [n EXCEPT ![r] = at]
    /\ published' = [published EXCEPT ![r] = at]
    /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]]
    /\ pval' = IF at > d /\ "TailHeld" \notin Hazards
               THEN [pval EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |->
                        IF k = k0 THEN ValOf(g, TailKey(ver, c, Salt[r], rec[r], at)) ELSE pval[r][c][k]]]]
               ELSE pval
    /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> c \in Overwritten]]
    /\ lval' = [lval EXCEPT ![r] = [c \in Contexts |->
                   IF c \in Overwritten THEN StateAt(ver, c, rec[r], from(c)) ELSE Nothing]]
    \* A hit that maps a block the tier holds, once the pool loaded a block of
    \* the tier (`tierHit`, a witness of the tier's path).
    /\ seen' = seen \cup (IF d > 0 THEN {"hit"} \cup (IF Overwritten # {} THEN {"snapshotHit"} ELSE {}) ELSE {})
                     \cup (IF at > d THEN {"tailHit"} ELSE {})
                     \cup (IF ("replaced" \o r) \in seen THEN {"replacedAdmitted"} ELSE {})
                     \* A request that skips reading starts at 0 where every context
                     \* reaches deeper (`skipped`).
                     \cup (IF r \in SkipReading
                              /\ \E e \in Depths(r) : e > 0 /\ \A c \in Contexts : Reaches(r, g, c, e)
                           THEN {"skipped"} ELSE {})
                     \cup (IF d > 0 /\ "loaded" \in seen
                              /\ \E c \in Contexts, k \in Indices :
                                    IsRef(mapped(c, k)) /\ InTier(KeyOf(mapped(c, k)))
                           THEN {"tierHit"} ELSE {})
                     \cup (IF d > 0 /\ "rolledBack" \in seen THEN {"rollbackHit"} ELSE {})
    /\ UNCHANGED <<rec, grp, steps, shared, ver, publishing, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

(***************************************************************************)
(* A step: the schedule gives a request a bound; the base reserves private *)
(* positions for that many positions past every step in flight and each   *)
(* context's `ahead` past them (Pick); the pool places the reservation      *)
(* (Placed) or cannot (Short); the device computes the oldest step that    *)
(* has not run from its progress (Forward); the oldest step's result lands *)
(* and the base keeps what it committed (Commit), or the request ends with  *)
(* steps in flight (Discard), or the newest step that has not run is       *)
(* withdrawn (Withdraw).                                                   *)
(***************************************************************************)

\* The indices of an appended context positions base+1 .. top lie in.
StepIndices(base, top) == {k \in Indices : (k - 1) * B < top /\ k * B > base}

\* The reservation of a step of bound k: private positions for k positions
\* past every step in flight and each context's `ahead` past them, and the
\* step queued. `ReserveLanded` reserves a step's positions past the committed
\* ones alone, as if the steps in flight committed nothing; `AheadUnreserved`
\* reserves its bound alone, not the positions its drafter's chain writes past
\* it.
Reserve(r, k) ==
    LET from == IF "ReserveLanded" \in Hazards THEN n[r] ELSE Upper(r)
        top == from + k
        reach(c) == top + (IF "AheadUnreserved" \in Hazards THEN 0 ELSE Ahead[c])
    IN
    /\ top <= MaxLen
    /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [i \in Indices |->
                 IF c \in Appended /\ i \in StepIndices(from, reach(c)) /\ tab[r][c][i] = None
                 THEN Own ELSE tab[r][c][i]]]]
    /\ steps' = [steps EXCEPT ![r] = Append(steps[r], Picked(k,
                   [c \in Contexts |-> UpperC(r, c)],
                   [c \in Contexts |-> {i \in Indices :
                       c \in Appended /\ i \in StepIndices(from, reach(c)) /\ tab[r][c][i] = None}]))]

\* The schedule gives a running request a step of at most `MaxBound` positions.
Pick(r) ==
    /\ phase[r] = "running"
    /\ Len(steps[r]) < MaxInFlight
    /\ \E k \in 1 .. MaxBound : Reserve(r, k)
    /\ seen' = seen \cup (IF steps[r] # <<>> THEN {"overlapped"} ELSE {})
    /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* P/D disaggregation: a decode host imports the positions [n, d) of a request
\* whose prompt a prefill host computed. The request, admitted at the prefix
\* it maps, reserves them as one step of bound d - n, past the bound a step of
\* the schedule takes (the record's positions alone: d is within the record);
\* the pool places it, the prefill host computes it (its `Forward`: the
\* positions' contents, the value of each overwritten context after them,
\* and past the record the token the prefill sampled), and the ordinary
\* `Commit` publishes the blocks and the snapshot it filled under the layer's
\* own keys: the base never names what the request imports.
Import(r, d) ==
    /\ r \in Imports
    /\ phase[r] = "running"
    /\ steps[r] = <<>>
    /\ Len(steps[r]) < MaxInFlight
    /\ n[r] < d
    /\ d <= Len(rec[r])
    /\ Reserve(r, d - n[r])
    /\ seen' = seen \cup {"imported"}
    /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* `ImportStated`: the base names what a request imports, publishing the state
\* after the d positions the prefill host computed as the snapshot at the
\* block boundary below d (the state after 1,100 tokens as the one after
\* 1,088). Not an action of the design.
ImportStated(r, d) ==
    LET bnd == (d \div B) * B IN
    /\ "ImportStated" \in Hazards
    /\ r \in Imports
    /\ phase[r] = "running"
    /\ steps[r] = <<>>
    /\ n[r] < d
    /\ d <= Len(rec[r])
    /\ bnd > 0
    /\ Reserve(r, d - n[r])
    /\ shared' = shared \cup {<<grp[r], SnapKey(ver, c, Salt[r], rec[r], bnd),
                               [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, rec[r], d) ELSE Nothing]>> :
                               c \in Overwritten}
    /\ seen' = seen \cup {"imported"}
    /\ UNCHANGED <<phase, rec, n, grp, live, pval, lval, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The pool placed the oldest reservation it was asked for: it answers in the
\* order it was asked.
Placed(r) ==
    /\ phase[r] = "running"
    /\ Placing(r) # {}
    /\ steps' = [steps EXCEPT ![r][Least(Placing(r))].placed = TRUE]
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier, seen>>

\* How many proposals stand: a proposal stands while every one before it
\* stood and it equals the token the model samples after its prefix.
Accepted(inputs, L, top) ==
    Max({a \in 0 .. (top - L) :
            \A j \in 1 .. a : inputs[L + j] = NextToken(Prefix(inputs, L + j - 1))})

\* The device computes the oldest step that has not run, from its progress:
\* the positions from the device's committed ones through the step's bound,
\* the record's tokens and past them the tokens it proposed (`ds`). It writes
\* every appended context's positions, through each context's `ahead` past the
\* bound, settles each overwritten value in place on the state after the
\* positions that stood, and its progress advances by them. A position that
\* stood is computed over the record it leaves (with `after`, the token the
\* step samples after it); one past them over the step's own proposals.
\* `KeepLive` leaves the value after every position the step computed, past
\* rejected proposals; `ForwardUnplaced` runs a step the pool has not placed.
Forward(r) ==
    LET i == LastRan(r) + 1
        s == steps[r][i]
        base == DevN(r)
        top == base + s.bound
        dev == DevRec(r)
        L == Len(dev)
    IN
    /\ i <= Len(steps[r])
    \* A preempted request's steps are discarded before they run; `PreemptStep`
    \* preempts a request whose steps were given positions and lets them run.
    /\ phase[r] = "running" \/ "PreemptStep" \in Hazards
    /\ s.placed \/ "ForwardUnplaced" \in Hazards
    /\ \E ds \in [1 .. (IF top > L THEN top - L ELSE 0) -> Vocab] :
        LET inputs == IF top > L THEN dev \o ds ELSE Prefix(dev, top)
            m == IF top > L THEN L + Accepted(inputs, L, top) ELSE top
            out == IF top < L THEN dev ELSE Prefix(inputs, m) \o <<NextToken(Prefix(inputs, m))>>
            seq(p) == IF top < L \/ p <= m THEN out ELSE inputs \o <<NextToken(inputs)>>
            val(c, p) == IF p <= top THEN PosContent(ver, c, seq(p), p) ELSE Draft(ver, c)
            writes(c, k, j) ==
                /\ c \in Appended
                /\ base < (k - 1) * B + j
                /\ (k - 1) * B + j <= top + Ahead[c]
        IN
        /\ pval' = [pval EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> [j \in Slots |->
                       IF writes(c, k, j) THEN val(c, (k - 1) * B + j) ELSE pval[r][c][k][j]]]]]
        /\ lval' = [lval EXCEPT ![r] = [c \in Contexts |->
                       IF c \in Overwritten /\ live[r][c]
                       THEN StateAt(ver, c, inputs, IF "KeepLive" \in Hazards THEN top ELSE m)
                       ELSE lval[r][c]]]
        /\ steps' = [steps EXCEPT ![r] =
                       IF phase[r] = "running"
                       THEN [steps[r] EXCEPT ![i] = [s EXCEPT !.fwd = TRUE, !.base = base,
                                 !.top = top, !.inputs = inputs, !.m = m, !.out = out]]
                       ELSE Tail(steps[r])]
        /\ seen' = seen \cup (IF base < n[r] + SumBounds(SubSeq(steps[r], 1, i - 1))
                              THEN {"behind"} ELSE {})
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The oldest step's result lands: the request commits the positions that
\* stood and records the tokens they leave; it publishes the blocks they
\* filled, keeps a snapshot at the deepest block boundary they crossed in
\* place of the one the request held before, drops
\* what left a window, and releases the private positions no step in flight
\* still has reserved, the landed step's `ahead` among them. The positions the
\* step computed past them are cleared where no later step that ran wrote
\* them again.
Commit(r) ==
    LET s == Head(steps[r])
        rest == Tail(steps[r])
        g == grp[r]
        m == s.m
        r2 == s.out
        \* `CommitAll` keeps every position of the step.
        kept == IF "CommitAll" \in Hazards THEN s.top ELSE m
        \* The positions the steps still in flight have reserved, and those the
        \* ones that ran have written. `AheadKept` keeps the landed step's
        \* `ahead` reserved when no step is behind it.
        reserved(c) == kept + SumBounds(rest)
                       + (IF rest # <<>> \/ "AheadKept" \in Hazards THEN Ahead[c] ELSE 0)
        written(c) == Max({kept} \cup {rest[j].top + Ahead[c] : j \in {j \in 1 .. Len(rest) : rest[j].fwd}})
        \* A block left the window. `WindowEarly` drops a block the window still
        \* reads; `WindowLate` keeps holding the blocks the window passed.
        passed(c, k) == Window[c] > 0
                        /\ "WindowLate" \notin Hazards
                        /\ k * B <= kept - Window[c] + (IF "WindowEarly" \in Hazards THEN 1 ELSE 0)
        dropped(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] = Own
            /\ ((k - 1) * B >= reserved(c) \/ passed(c, k))
        unheld(c, k) == c \in Appended /\ IsRef(tab[r][c][k]) /\ passed(c, k)
        \* The positions past which the commit takes the blocks it hands the
        \* pool: `n[r]`, or in a context without a window the request's
        \* watermark when lower, which stays behind `n[r]` only across commits
        \* that landed while publication was paused. The first commit after
        \* publication resumes thus takes the blocks those commits kept private.
        from(c) == IF Window[c] = 0 /\ published[r] \in Nat /\ published[r] < n[r]
                   THEN published[r] ELSE n[r]
        \* A private block the kept positions fill, which no commit handed the
        \* pool before. `KeepFilled` leaves it private instead of publishing it.
        \* A request of `NoWrite` publishes nothing: its filled blocks stay its
        \* own. `PublishNoWrite` publishes them all the same.
        full(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] = Own
            /\ k * B > from(c)
            /\ k * B <= kept
            /\ ~passed(c, k)
            /\ "KeepFilled" \notin Hazards
            /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards
        skippedFull(c, k) ==
            /\ c \in Appended
            /\ tab[r][c][k] = Own
            /\ k * B > n[r]
            /\ k * B <= kept
            /\ ~passed(c, k)
            /\ "KeepFilled" \notin Hazards
            /\ r \notin NoWrite
            /\ ~publishing
            /\ "PublishNoWrite" \notin Hazards
        skippedFilled == {x \in Appended \X Indices : skippedFull(x[1], x[2])}
        pubKey(c, k) == BlockKey(ver, c, Salt[r], r2, k)
        \* A filled block whose key a shared block of the group holds already
        \* either stays the request's own (its own copy holds the same content
        \* until the request ends or its window passes it) or is adopted onto
        \* the group's shared block when the pool already holds that shared
        \* block in place for the request. Either way the commit hands it to
        \* the pool under its key, so its key is one the commit published, and
        \* no later commit hands it to the pool again.
        dup(c, k) == full(c, k) /\ Found(g, pubKey(c, k))
        dups == {x \in Appended \X Indices : dup(x[1], x[2])}
        fresh == {x \in Appended \X Indices : full(x[1], x[2]) /\ ~dup(x[1], x[2])}
        filled == {x \in Appended \X Indices : full(x[1], x[2])}
        \* Positions the step computed past what was kept, which no later step
        \* that ran wrote again, are dropped from the positions that stay.
        clear(c, k, j) ==
            /\ (k - 1) * B + j > written(c)
            /\ (k - 1) * B + j <= s.top + Ahead[c]
        \* The snapshot: at the deepest block boundary the step crossed and
        \* committed. `SnapshotDraft` takes it at a boundary the step only computed.
        reach == IF "SnapshotDraft" \in Hazards THEN s.top ELSE m
        boundary == IF (reach \div B) * B > s.base THEN (reach \div B) * B ELSE 0
        newTab(c, k, adopted) ==
            IF dropped(c, k) \/ unheld(c, k) THEN None
            ELSE IF full(c, k) /\ (~dup(c, k) \/ <<c, k>> \in adopted) THEN Ref(pubKey(c, k))
            ELSE tab[r][c][k]
        \* A request that reaches its length ends, and the steps still in
        \* flight behind it are discarded.
        done == Len(r2) >= MaxLen
        rejected == s.top > Len(rec[r]) /\ m < s.top
    IN
    /\ phase[r] = "running"
    /\ steps[r] # <<>>
    /\ s.fwd
    \* The overwritten contexts the base lists for snapshots, on any commit; a
    \* request of `NoWrite` lists none. They are taken only when the kept
    \* positions cross a block boundary: a step that crosses none (a decode
    \* step inside a block, or one whose drafts past the boundary were all
    \* rejected) takes none. One under a key the group holds is mapped.
    /\ \E listed \in SUBSET Overwritten :
        LET snaps == IF boundary > 0 THEN listed ELSE {}
            snapKey(c) == SnapKey(ver, c, Salt[r], s.inputs, boundary)
            newSnaps == {c \in snaps : ~Found(g, snapKey(c))}
        IN
        /\ (r \notin NoWrite /\ publishing) \/ "PublishNoWrite" \in Hazards \/ listed = {}
        /\ shared' = shared
              \cup {<<g, pubKey(x[1], x[2]), pval[r][x[1]][x[2]]>> : x \in fresh}
              \cup {<<g, snapKey(c),
                      [j \in Slots |-> IF j = 1 THEN StateAt(ver, c, s.inputs, boundary) ELSE Nothing]>> :
                      c \in newSnaps}
        \* Every block and snapshot the commit takes goes to the pool's commit
        \* under its key, a duplicate's too.
        /\ pubs' = pubs \cup {pubKey(x[1], x[2]) : x \in filled} \cup {snapKey(c) : c \in snaps}
        /\ skipped' = skipped \cup {pubKey(x[1], x[2]) : x \in skippedFilled}
        /\ live' = [live EXCEPT ![r] = IF done THEN NoLive ELSE live[r]]
        /\ lval' = [lval EXCEPT ![r] = IF done THEN NoVal ELSE lval[r]]
        /\ \E adopted \in SUBSET dups :
            LET \* A context that takes a snapshot holds it alone: the snapshot it
                \* held before (its admission's, or an earlier commit's) is released
                \* and stays in the group for later requests. `SnapshotsHeld` keeps
                \* holding every snapshot the request took.
                t == [c \in Contexts |-> [k \in Indices |->
                        IF c \in snaps /\ k * B = boundary THEN Ref(snapKey(c))
                        ELSE IF c \in snaps /\ "SnapshotsHeld" \notin Hazards THEN None
                        ELSE IF c \in Appended THEN newTab(c, k, adopted)
                        ELSE tab[r][c][k]]]
            IN
            /\ tab' = [tab EXCEPT ![r] = IF done THEN Empty ELSE t]
            /\ pval' = [pval EXCEPT ![r] =
                  IF done THEN BlankTab
                  ELSE [c \in Contexts |-> [k \in Indices |->
                          IF t[c][k] # Own THEN Blank
                          ELSE [j \in Slots |-> IF clear(c, k, j) THEN Nothing ELSE pval[r][c][k][j]]]]]
    /\ phase' = [phase EXCEPT ![r] = IF done THEN "done" ELSE "running"]
    /\ rec' = [rec EXCEPT ![r] = r2]
    /\ n' = [n EXCEPT ![r] = IF done THEN 0 ELSE kept]
    \* While publication is paused a request that writes keeps its watermark,
    \* at most its committed positions. `PausedAdvances` moves it to the kept
    \* positions all the same, so no later commit hands the pool what this one
    \* kept private.
    /\ published' = [published EXCEPT ![r] =
          IF done THEN 0
          ELSE IF ~publishing /\ r \notin NoWrite /\ "PausedAdvances" \notin Hazards
               THEN (IF published[r] < n[r] THEN published[r] ELSE n[r])
               ELSE kept]
    /\ steps' = [steps EXCEPT ![r] = IF done THEN <<>> ELSE rest]
    \* The record holds the token after the positions that stood: the token
    \* the step sampled, or the prompt's next one.
    /\ ever' = ever \cup {Prefix(r2, i) : i \in 1 .. (m + 1)}
    /\ seen' = seen
              \cup (IF rejected THEN {"rejected"} ELSE {})
              \cup (IF done THEN {"done"} ELSE {})
              \cup (IF rest # <<>> /\ Head(rest).fwd THEN {"landedBehind"} ELSE {})
              \cup (IF \E c \in Appended, k \in Indices : unheld(c, k) THEN {"window"} ELSE {})
              \cup (IF \E c \in Appended, k \in Indices : dup(c, k) THEN {"deduplicated"} ELSE {})
              \* A commit that snapshots released a snapshot the request held.
              \cup (IF ~done /\ \E c \in Overwritten, k \in Indices :
                        IsRef(tab[r][c][k]) /\ tab'[r][c][k] = None
                     THEN {"snapshotReleased"} ELSE {})
              \cup (IF ("moved" \o r) \in seen THEN {"movedCommit"} ELSE {})
              \cup (IF ("faultKept" \o r) \in seen THEN {"faultCommit"} ELSE {})
              \* A step past the bound the schedule gives: an import's.
              \cup (IF s.bound > MaxBound THEN {"importCommit"} ELSE {})
              \* A request of `NoWrite` reaches its length holding a block its
              \* committed positions filled as its own (`unwritten`).
              \cup (IF r \in NoWrite /\ done
                       /\ \E c \in Appended, k \in Indices : tab[r][c][k] = Own /\ k * B <= kept
                    THEN {"unwritten"} ELSE {})
              \cup (IF skippedFilled # {} THEN {"pausedCommit"} ELSE {})
              \* The first commit after publication resumed hands the pool a block
              \* a commit kept private while publication was paused.
              \cup (IF \E x \in filled : x[2] * B <= n[r] THEN {"backfilled"} ELSE {})
    /\ UNCHANGED <<grp, ver, publishing, replaces, faults, moves, preempts, forgets, tier>>

\* A waiting or running request ends, whatever steps it has in flight (a stop
\* fact met, the client cancelled, a step of it failed): no step in flight
\* commits, and every position it reserved is released with the request's
\* other private positions. `DiscardKeeps` keeps the request's positions.
Discard(r) ==
    /\ phase[r] \in {"waiting", "running"}
    /\ IF "DiscardKeeps" \in Hazards THEN UNCHANGED <<tab, live, pval, lval>> ELSE ReleaseAll({r})
    /\ phase' = [phase EXCEPT ![r] = "done"]
    /\ n' = [n EXCEPT ![r] = 0]
    /\ published' = [published EXCEPT ![r] = 0]
    /\ steps' = [steps EXCEPT ![r] = <<>>]
    /\ seen' = seen \cup {"discarded"}
    /\ UNCHANGED <<rec, grp, shared, ver, publishing, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* A running request keeps the partial last block of its committed positions
\* as a tail of each context, before it leaves as migratable: a request that
\* continues the same tokens clones it and computes only past it. Tails are
\* kept only when every context takes one, as only then can a request start
\* from them. The tail holds the committed positions of the block and nothing
\* past them, whatever steps in flight wrote there; one the group knows
\* already is not published again. A request of `NoWrite` keeps no tail.
\* `TailAhead` keeps the block through the device's progress instead,
\* positions steps computed that have not landed.
KeepTail(r) ==
    LET ahead == "TailAhead" \in Hazards /\ Ran(r) # {}
        e == IF ahead THEN DevN(r) ELSE n[r]
        s == IF ahead THEN DevRec(r) ELSE rec[r]
        k == e \div B + 1
        g == grp[r]
        key(c) == TailKey(ver, c, Salt[r], s, e)
        new == {c \in Contexts : tab[r][c][k] = Own /\ ~Found(g, key(c))}
    IN
    /\ phase[r] = "running"
    /\ r \notin NoWrite
    /\ publishing
    /\ TailContexts = Contexts
    /\ e % B # 0
    /\ shared' = shared \cup {<<g, key(c), [j \in Slots |-> IF j <= e % B THEN pval[r][c][k][j] ELSE Nothing]>> :
                               c \in new}
    /\ pubs' = pubs \cup {key(c) : c \in new}
    /\ seen' = seen \cup (IF new # {} THEN {"tailed"} ELSE {})
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, skipped, tier>>

\* The steps `keep` stay in flight and the others are dropped: the private
\* positions past the reservation of the steps that stay are released.
Trim(r, keep) ==
    LET upper(c) == n[r] + SumBounds(keep) + (IF keep # <<>> THEN Ahead[c] ELSE 0)
        gone(c, k) == c \in Appended /\ tab[r][c][k] = Own /\ (k - 1) * B >= upper(c)
    IN
    /\ steps' = [steps EXCEPT ![r] = keep]
    /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |->
                 IF gone(c, k) THEN None ELSE tab[r][c][k]]]]
    /\ pval' = [pval EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |->
                 IF gone(c, k) THEN Blank ELSE pval[r][c][k]]]]

\* The newest step, which has not run, is withdrawn (the pool could not place
\* it, or the schedule takes it back). `WithdrawRan` withdraws a step that ran.
Withdraw(r) ==
    /\ phase[r] = "running"
    /\ steps[r] # <<>>
    /\ ~steps[r][Len(steps[r])].fwd \/ "WithdrawRan" \in Hazards
    /\ Trim(r, SubSeq(steps[r], 1, Len(steps[r]) - 1))
    /\ seen' = seen \cup {"withdrawn"}
    /\ UNCHANGED <<phase, rec, n, grp, live, lval, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The pool could not place the reservations it was asked for, after
\* migrating: every step not placed is dropped (the core asks the schedule to
\* preempt). `ShortPlaced` drops the placed steps too.
Short(r) ==
    /\ phase[r] = "running"
    /\ Placing(r) # {}
    /\ Trim(r, IF "ShortPlaced" \in Hazards THEN <<>> ELSE SubSeq(steps[r], 1, Least(Placing(r)) - 1))
    /\ seen' = seen \cup {"short"}
    /\ UNCHANGED <<phase, rec, n, grp, live, lval, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* What a trim that keeps the steps `keep` hands back to the pool. The pool
\* holds the blocks of a reservation from the moment it takes it until it
\* answers, and gives them up when it answers short; every other private block
\* it holds whatever it answers. Below the lowest watermark of the unplaced
\* steps (a commit between two reservations can lower a later one's) the base
\* releases the private blocks past the kept reservation; at or past it, the
\* blocks only an unplaced reservation made private, which it drops without a
\* release (the caller releases them once the pool states them placed, and
\* forgets them if it states them short). With every step placed, it releases
\* every one. `loose` releases every block past the kept reservation, those
\* only an unplaced reservation made private included.
TrimGone(r, keep, c, k) ==
    /\ c \in Appended
    /\ tab[r][c][k] = Own
    /\ (k - 1) * B >= n[r] + SumBounds(keep) + (IF keep # <<>> THEN Ahead[c] ELSE 0)
ShortMark(r, c) == Least({steps[r][i].watermark[c] : i \in Placing(r)})
PoolHolds(r, c, k) == Placing(r) = {} \/ (k - 1) * B < ShortMark(r, c)
TrimReleased(r, keep, loose) ==
    {x \in Contexts \X Indices :
        /\ TrimGone(r, keep, x[1], x[2])
        /\ PoolHolds(r, x[1], x[2]) \/ loose}
TrimDropped(r, keep, loose) ==
    {x \in Contexts \X Indices :
        /\ TrimGone(r, keep, x[1], x[2])
        /\ ~PoolHolds(r, x[1], x[2])
        /\ ~loose}

\* What `Short(r)` hands back: the pool answered short, so it gave up what it
\* dropped. `ShortReleasesUnplaced` releases those blocks too.
ShortKept(r) == SubSeq(steps[r], 1, Least(Placing(r)) - 1)
ShortReleased(r) == TrimReleased(r, ShortKept(r), "ShortReleasesUnplaced" \in Hazards)
ShortDropped(r) == TrimDropped(r, ShortKept(r), "ShortReleasesUnplaced" \in Hazards)

\* What `Withdraw(r)` hands back: the pool has not answered an unplaced
\* reservation, so what it dropped waits for that answer.
\* `WithdrawReleasesUnplaced` releases those blocks at once, which the pool
\* refuses when it already answered short.
WithdrawKept(r) == SubSeq(steps[r], 1, Len(steps[r]) - 1)
WithdrawReleased(r) == TrimReleased(r, WithdrawKept(r), "WithdrawReleasesUnplaced" \in Hazards)
WithdrawDropped(r) == TrimDropped(r, WithdrawKept(r), "WithdrawReleasesUnplaced" \in Hazards)

\* What `Commit(r)` hands back of the private blocks it empties. A commit can
\* land before the pool answers a later reservation, and the positions it keeps
\* can lower that reservation's watermark: the blocks it then empties at or
\* past `ShortMark` only an unplaced reservation made private, and they wait
\* for the pool's answer like a withdrawal's. Every other emptied block, and
\* every one when every step is placed, the pool holds whatever it answers and
\* the commit releases. `CommitReleasesUnplaced` releases every emptied block
\* at once, which the pool refuses when it already answered short.
CommitGone(r, c, k) == c \in Appended /\ tab[r][c][k] = Own /\ tab'[r][c][k] = None
CommitReleased(r) ==
    {x \in Contexts \X Indices :
        /\ CommitGone(r, x[1], x[2])
        /\ PoolHolds(r, x[1], x[2]) \/ "CommitReleasesUnplaced" \in Hazards}
CommitDropped(r) ==
    {x \in Contexts \X Indices :
        /\ CommitGone(r, x[1], x[2])
        /\ ~PoolHolds(r, x[1], x[2])
        /\ "CommitReleasesUnplaced" \notin Hazards}

\* What `Discard(r)` hands back of the private blocks it empties. A request
\* can end while the pool has not answered its newest reservations: the blocks
\* at or past `ShortMark` only those reservations made private, the pool gives
\* them up if it answers short and otherwise frees them with the owner's table
\* when the request is forgotten, so they are never released. Every other
\* private block the pool holds whatever it answers, and the discard releases
\* it. `DiscardReleasesUnplaced` releases every private block, which the pool
\* refuses when it already answered short.
DiscardGone(r, c, k) == c \in Appended /\ tab[r][c][k] = Own
DiscardReleased(r) ==
    {x \in Contexts \X Indices :
        /\ DiscardGone(r, x[1], x[2])
        /\ PoolHolds(r, x[1], x[2]) \/ "DiscardReleasesUnplaced" \in Hazards}
DiscardDropped(r) ==
    {x \in Contexts \X Indices :
        /\ DiscardGone(r, x[1], x[2])
        /\ ~PoolHolds(r, x[1], x[2])
        /\ "DiscardReleasesUnplaced" \notin Hazards}

(***************************************************************************)
(* What else happens to a request's contexts.                              *)
(***************************************************************************)

\* The schedule names a request as a victim: it gives up its private
\* positions and continues later from shared blocks. `PreemptStep` preempts a
\* request whose steps were given positions and lets them run.
Preempt(r) ==
    /\ phase[r] = "running"
    /\ steps[r] = <<>> \/ ("PreemptStep" \in Hazards /\ Ran(r) = {})
    /\ preempts < MaxPreempts
    /\ ReleaseAll({r})
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ n' = [n EXCEPT ![r] = 0]
    /\ published' = [published EXCEPT ![r] = 0]
    /\ preempts' = preempts + 1
    /\ UNCHANGED <<rec, grp, steps, shared, ver, publishing, replaces, faults, moves, forgets, ever, pubs, skipped, tier, seen>>

\* The schedule names a shared block as a victim (`Victim::Block`): the base
\* takes it only when no request of its group holds it. `ReclaimHeld` takes a
\* held one.
Reclaim(g, key) ==
    /\ Found(g, key)
    /\ HoldersOf(g, key) = {} \/ "ReclaimHeld" \in Hazards
    /\ shared' = shared \ Lookup(g, key)
    /\ seen' = seen \cup {"reclaimed"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The pool states a shared block it holds in a group: one a request
\* published, copied to another group or kept in a tier.
Learned(g, key) ==
    /\ key \in pubs
    /\ ~Found(g, key)
    /\ shared' = shared \cup {<<g, key, KeyContent(key)>>}
    /\ seen' = seen \cup {"learned"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

(***************************************************************************)
(* The host tier. The pool copies a shared block of a group to host memory *)
(* (`Store`), or evicts a block no request holds keeping that copy         *)
(* (`Demote`), or states a block its tier holds that another scheduler     *)
(* stored (`TierLearned`); a block of the tier counts in a group only once *)
(* the pool loaded it there and states it (`Load`): admission looks        *)
(* prefixes up in the group's shared blocks alone, so it maps a tier block *)
(* only after its load completed, and starts from the deepest position     *)
(* every context reaches there.                                            *)
(***************************************************************************)

\* The pool's copy of a shared block the group knows to the tier completed.
Store(g, key) ==
    /\ Found(g, key)
    /\ ~InTier(key)
    /\ Cardinality(tier) < MaxTier
    /\ tier' = tier \cup {<<key, ValOf(g, key)>>}
    /\ seen' = seen \cup {"stored"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>

\* The pool loaded a block of the tier into group g and states it there, with
\* the content the tier holds.
Load(g, key) ==
    /\ InTier(key)
    /\ ~Found(g, key)
    /\ shared' = shared \cup {<<g, key, TierVal(key)>>}
    /\ seen' = seen \cup {"loaded"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* A shared block no request of its group holds is evicted to the tier: it
\* leaves the group, and the tier keeps (or already holds) its copy.
Demote(g, key) ==
    /\ Found(g, key)
    /\ HoldersOf(g, key) = {}
    /\ InTier(key) \/ Cardinality(tier) < MaxTier
    /\ shared' = shared \ Lookup(g, key)
    /\ tier' = IF InTier(key) THEN tier ELSE tier \cup {<<key, ValOf(g, key)>>}
    /\ seen' = seen \cup {"demoted"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>

\* The pool states that its tier holds a block under a key some request
\* published, one another scheduler stored: the tier holds the content the
\* key names, and it counts in a group only once loaded there, as a block
\* the layer stored does. A tail, which only the group that kept it clones,
\* is never stated.
TierLearned(key) ==
    /\ key \in pubs
    /\ key[3] # "tail"
    /\ ~InTier(key)
    /\ Cardinality(tier) < MaxTier
    /\ tier' = tier \cup {<<key, KeyContent(key)>>}
    /\ seen' = seen \cup {"tierLearned"}
    /\ UNCHANGED <<phase, rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing, published, replaces, faults, moves, preempts, forgets, ever, pubs, skipped>>

\* Admission that takes a host hit wrongly. `LoadUncompleted` counts a block
\* the tier holds as found in the group though its load never completed;
\* `TierPartial` starts from the deepest position the appended contexts
\* reach, the hit taken for every context although the others' state (an
\* overwritten context's snapshot) is not there. Neither is an action of the
\* design.
AdmitHit(r) ==
    LET g == grp[r]
        has(key) == Found(g, key) \/ ("LoadUncompleted" \in Hazards /\ InTier(key))
        reaches(c, dd) ==
            IF Kind[c] = "append"
            THEN \A k \in 1 .. (dd \div B) :
                    (Window[c] = 0 \/ k * B > dd - Window[c])
                        => has(BlockKey(ver, c, Salt[r], rec[r], k))
            ELSE dd = 0 \/ has(SnapKey(ver, c, Salt[r], rec[r], dd))
        counted == IF "TierPartial" \in Hazards THEN Appended ELSE Contexts
        d == Max({dd \in Depths(r) : \A c \in counted : reaches(c, dd)})
        mapped(c, k) ==
            IF Kind[c] = "append"
            THEN IF k * B <= d
                    /\ (Window[c] = 0 \/ k * B > d - Window[c])
                    /\ has(BlockKey(ver, c, Salt[r], rec[r], k))
                 THEN Ref(BlockKey(ver, c, Salt[r], rec[r], k)) ELSE None
            ELSE IF d > 0 /\ k * B = d
                 THEN Ref(SnapKey(ver, c, Salt[r], rec[r], d)) ELSE None
    IN
    /\ {"LoadUncompleted", "TierPartial"} \cap Hazards # {}
    /\ phase[r] = "waiting"
    /\ steps[r] = <<>>
    /\ phase' = [phase EXCEPT ![r] = "running"]
    /\ n' = [n EXCEPT ![r] = d]
    /\ published' = [published EXCEPT ![r] = d]
    /\ tab' = [tab EXCEPT ![r] = [c \in Contexts |-> [k \in Indices |-> mapped(c, k)]]]
    /\ live' = [live EXCEPT ![r] = [c \in Contexts |-> c \in Overwritten]]
    /\ lval' = [lval EXCEPT ![r] = [c \in Contexts |->
                   IF c \in Overwritten THEN StateAt(ver, c, rec[r], d) ELSE Nothing]]
    /\ seen' = seen \cup (IF d > 0 THEN {"hit"} ELSE {})
    /\ UNCHANGED <<rec, grp, pval, steps, shared, ver, publishing, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The steps in flight on group g are lost: a function trapped in them, or a
\* rank of the group computing them was lost. The positions they were given
\* are dropped; a request whose overwritten value a lost step already settled
\* in place has lost it and starts again from what it can map. A request of
\* another group loses nothing. `FaultKeep` keeps that value;
\* `FaultReleases` makes every request of the group with a step start again.
Fault(g) ==
    LET lost == {r \in Requests : steps[r] # <<>> /\ phase[r] = "running" /\ grp[r] = g}
        invalid == {r \in lost :
                       IF "FaultReleases" \in Hazards THEN TRUE
                       ELSE Ran(r) # {} /\ Overwritten # {} /\ "FaultKeep" \notin Hazards}
        kept == lost \ invalid
        past(r, c, k) == r \in kept /\ c \in Appended /\ (k - 1) * B >= n[r]
        clear(r, c, k, j) == r \in kept /\ (k - 1) * B + j > n[r]
    IN
    /\ faults < MaxFaults
    /\ lost # {}
    /\ tab' = [r \in Requests |->
                 IF r \in invalid THEN Empty
                 ELSE [c \in Contexts |-> [k \in Indices |->
                         IF past(r, c, k) THEN None ELSE tab[r][c][k]]]]
    /\ pval' = [r \in Requests |->
                  IF r \in invalid THEN BlankTab
                  ELSE [c \in Contexts |-> [k \in Indices |->
                          IF past(r, c, k) THEN Blank
                          ELSE [j \in Slots |-> IF clear(r, c, k, j) THEN Nothing ELSE pval[r][c][k][j]]]]]
    /\ live' = [r \in Requests |-> IF r \in invalid THEN NoLive ELSE live[r]]
    /\ lval' = [r \in Requests |-> IF r \in invalid THEN NoVal ELSE lval[r]]
    /\ phase' = [r \in Requests |-> IF r \in invalid THEN "waiting" ELSE phase[r]]
    /\ n' = [r \in Requests |-> IF r \in invalid THEN 0 ELSE n[r]]
    /\ published' = [r \in Requests |-> IF r \in invalid THEN 0 ELSE published[r]]
    /\ steps' = [r \in Requests |-> IF r \in lost THEN <<>> ELSE steps[r]]
    /\ faults' = faults + 1
    /\ seen' = seen \cup {("faultKept" \o r) : r \in {r \in kept : n[r] > 0}}
                     \cup (IF \E r \in Requests : grp[r] # g /\ phase[r] = "running" /\ steps[r] # <<>>
                           THEN {"faultSpared"} ELSE {})
                     \* An import's step is lost (a step past the bound the schedule gives).
                     \cup (IF \E r \in lost : \E j \in 1 .. Len(steps[r]) : steps[r][j].bound > MaxBound
                           THEN {"importLost"} ELSE {})
    /\ UNCHANGED <<rec, grp, shared, ver, publishing, replaces, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* The deployment's packages are replaced at a step boundary by ones whose
\* computation identity is `v` (which may restore an earlier identity on trial
\* rollback, re-hitting blocks previously cached for it): every running request
\* is preempted and looks its prefix up under `v`. `ReplaceInFlight` replaces
\* while steps are in flight.
Replace(v) ==
    LET running == {r \in Requests : phase[r] = "running"}
        held == {r \in Requests : phase[r] \in {"waiting", "running"} /\ rec[r] # Prompt[r]}
    IN
    /\ replaces < MaxReplaces
    /\ v \in 1 .. MaxVersions
    /\ (v # ver \/ CanPause)
    /\ \A r \in Requests : steps[r] = <<>> \/ "ReplaceInFlight" \in Hazards
    /\ ReleaseAll(running)
    /\ ver' = v
    /\ replaces' = replaces + 1
    /\ phase' = [r \in Requests |-> IF r \in running THEN "waiting" ELSE phase[r]]
    /\ n' = [r \in Requests |-> IF r \in running THEN 0 ELSE n[r]]
    /\ published' = [r \in Requests |-> IF r \in running THEN 0 ELSE published[r]]
    /\ seen' = seen \cup {"replaced"} \cup {("replaced" \o r) : r \in held}
                    \cup (IF v < ver THEN {"rolledBack"} ELSE {})
    /\ UNCHANGED <<rec, grp, steps, shared, publishing, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

\* Publication is paused (`FALSE`) during a generation trial and resumed
\* (`TRUE`) on commit or rollback. While paused, commits keep filled blocks
\* private and publish nothing into `shared` or `pubs`.
SetPublishing(p) ==
    /\ CanPause
    /\ p \in BOOLEAN
    /\ p # publishing
    /\ publishing' = p
    /\ UNCHANGED <<phase, rec, n, published, grp, tab, live, pval, lval, steps, shared, ver,
                   replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier, seen>>

\* A request changes groups at a step boundary (the schedule returned it in
\* another group's batch). The pool copies its private positions to the other
\* group's memory; a shared block the group holds under the same key is
\* mapped, and every other shared block it holds is copied there under its
\* key. `MoveAppended` moves the appended contexts alone and the request
\* starts again there.
Move(r, g2) ==
    LET held == {KeyOf(tab[r][x[1]][x[2]]) :
                    x \in {x \in Contexts \X Indices : IsRef(tab[r][x[1]][x[2]])}}
        missing == {key \in held : ~Found(g2, key)}
    IN
    /\ g2 # grp[r]
    /\ moves < MaxMoves
    /\ steps[r] = <<>>
    /\ phase[r] \in {"waiting", "running"}
    /\ grp' = [grp EXCEPT ![r] = g2]
    /\ moves' = moves + 1
    /\ IF phase[r] = "waiting"
       THEN UNCHANGED <<phase, n, tab, live, pval, lval, shared, seen>>
       ELSE IF "MoveAppended" \in Hazards /\ Overwritten # {}
       THEN /\ ReleaseAll({r})
            /\ phase' = [phase EXCEPT ![r] = "waiting"]
            /\ n' = [n EXCEPT ![r] = 0]
            /\ UNCHANGED <<shared, seen>>
       ELSE /\ shared' = shared \cup {<<g2, key, ValOf(grp[r], key)>> : key \in missing}
            /\ UNCHANGED <<phase, n, tab, live, pval, lval>>
            /\ seen' = seen \cup (IF n[r] > 0 THEN {("moved" \o r)} ELSE {})
    /\ UNCHANGED <<rec, steps, ver, publishing, published, replaces, faults, preempts, forgets, ever, pubs, skipped, tier>>

\* An ended request's slot becomes reusable. `ForgetRunning` forgets a
\* request that still runs.
Forget(r) ==
    /\ phase[r] = "done" \/ ("ForgetRunning" \in Hazards /\ phase[r] = "running")
    /\ forgets < MaxForgets
    /\ phase' = [phase EXCEPT ![r] = "free"]
    /\ forgets' = forgets + 1
    /\ UNCHANGED <<rec, n, grp, tab, live, pval, lval, steps, shared, ver, publishing, published, replaces, faults, moves, preempts, ever, pubs, skipped, tier, seen>>

\* A request arrives in a reusable slot.
AddRequest(r) ==
    /\ phase[r] = "free"
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ rec' = [rec EXCEPT ![r] = Prompt[r]]
    /\ grp' = [grp EXCEPT ![r] = Home[r]]
    /\ n' = [n EXCEPT ![r] = 0]
    /\ published' = [published EXCEPT ![r] = 0]
    /\ seen' = seen \cup {"reused"}
    /\ UNCHANGED <<tab, live, pval, lval, steps, shared, ver, publishing, replaces, faults, moves, preempts, forgets, ever, pubs, skipped, tier>>

(***************************************************************************)
(* The specification.                                                      *)
(***************************************************************************)

Init ==
    /\ phase = [r \in Requests |-> "waiting"]
    /\ rec = Prompt
    /\ n = [r \in Requests |-> 0]
    /\ published = [r \in Requests |-> 0]
    /\ grp = Home
    /\ tab = [r \in Requests |-> Empty]
    /\ live = [r \in Requests |-> NoLive]
    /\ pval = [r \in Requests |-> BlankTab]
    /\ lval = [r \in Requests |-> NoVal]
    /\ steps = [r \in Requests |-> <<>>]
    /\ shared = {}
    /\ ver = 1
    /\ publishing = TRUE
    /\ replaces = 0
    /\ faults = 0
    /\ moves = 0
    /\ preempts = 0
    /\ forgets = 0
    /\ ever = {}
    /\ pubs = {}
    /\ skipped = {}
    /\ tier = {}
    /\ seen = {}

Next ==
    \/ \E r \in Requests :
          \/ Admit(r) \/ Pick(r) \/ Placed(r) \/ Forward(r) \/ Commit(r) \/ Discard(r)
          \/ Withdraw(r) \/ Short(r) \/ Preempt(r) \/ Forget(r) \/ AddRequest(r) \/ KeepTail(r)
          \/ \E g \in Groups : Move(r, g)
    \/ \E s \in shared : Reclaim(s[1], s[2])
    \/ \E g \in Groups, key \in pubs : Learned(g, key)
    \/ \E g \in Groups : Fault(g)
    \/ \E v \in 1 .. MaxVersions : Replace(v)
    \/ \E p \in BOOLEAN : SetPublishing(p)
    \/ \E s \in shared : Store(s[1], s[2]) \/ Demote(s[1], s[2])
    \/ \E g \in Groups, t \in tier : Load(g, t[1])
    \/ \E key \in pubs : TierLearned(key)
    \/ \E r \in Requests : AdmitHit(r)
    \/ \E r \in Requests, d \in 1 .. MaxLen : Import(r, d) \/ ImportStated(r, d)

Spec == Init /\ [][Next]_vars

=============================================================================
