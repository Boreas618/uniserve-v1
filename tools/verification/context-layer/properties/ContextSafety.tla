--------------------------- MODULE ContextSafety ---------------------------
(***************************************************************************)
(* The properties a declaration promises, as formulas over `Contexts`.     *)
(*                                                                         *)
(*   C1 Coherent    every position a running request reads holds what its  *)
(*                  record names: an appended position the content of its  *)
(*                  prefix (and the token after it, with `after`), or of   *)
(*                  its own input with `content`; an overwritten value the *)
(*                  value after the record's tokens                        *)
(*   C2 Retained    a committed position of an appended context is never   *)
(*                  dropped while its request runs, unless its window      *)
(*                  passed it                                              *)
(*   C3 Keyed       a shared block's content is a function of its key,     *)
(*                  which covers `after` tokens past the block             *)
(*   C4 Snapshotted a snapshot is of a committed position                  *)
(*   C5 Isolated    a position not private to a request holds nothing it   *)
(*                  wrote, a shared block a request holds is one its group *)
(*                  knows, and every step's positions are reserved         *)
(*   C6 Placement   a step runs only over positions the pool placed        *)
(*   C7 HandoffKeeps a request that changes groups keeps every position    *)
(*                  it holds: it computes nothing again                    *)
(*   C8 FaultKeeps  a lost step costs a request nothing but its own        *)
(*                  positions, unless it overwrote a value in place        *)
(*   C9 Reserved    every step in flight has private positions of its own  *)
(*                  request for every position it computes when all its   *)
(*                  proposals stand, and for its contexts' `ahead` past it *)
(*   C10 Published  a shared block holds committed positions only, never   *)
(*                  one a step's `ahead` wrote                             *)
(*   C11 Recorded   a request's record grows by committed tokens only:     *)
(*                  each the token the model samples after the ones       *)
(*                  before it                                              *)
(*   C12 Released   a request holds private positions only through its     *)
(*                  committed ones and the reservation of its steps in     *)
(*                  flight: none once it ends or loses them                *)
(*   C13 Filled     no private block of a running request that writes is  *)
(*                  filled by its committed positions: a commit publishes  *)
(*                  what it fills                                          *)
(*   C14 Windowed   a running request holds no block its window passed: a  *)
(*                  commit drops what leaves the window                    *)
(*   C15 SaltIsolated a shared block a request holds is named under its    *)
(*                  own isolation key: requests of different isolation     *)
(*                  keys share no block                                    *)
(*   C16 TierKeyed  a block the host tier holds holds what its key names,  *)
(*                  and a prefix or snapshot key there names tokens some    *)
(*                  request committed                                      *)
(*   C17 WriteAround a commit of a request of `NoWrite` publishes nothing: *)
(*                  its group gains no shared block and no key is          *)
(*                  published                                              *)
(*   C18 TailPrivate no request holds a tail by reference: a request that  *)
(*                  continues from a tail writes its own copy, so          *)
(*                  reclaiming, demoting or moving a tail never touches a  *)
(*                  request's positions                                    *)
(*   C19 ShortHeld the private blocks of a request at or past the lowest   *)
(*                  watermark of its unplaced reservations are those they  *)
(*                  made private: a shortage or a withdrawal releases only *)
(*                  blocks the pool holds and drops, unreleased, the ones  *)
(*                  only an unplaced reservation made private              *)
(*   C20 OneSnapshot a request holds at most one snapshot of each          *)
(*                  overwritten context: a commit that snapshots releases  *)
(*                  the one it held, so what a request holds of a          *)
(*                  recurrent state does not grow with its record          *)
(***************************************************************************)
EXTENDS Contexts

TypeOK ==
    /\ phase \in [Requests -> {"waiting", "running", "done", "free"}]
    /\ n \in [Requests -> 0 .. MaxLen]
    /\ grp \in [Requests -> Groups]
    /\ live \in [Requests -> [Contexts -> BOOLEAN]]
    /\ ver \in 1 .. MaxVersions
    /\ publishing \in BOOLEAN

Running == {r \in Requests : phase[r] = "running"}

\* Whether the window of context c still reads position i of request r.
Reads(r, c, i) == Window[c] = 0 \/ i > n[r] - Window[c]

\* Every position through the device's progress holds what the device's record
\* names, which extends the request's own by the steps that ran and have not
\* landed; an overwritten value is the value after the device's progress: the
\* state after the last position that stood, never one a rejected proposal
\* left.
Coherent ==
    \A r \in Running :
        /\ Prefix(DevRec(r), Len(rec[r])) = rec[r]
        /\ n[r] <= DevN(r)
        /\ \A c \in Appended, i \in 1 .. DevN(r) :
              (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                  => /\ i + After[c] <= Len(DevRec(r))
                     /\ Content(r, c, i) = PosContent(ver, c, DevRec(r), i)
        /\ \A c \in Overwritten :
              /\ live[r][c]
              /\ DevN(r) <= Len(DevRec(r))
              /\ lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))

Retained ==
    \A r \in Running : \A c \in Appended, i \in 1 .. n[r] :
        Reads(r, c, i) =>
            /\ tab[r][c][BlockOf(i)] # None
            /\ Content(r, c, i) # Nothing

Keyed ==
    \A s \in shared : s[3] = KeyContent(s[2])

Snapshotted ==
    \A s \in shared : s[2][3] = "snapshot" => s[2][4] \in ever

\* The positions past a running request's committed ones through the bound of
\* its steps in flight, and each appended context's `ahead` past them, are
\* private positions of its own: each step's positions whatever the steps
\* before it commit, all its proposals standing included.
Reserved ==
    \A r \in Running :
        \A c \in Appended : \A k \in StepIndices(n[r], UpperC(r, c)) : tab[r][c][k] = Own

Isolated ==
    \* A step writes only private positions of its own request.
    /\ \A r \in Requests, c \in Contexts, k \in Indices :
          tab[r][c][k] # Own => pval[r][c][k] = Blank
    /\ \A r \in Requests, c \in Contexts : ~live[r][c] => lval[r][c] = Nothing
    \* A shared block a request holds is one of its group.
    /\ \A r \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[r][c][k]) => Found(grp[r], KeyOf(tab[r][c][k]))
    /\ Reserved

Placement ==
    \A r \in Requests : \A j \in 1 .. Len(steps[r]) :
        steps[r][j].fwd => steps[r][j].placed

\* A shared block of a prefix, a snapshot or a tail holds positions some
\* request committed: a step in flight publishes nothing.
Published ==
    \A s \in shared : s[2][3] \in {"prefix", "snapshot", "tail"} => s[2][4] \in ever

\* A request's record only grows, by tokens the model samples; a reused slot
\* starts the record of the request that arrives in it.
Recorded ==
    [][\A r \in Requests :
          ~(phase[r] = "free" /\ phase'[r] = "waiting") =>
          /\ Len(rec'[r]) >= Len(rec[r])
          /\ Prefix(rec'[r], Len(rec[r])) = rec[r]
          /\ \A i \in (Len(rec[r]) + 1) .. Len(rec'[r]) :
                 rec'[r][i] = NextToken(Prefix(rec'[r], i - 1))]_vars

\* A request holds private positions only through its committed ones and
\* the reservation of its steps in flight; one that ends, is preempted or
\* loses its steps in flight holds no step in flight and no private position.
Released ==
    \A r \in Requests :
        /\ phase[r] # "running" =>
              /\ steps[r] = <<>> \/ "PreemptStep" \in Hazards
              /\ \A c \in Contexts, k \in Indices : tab[r][c][k] # Own
        /\ phase[r] = "running" =>
              \A c \in Appended, k \in Indices :
                  tab[r][c][k] = Own => (k - 1) * B < UpperC(r, c)

\* No private block of a running request that writes lies wholly within its
\* committed positions unless its key is one some commit published: each commit
\* publishes the blocks it fills, but one whose key a shared block of the group
\* holds already stays the request's own (the same content twice) and its key
\* goes to the pool's commit all the same, so the blocks below the committed
\* positions are shared, dropped or such duplicates, and a commit changes none
\* of them but those the window passes. A request of `NoWrite` keeps the blocks
\* it fills as its own.
Filled ==
    \A r \in Running \ NoWrite : \A c \in Appended, k \in Indices :
        tab[r][c][k] = Own =>
            \/ k * B > n[r]
            \/ BlockKey(ver, c, Salt[r], rec[r], k) \in pubs \cup skipped

\* What the watermark states: every private block of a running request that
\* writes, in a context without a window and within both its watermark and its
\* committed positions, was handed the pool under its key (a duplicate a commit
\* kept as the request's own). A commit while publication is paused keeps the
\* watermark, so the blocks it keeps private lie past it, and the first commit
\* after publication resumes hands them the pool.
Handed ==
    \A r \in Running \ NoWrite : \A c \in Appended, k \in Indices :
        (/\ Window[c] = 0
         /\ tab[r][c][k] = Own
         /\ k * B <= (IF published[r] < n[r] THEN published[r] ELSE n[r]))
            => BlockKey(ver, c, Salt[r], rec[r], k) \in pubs

\* A running request holds no block of an appended context its window passed:
\* each commit drops the blocks that left the window, so a commit changes only
\* the blocks from the committed positions less the window on.
Windowed ==
    \A r \in Running : \A c \in Appended, k \in Indices :
        tab[r][c][k] # None => (Window[c] = 0 \/ k * B > n[r] - Window[c])

\* Every shared block a request holds is named under the request's own
\* isolation key (its adapter, its client's cache salt): a request maps no
\* block a request of another isolation key published, whatever their tokens.
SaltIsolated ==
    \A r \in Requests, c \in Contexts, k \in Indices :
        IsRef(tab[r][c][k]) => SaltOf(KeyOf(tab[r][c][k])) = Salt[r]

\* The host tier holds what its keys name: each copy is of a shared block,
\* whose content its key names, so a block loaded from the tier into a group
\* is keyed there too.
TierKeyed ==
    \A t \in tier :
        /\ t[2] = KeyContent(t[1])
        /\ t[1][3] \in {"prefix", "snapshot", "tail"} => t[1][4] \in ever

\* A request of `NoWrite`, or any request while publication is paused, publishes
\* nothing: a commit of it adds no shared block to its group and no key to those
\* published.
WriteAround ==
    [][\A r \in Requests : (r \in NoWrite \/ ~publishing) /\ Commit(r) => UNCHANGED <<shared, pubs>>]_vars

\* No request holds a tail by reference: a request that continues from a tail
\* holds a private copy of it, the only copy it writes, so a tail is never
\* held and the pool may reclaim, demote or move it whenever it chooses.
TailPrivate ==
    \A r \in Requests, c \in Contexts, k \in Indices :
        IsRef(tab[r][c][k]) => KeyOf(tab[r][c][k])[3] # "tail"

\* Whether a reservation of request r the pool has not placed made block k of
\* context c private: the pool's placement of it holds that block until the
\* pool answers, and gives it up when the pool answers short.
UnplacedGrew(r, c, k) == \E i \in Placing(r) : k \in steps[r][i].grew[c]

\* C19: the private blocks of a running request at or past the lowest
\* watermark of its unplaced reservations (`ShortMark`) are exactly those its
\* unplaced reservations made private; every other private block the pool
\* holds.
UnplacedOwn ==
    \A r \in Running : Placing(r) # {} =>
        \A c \in Appended, k \in Indices :
            tab[r][c][k] = Own => ((k - 1) * B >= ShortMark(r, c) <=> UnplacedGrew(r, c, k))

\* C19: a shortage hands the pool back only blocks the pool holds, and drops,
\* without a release, only blocks the reservations it could not place made
\* private.
ShortReleasesHeld ==
    [][\A r \in Requests :
          Short(r) =>
              /\ \A x \in ShortReleased(r) : ~UnplacedGrew(r, x[1], x[2])
              /\ \A x \in ShortDropped(r) : UnplacedGrew(r, x[1], x[2])]_vars

\* C19: a withdrawal hands the pool back at once only blocks the pool holds
\* whatever it answers, and leaves to the pool's answer only blocks an
\* unplaced reservation made private.
WithdrawReleasesHeld ==
    [][\A r \in Requests :
          Withdraw(r) =>
              /\ \A x \in WithdrawReleased(r) : ~UnplacedGrew(r, x[1], x[2])
              /\ \A x \in WithdrawDropped(r) : UnplacedGrew(r, x[1], x[2])]_vars

\* C19: a commit that lands before the pool answers a later reservation hands
\* the pool back at once only blocks the pool holds whatever it answers, and
\* leaves to the pool's answer only blocks an unplaced reservation made private.
CommitReleasesHeld ==
    [][\A r \in Requests :
          Commit(r) =>
              /\ \A x \in CommitReleased(r) : ~UnplacedGrew(r, x[1], x[2])
              /\ \A x \in CommitDropped(r) : UnplacedGrew(r, x[1], x[2])]_vars

\* C19: a request that ends while the pool has not answered its newest
\* reservations releases only blocks the pool holds whatever it answers, and
\* never releases a block only an unplaced reservation made private.
DiscardReleasesHeld ==
    [][\A r \in Requests :
          Discard(r) =>
              /\ \A x \in DiscardReleased(r) : ~UnplacedGrew(r, x[1], x[2])
              /\ \A x \in DiscardDropped(r) : UnplacedGrew(r, x[1], x[2])]_vars

\* C20: a request holds at most one snapshot of each overwritten context: its
\* admission maps one, and a commit that takes one releases the one it held.
OneSnapshot ==
    \A r \in Requests, c \in Overwritten, k1, k2 \in Indices :
        IsRef(tab[r][c][k1]) /\ IsRef(tab[r][c][k2]) => k1 = k2

HandoffKeeps ==
    [][\A r \in Requests :
          (grp'[r] # grp[r] /\ phase[r] = "running")
              => (phase'[r] = "running" /\ n'[r] = n[r])]_vars

FaultKeeps ==
    [][faults' > faults =>
          \A r \in Requests :
              (phase[r] = "running" /\ (Ran(r) = {} \/ Overwritten = {}))
                  => (phase'[r] = "running" /\ n'[r] = n[r])]_vars

=============================================================================
