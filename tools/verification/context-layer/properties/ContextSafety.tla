--------------------------- MODULE ContextSafety ---------------------------
(***************************************************************************)
(* The properties a declaration promises, as formulas over `Contexts`.     *)
(*                                                                         *)
(*   C1 Coherent    every position a running request reads holds what its  *)
(*                  record names: an appended position the content of its  *)
(*                  prefix (or of its own input, with `content`), an       *)
(*                  overwritten value the value after the record's tokens  *)
(*   C2 Retained    a committed position of an appended context is never   *)
(*                  dropped while its request runs, unless its window      *)
(*                  passed it                                              *)
(*   C3 Keyed       a shared block's content is a function of its key      *)
(*   C4 Snapshotted a snapshot is of a committed position                  *)
(*   C5 Isolated    a private block has one holder, a held block is in     *)
(*                  use in its request's group, and a step writes only     *)
(*                  private blocks of its own request                      *)
(*   C6 Bounded     a group holds no more blocks than its memory           *)
(*   C7 HandoffKeeps a request that changes groups keeps every position    *)
(*                  it holds: it computes nothing again                    *)
(*   C8 FaultKeeps  a lost step costs a request nothing but its own        *)
(*                  positions, unless it overwrote a value in place        *)
(*   C9 Reserved    every step in flight has private blocks of its own     *)
(*                  request for every position it computes when all its   *)
(*                  proposals stand                                        *)
(*   C10 Published  a shared block holds committed positions only          *)
(*   C11 Recorded   a request's record grows by committed tokens only:     *)
(*                  each the token the model samples after the ones       *)
(*                  before it                                              *)
(*   C12 Released   a request that ends or loses its steps in flight keeps *)
(*                  no reservation                                         *)
(***************************************************************************)
EXTENDS Contexts

TypeOK ==
    /\ phase \in [Requests -> {"waiting", "running", "done"}]
    /\ n \in [Requests -> 0 .. MaxLen]
    /\ grp \in [Requests -> Groups]
    /\ bstate \in [Blocks -> {"free", "private", "shared"}]
    /\ bgrp \in [Blocks -> Groups \cup {None}]
    /\ ver \in 1 .. MaxVersions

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
                  => /\ i <= Len(DevRec(r))
                     /\ bval[tab[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
        /\ \A c \in Overwritten :
              /\ live[r][c] # None
              /\ DevN(r) <= Len(DevRec(r))
              /\ bval[live[r][c]][1] = StateAt(ver, c, DevRec(r), DevN(r))

Retained ==
    \A r \in Running : \A c \in Appended, i \in 1 .. n[r] :
        Reads(r, c, i) =>
            LET b == tab[r][c][BlockOf(i)] IN
            b # None /\ bstate[b] # "free" /\ bval[b][SlotOf(i)] # Nothing

Keyed ==
    \A b \in Blocks : bstate[b] = "shared" => bval[b] = KeyContent(bkey[b])

Snapshotted ==
    \A b \in Blocks :
        (bstate[b] = "shared" /\ bkey[b][3] = "snapshot") => bkey[b][4] \in ever

\* The blocks of every position past a running request's committed ones
\* through the bound of its steps in flight are private blocks of its own:
\* each step's positions whatever the steps before it commit, all its
\* proposals standing included.
Reserved ==
    \A r \in Running :
        \A c \in Appended, k \in StepIndices(n[r], Upper(r)) :
            LET b == tab[r][c][k] IN
            b # None /\ bstate[b] = "private" /\ HoldersOf(b) = {r}

Isolated ==
    /\ \A b \in Blocks : bstate[b] = "private" => Cardinality(HoldersOf(b)) <= 1
    /\ \A r \in Requests : \A b \in Held(r) : bstate[b] # "free" /\ bgrp[b] = grp[r]
    /\ Reserved
    \* A step in flight writes only private blocks of its own request: each
    \* position it may compute, past the committed ones through its bound and
    \* the bounds of the steps before it.
    /\ \A r \in Requests : \A j \in 1 .. Len(steps[r]) :
          \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j))) :
              LET b == steps[r][j].blk[c][k] IN
              b # None => (bstate[b] = "private" /\ HoldersOf(b) = {r})

Bounded == \A g \in Groups : Used(g) <= Cap[g]

\* A shared block of a prefix or a snapshot holds positions some request
\* committed: a step in flight publishes nothing.
Published ==
    \A b \in Blocks :
        (bstate[b] = "shared" /\ bkey[b][3] \in {"prefix", "snapshot"}) => bkey[b][4] \in ever

\* A request's record only grows, by tokens the model samples.
Recorded ==
    [][\A r \in Requests :
          /\ Len(rec'[r]) >= Len(rec[r])
          /\ Prefix(rec'[r], Len(rec[r])) = rec[r]
          /\ \A i \in (Len(rec[r]) + 1) .. Len(rec'[r]) :
                 rec'[r][i] = NextToken(Prefix(rec'[r], i - 1))]_vars

\* A request that ends, is preempted or loses its steps in flight holds no
\* step in flight and no block past its committed positions.
Released ==
    \A r \in Requests :
        phase[r] # "running" =>
            /\ steps[r] = <<>> \/ "PreemptStep" \in Hazards
            /\ \A c \in Contexts, k \in Indices :
                   tab[r][c][k] # None => bstate[tab[r][c][k]] = "shared"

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
