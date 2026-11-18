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

Coherent ==
    \A r \in Running :
        /\ \A c \in Appended, i \in 1 .. n[r] :
              (Reads(r, c, i) /\ tab[r][c][BlockOf(i)] # None)
                  => /\ i <= Len(rec[r])
                     /\ bval[tab[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, rec[r], i)
        /\ \A c \in Overwritten :
              /\ live[r][c] # None
              /\ IF step[r].on /\ step[r].fwd
                 THEN bval[live[r][c]][1] = StateAt(ver, c, step[r].inputs, step[r].top)
                 ELSE /\ n[r] <= Len(rec[r])
                      /\ bval[live[r][c]][1] = StateAt(ver, c, rec[r], n[r])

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

Isolated ==
    /\ \A b \in Blocks : bstate[b] = "private" => Cardinality(HoldersOf(b)) <= 1
    /\ \A r \in Requests : \A b \in Held(r) : bstate[b] # "free" /\ bgrp[b] = grp[r]
    /\ \A r \in Requests :
          step[r].on =>
              \A c \in Appended, k \in StepIndices(step[r].base, step[r].top) :
                  LET b == step[r].blk[c][k] IN
                  b # None /\ bstate[b] = "private" /\ HoldersOf(b) = {r}

Bounded == \A g \in Groups : Used(g) <= Cap[g]

HandoffKeeps ==
    [][\A r \in Requests :
          (grp'[r] # grp[r] /\ phase[r] = "running")
              => (phase'[r] = "running" /\ n'[r] = n[r])]_vars

FaultKeeps ==
    [][faults' > faults =>
          \A r \in Requests :
              (phase[r] = "running" /\ (~step[r].on \/ ~step[r].fwd \/ Overwritten = {}))
                  => (phase'[r] = "running" /\ n'[r] = n[r])]_vars

=============================================================================
