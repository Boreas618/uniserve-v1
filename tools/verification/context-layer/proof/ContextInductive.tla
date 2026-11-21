-------------------------- MODULE ContextInductive --------------------------
(***************************************************************************)
(* The inductive invariant of the context layer's design (no hazard):      *)
(* IndInv holds initially, is kept by every step of Next, and implies      *)
(* Safety (Coherent, Retained, Keyed, Snapshotted, Isolated, Bounded,      *)
(* Reserved, Published, Released of ContextSafety). HandoffKeeps,          *)
(* FaultKeeps, and Recorded are action properties proved over IndInv.      *)
(***************************************************************************)
EXTENDS ContextSafety

(* The assumptions the proof rests on: the design's guards in force        *)
(* (Hazards = {}) and well-formed constants (what every configuration      *)
(* states of its parameters).                                              *)
Design == Hazards = {}

Sizes ==
    /\ B \in Nat /\ B >= 1
    /\ MaxLen \in Nat /\ MaxLen >= 1
    /\ MaxBound \in Nat
    /\ MaxInFlight \in Nat
    /\ MaxVersions \in Nat /\ MaxVersions >= 1
    /\ MaxFaults \in Nat /\ MaxMoves \in Nat /\ MaxPreempts \in Nat
    /\ IsFiniteSet(Blocks)
    /\ IsFiniteSet(Requests)
    /\ IsFiniteSet(Contexts)
    /\ IsFiniteSet(Groups)
    /\ None \notin Blocks \cup Groups
    /\ Kind \in [Contexts -> {"append", "overwrite"}]
    /\ Window \in [Contexts -> Nat]
    /\ ByContent \in [Contexts -> BOOLEAN]
    /\ Cap \in [Groups -> Nat]
    /\ Home \in [Requests -> Groups]
    /\ Prompt \in [Requests -> Seq(Vocab)]
    /\ \A r \in Requests : Len(Prompt[r]) >= 1 /\ Len(Prompt[r]) <= MaxLen
    /\ \A s \in Seq(Vocab) : NextToken(s) \in Vocab

-----------------------------------------------------------------------------
(* Record type for a step in flight. Kept as a named operator so TypeInv   *)
(* stays compact unless StepRec is explicitly expanded.                    *)
StepRec ==
    [bound : 1 .. MaxBound,
     blk : [Appended -> [Indices -> Blocks \cup {None}]],
     fwd : BOOLEAN,
     base : 0 .. MaxLen,
     top : 0 .. MaxLen,
     inputs : Seq(Vocab),
     m : 0 .. MaxLen,
     out : Seq(Vocab)]

(* Structural types of all variables (excluding history `seen`).           *)
TypeInv ==
    /\ phase \in [Requests -> {"waiting", "running", "done"}]
    /\ rec \in [Requests -> Seq(Vocab)]
    /\ \A r \in Requests : Len(rec[r]) >= 1
    /\ \A r \in Requests : phase[r] # "done" => Len(rec[r]) <= MaxLen
    /\ n \in [Requests -> 0 .. MaxLen]
    /\ grp \in [Requests -> Groups]
    /\ tab \in [Requests -> [Contexts -> [Indices -> Blocks \cup {None}]]]
    /\ live \in [Requests -> [Contexts -> Blocks \cup {None}]]
    /\ steps \in [Requests -> Seq(StepRec)]
    /\ \A r \in Requests : Len(steps[r]) <= MaxInFlight
    /\ bstate \in [Blocks -> {"free", "private", "shared"}]
    /\ DOMAIN bkey = Blocks
    /\ DOMAIN bval = Blocks
    /\ \A b \in Blocks : DOMAIN bval[b] = Slots
    /\ bgrp \in [Blocks -> Groups \cup {None}]
    /\ ver \in 1 .. MaxVersions
    /\ faults \in 0 .. MaxFaults
    /\ moves \in 0 .. MaxMoves
    /\ preempts \in 0 .. MaxPreempts
    /\ ever \subseteq Seq(Vocab)

-----------------------------------------------------------------------------
(* Block state, key structure, and content invariants.                     *)

ValidKeyAt(key, v, ev) ==
    /\ Len(key) = 4
    /\ key[1] \in 1 .. v
    /\ key[2] \in Contexts
    /\ key[3] \in {"content", "prefix", "snapshot"}
    /\ key[4] \in Seq(Vocab)
    /\ key[3] = "content" =>
          key[2] \in Appended /\ ByContent[key[2]] /\ Len(key[4]) = B
    /\ key[3] = "prefix" =>
          key[2] \in Appended /\ ~ByContent[key[2]] /\ Len(key[4]) >= B /\ Len(key[4]) % B = 0 /\ key[4] \in ev
    /\ key[3] = "snapshot" =>
          key[2] \in Overwritten /\ Len(key[4]) >= B /\ Len(key[4]) % B = 0 /\ key[4] \in ev

ValidKey(key) == ValidKeyAt(key, ver, ever)

BlockInv ==
    /\ \A b \in Blocks :
          bstate[b] = "free" => bgrp[b] = None /\ bkey[b] = Nothing /\ bval[b] = Blank
    /\ \A b \in Blocks :
          bstate[b] # "free" => bgrp[b] \in Groups
    /\ \A b \in Blocks :
          bstate[b] = "private" => bkey[b] = Nothing
    /\ \A b \in Blocks :
          bstate[b] = "shared" => ValidKey(bkey[b]) /\ bval[b] = KeyContent(bkey[b])

-----------------------------------------------------------------------------
(* Request phase, table, live-block, and multi-step in-flight invariants.  *)

ReqInv ==
    \A r \in Requests :
        /\ phase[r] # "running" =>
              /\ n[r] = 0
              /\ steps[r] = <<>>
              /\ tab[r] = Empty
              /\ live[r] = NoLive
        /\ phase[r] = "running" =>
              /\ n[r] < Len(rec[r])
              /\ n[r] < MaxLen
              /\ Upper(r) <= MaxLen
              /\ \A c \in Appended : live[r][c] = None
              /\ \A c \in Overwritten :
                    /\ live[r][c] \in Blocks
                    /\ bstate[live[r][c]] = "private"
                    /\ bgrp[live[r][c]] = grp[r]
                    /\ \A k \in Indices :
                          tab[r][c][k] # None =>
                              bstate[tab[r][c][k]] = "shared" /\ bgrp[tab[r][c][k]] = grp[r]
              /\ \A c \in Appended, k \in Indices :
                    tab[r][c][k] # None =>
                        /\ bstate[tab[r][c][k]] # "free"
                        /\ bgrp[tab[r][c][k]] = grp[r]
                        /\ (k - 1) * B < Upper(r)
                        /\ k * B > n[r] => bstate[tab[r][c][k]] = "private"

StepInv ==
    \A r \in Running :
        /\ \A c \in Appended, k \in StepIndices(n[r], Upper(r)) :
              tab[r][c][k] # None /\ bstate[tab[r][c][k]] = "private"
        /\ \A i, j \in 1 .. Len(steps[r]) :
              (j < i /\ steps[r][i].fwd) => steps[r][j].fwd
        /\ \A j \in 1 .. Len(steps[r]) :
              /\ \A c \in Appended, k \in StepIndices(n[r], n[r] + SumBounds(SubSeq(steps[r], 1, j))) :
                    steps[r][j].blk[c][k] = tab[r][c][k]
              /\ steps[r][j].fwd =>
                    LET s == steps[r][j]
                        prevN == IF j = 1 THEN n[r] ELSE steps[r][j - 1].m
                        prevRec == IF j = 1 THEN rec[r] ELSE steps[r][j - 1].out
                    IN
                    /\ s.base = prevN
                    /\ s.top = s.base + s.bound
                    /\ s.base < s.m /\ s.m <= s.top
                    /\ Len(s.inputs) = s.top
                    /\ Len(s.out) >= Len(prevRec)
                    /\ s.m < Len(s.out)
                    /\ Prefix(s.out, Len(prevRec)) = prevRec
                    /\ Prefix(s.out, s.m) = Prefix(s.inputs, s.m)
                    /\ \A p \in (Len(prevRec) + 1) .. Len(s.out) :
                           s.out[p] = NextToken(Prefix(s.out, p - 1))

-----------------------------------------------------------------------------
(* Content coherence (strengthened beyond Reads so full blocks can publish *)
(* cleanly even when partially behind a window) and retention.             *)

ContentInv ==
    \A r \in Running :
        /\ \A c \in Appended, i \in 1 .. DevN(r) :
              tab[r][c][BlockOf(i)] # None =>
                  bval[tab[r][c][BlockOf(i)]][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)
        /\ \A c \in Overwritten :
              bval[live[r][c]][1] = StateAt(ver, c, DevRec(r), DevN(r))

RetainedInv ==
    \A r \in Running : \A c \in Appended, i \in 1 .. n[r] :
        Reads(r, c, i) => tab[r][c][BlockOf(i)] # None

-----------------------------------------------------------------------------
(* Private block uniqueness: each private block belongs to at most one     *)
(* slot of one request, never aliased across requests, contexts, or        *)
(* indices, and never shared between tab and live.                         *)

PrivUnique ==
    /\ \A b \in Blocks : bstate[b] = "private" =>
          \A r1, r2 \in Requests : Holds(r1, b) /\ Holds(r2, b) => r1 = r2
    /\ \A r \in Requests :
          /\ \A c1, c2 \in Appended, k1, k2 \in Indices :
                tab[r][c1][k1] # None /\ tab[r][c1][k1] = tab[r][c2][k2]
                    /\ bstate[tab[r][c1][k1]] = "private"
                    => c1 = c2 /\ k1 = k2
          /\ \A c1, c2 \in Overwritten :
                live[r][c1] # None /\ live[r][c1] = live[r][c2] => c1 = c2
          /\ \A c1 \in Overwritten, c2 \in Contexts, k \in Indices :
                live[r][c1] # None => live[r][c1] # tab[r][c2][k]

-----------------------------------------------------------------------------
(* Function-domain invariants needed for EXCEPT on blocks and slot-wise    *)
(* identity of bval[b] in TLA+ semantics.                                  *)

FcnInv ==
    /\ bkey = [b \in Blocks |-> bkey[b]]
    /\ bval = [b \in Blocks |-> bval[b]]
    /\ \A b \in Blocks : bval[b] = [j \in Slots |-> bval[b][j]]

-----------------------------------------------------------------------------
(* The inductive invariant and the state-invariant safety conjunction.     *)

IndInv ==
    /\ TypeInv
    /\ BlockInv
    /\ ReqInv
    /\ StepInv
    /\ ContentInv
    /\ RetainedInv
    /\ PrivUnique
    /\ Bounded
    /\ FcnInv

Safety ==
    /\ Coherent
    /\ Retained
    /\ Keyed
    /\ Snapshotted
    /\ Isolated
    /\ Bounded
    /\ Reserved
    /\ Published
    /\ Released

=============================================================================
