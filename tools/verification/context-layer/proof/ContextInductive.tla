-------------------------- MODULE ContextInductive --------------------------
(***************************************************************************)
(* The inductive invariant of the context layer's design (no hazard):      *)
(* IndInv holds initially, is kept by every step of Next, and implies      *)
(* Safety (Coherent, Retained, Keyed, Snapshotted, Isolated, Placement,    *)
(* Reserved, Published, Released, Filled, Windowed, SaltIsolated and      *)
(* TailPrivate of ContextSafety).                                          *)
(* Filled and Windowed are inductive as stated: a commit publishes the     *)
(* private blocks its kept positions fill and drops the blocks its window  *)
(* passes. HandoffKeeps, FaultKeeps, and Recorded are action properties    *)
(* proved over IndInv.                                                     *)
(***************************************************************************)
EXTENDS ContextSafety

(* The assumptions the proof rests on: the design's guards in force        *)
(* (Hazards = {}) and well-formed constants (what every configuration      *)
(* states of its parameters). Contexts is finite so that MaxAhead, the     *)
(* largest `ahead`, exists. The declaration rules: an overwritten context  *)
(* declares neither `ahead`, `after` nor `content`, and a `content`        *)
(* context depends on its own input alone, never on the token after it.   *)
Design == Hazards = {}

Sizes ==
    /\ B \in Nat /\ B >= 1
    /\ MaxLen \in Nat /\ MaxLen >= 1
    /\ MaxBound \in Nat
    /\ MaxInFlight \in Nat
    /\ MaxVersions \in Nat /\ MaxVersions >= 1
    /\ MaxFaults \in Nat /\ MaxMoves \in Nat /\ MaxPreempts \in Nat /\ MaxForgets \in Nat
    /\ IsFiniteSet(Contexts)
    /\ Kind \in [Contexts -> {"append", "overwrite"}]
    /\ Window \in [Contexts -> Nat]
    /\ ByContent \in [Contexts -> BOOLEAN]
    /\ Ahead \in [Contexts -> Nat]
    /\ After \in [Contexts -> 0 .. 1]
    /\ \A c \in Overwritten : Ahead[c] = 0 /\ After[c] = 0 /\ ~ByContent[c]
    /\ \A c \in Contexts : ByContent[c] => After[c] = 0
    /\ Home \in [Requests -> Groups]
    /\ Prompt \in [Requests -> Seq(Vocab)]
    /\ \A r \in Requests : Len(Prompt[r]) >= 1 /\ Len(Prompt[r]) <= MaxLen
    /\ \A s \in Seq(Vocab) : NextToken(s) \in Vocab

-----------------------------------------------------------------------------
(* Value spaces. A step in flight is a record of StepRec. A cell is no     *)
(* position, a private one, or a reference to a shared block by a key of   *)
(* the forms the layer computes. A position's content is nothing, or one   *)
(* of the values the model's computation gives.                            *)
StepRec ==
    [bound : 1 .. MaxLen,
     placed : BOOLEAN,
     fwd : BOOLEAN,
     base : 0 .. MaxLen,
     top : 0 .. MaxLen,
     inputs : Seq(Vocab),
     m : 0 .. MaxLen,
     out : Seq(Vocab),
     watermark : [Contexts -> Nat],
     grew : [Contexts -> SUBSET Indices]]

Keys ==
    {BlockKey(x[1], x[2], Salt[x[3]], x[4], x[5]) : x \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat}
    \cup {SnapKey(x[1], x[2], Salt[x[3]], x[4], x[5]) : x \in Nat \X Contexts \X Requests \X Seq(Vocab) \X Nat}

Cell == {None, Own} \cup {Ref(key) : key \in Keys}

Val ==
    {Nothing}
    \cup {PosContent(x[1], x[2], x[3], x[4]) : x \in Nat \X Contexts \X Seq(Vocab) \X Nat}
    \cup {Draft(x[1], x[2]) : x \in Nat \X Contexts}
    \cup {StateAt(x[1], x[2], x[3], x[4]) : x \in Nat \X Contexts \X Seq(Vocab) \X Nat}

(* Structural types of the variables (the histories `pubs` and `seen` are  *)
(* untyped; `pubs` is constrained by CatalogInv).                          *)
TypeInv ==
    /\ phase \in [Requests -> {"waiting", "running", "done", "free"}]
    /\ rec \in [Requests -> Seq(Vocab)]
    /\ \A r \in Requests : Len(rec[r]) >= 1
    /\ \A r \in Requests : phase[r] \in {"waiting", "running"} => Len(rec[r]) <= MaxLen
    /\ n \in [Requests -> 0 .. MaxLen]
    /\ grp \in [Requests -> Groups]
    /\ tab \in [Requests -> [Contexts -> [Indices -> Cell]]]
    /\ live \in [Requests -> [Contexts -> BOOLEAN]]
    /\ pval \in [Requests -> [Contexts -> [Indices -> [Slots -> Val]]]]
    /\ lval \in [Requests -> [Contexts -> Val]]
    /\ steps \in [Requests -> Seq(StepRec)]
    /\ \A r \in Requests : Len(steps[r]) <= MaxInFlight
    /\ ver \in 1 .. MaxVersions
    /\ faults \in 0 .. MaxFaults
    /\ moves \in 0 .. MaxMoves
    /\ preempts \in 0 .. MaxPreempts
    /\ forgets \in 0 .. MaxForgets

-----------------------------------------------------------------------------
(* The catalogue of shared blocks: each holds what its key names, and a    *)
(* prefix, snapshot or tail key, of a block known or of one a request      *)
(* published, names tokens some request committed.                        *)
CatalogInv ==
    /\ Keyed
    /\ Published
    /\ \A key \in pubs : key[3] \in {"prefix", "snapshot", "tail"} => key[4] \in ever
    \* Every key a group or the tier holds is one some commit published.
    /\ \A s \in shared : s[2] \in pubs
    /\ \A t \in tier : t[1] \in pubs

-----------------------------------------------------------------------------
(* Requests: one that does not run holds nothing; one that runs holds its  *)
(* committed positions short of its record, reserves within MaxLen, holds  *)
(* the private value of each overwritten context and no private position   *)
(* of one.                                                                 *)
ReqInv ==
    \A r \in Requests :
        /\ phase[r] # "running" =>
              /\ n[r] = 0
              /\ steps[r] = <<>>
              /\ tab[r] = Empty
              /\ live[r] = NoLive
              /\ pval[r] = BlankTab
              /\ lval[r] = NoVal
        /\ phase[r] = "running" =>
              /\ n[r] < Len(rec[r])
              /\ Upper(r) <= MaxLen
              /\ live[r] = [c \in Contexts |-> c \in Overwritten]
              /\ \A c \in Appended : lval[r][c] = Nothing
              /\ \A c \in Overwritten, k \in Indices : tab[r][c][k] # Own

(* Isolation of cells: a position not private holds nothing a step wrote, *)
(* a shared block a request holds is one its group knows, and it is named  *)
(* under the request's own isolation key (SaltIsolated).                   *)
IsoInv ==
    /\ \A r \in Requests, c \in Contexts, k \in Indices :
          tab[r][c][k] # Own => pval[r][c][k] = Blank
    /\ \A r \in Requests, c \in Contexts, k \in Indices :
          IsRef(tab[r][c][k]) => Found(grp[r], KeyOf(tab[r][c][k]))
    /\ SaltIsolated

-----------------------------------------------------------------------------
(* Steps in flight: the steps that ran are a prefix, each placed, and each *)
(* ran from the progress the one before it left: its record extends that   *)
(* one's by tokens the model samples.                                      *)
StepInv ==
    \A r \in Running :
        /\ \A i, j \in 1 .. Len(steps[r]) :
              (j < i /\ steps[r][i].fwd) => steps[r][j].fwd
        /\ \A j \in 1 .. Len(steps[r]) : steps[r][j].fwd => steps[r][j].placed
        /\ \A j \in 1 .. Len(steps[r]) :
              steps[r][j].fwd =>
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

(* A running request's private positions lie within its reservation.       *)
OwnBound ==
    \A r \in Running : \A c \in Appended, k \in Indices :
        tab[r][c][k] = Own => (k - 1) * B < UpperC(r, c)

-----------------------------------------------------------------------------
(* Contents. A shared block an appended context maps is a committed block  *)
(* keyed by the record; a private position through the device's progress   *)
(* holds the content of the device's record (strengthened beyond Reads so  *)
(* that full blocks publish what their key names even when a window has    *)
(* passed part of them); an overwritten value is the state after the       *)
(* device's progress; every committed position the window reads is held.  *)
RefInv ==
    \A r \in Running : \A c \in Appended, k \in Indices :
        IsRef(tab[r][c][k]) =>
            /\ k * B <= n[r]
            /\ KeyOf(tab[r][c][k]) = BlockKey(ver, c, Salt[r], rec[r], k)

OwnInv ==
    \A r \in Running : \A c \in Appended, i \in 1 .. DevN(r) :
        tab[r][c][BlockOf(i)] = Own =>
            pval[r][c][BlockOf(i)][SlotOf(i)] = PosContent(ver, c, DevRec(r), i)

LiveInv ==
    \A r \in Running : \A c \in Overwritten :
        lval[r][c] = StateAt(ver, c, DevRec(r), DevN(r))

RetainedInv ==
    \A r \in Running : \A c \in Appended, i \in 1 .. n[r] :
        Reads(r, c, i) => tab[r][c][BlockOf(i)] # None

(* The committed positions of a running request of a declaration that     *)
(* keeps tails are a prefix some request committed: a tail it keeps names  *)
(* committed tokens (Published). Admission starts at a block boundary a    *)
(* prefix key of a tail context names, or at a tail; a commit records the  *)
(* prefixes it commits. Proved over IndInv alongside it (`Inv`).           *)
TailEver ==
    \A r \in Running :
        (n[r] > 0 /\ Contexts # {} /\ TailContexts = Contexts) => Prefix(rec[r], n[r]) \in ever

-----------------------------------------------------------------------------
(* The inductive invariant and the state-invariant safety conjunction.     *)

IndInv ==
    /\ TypeInv
    /\ CatalogInv
    /\ ReqInv
    /\ IsoInv
    /\ StepInv
    /\ Reserved
    /\ OwnBound
    /\ RefInv
    /\ OwnInv
    /\ LiveInv
    /\ RetainedInv
    /\ Filled
    /\ Windowed

Safety ==
    /\ Coherent
    /\ Retained
    /\ Keyed
    /\ Snapshotted
    /\ Isolated
    /\ Placement
    /\ Reserved
    /\ Published
    /\ Released
    /\ Filled
    /\ Windowed
    /\ SaltIsolated
    /\ TailPrivate

=============================================================================
