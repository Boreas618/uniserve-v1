------------------------------ MODULE PlaneProof ------------------------------
(***************************************************************************)
(* The proof that the KV data plane's design keeps its safety properties:  *)
(*     Spec => []Safety        (D1 to D7 and D9)                           *)
(*     Spec => ConfigUntouched (G1)                                        *)
(* under the assumptions Design (no hazard switched on), Sizes (what the   *)
(* configuration states about the constants, `PlaneInductive`) and Cover   *)
(* (every layout gives every head to a rank, `KvPlane`). This module holds *)
(* the assumptions, the lemmas the steps share, initiation and the safety  *)
(* IndInv implies; `PlaneStep1` to `PlaneStep6` prove the inductive step   *)
(* group by group and `PlaneStep` assembles the theorems.                  *)
(***************************************************************************)
EXTENDS PlaneInductive, FiniteSetTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

-----------------------------------------------------------------------------
(* Keys and contents.                                                       *)

LEMMA KeyForm == \A s, p : Key(s, p) = [s |-> s, p |-> p]
  BY Assumptions DEF Key, Design

LEMMA KeysForm == \A k \in Keys : k.s \in Seeds /\ k.p \in Prefixes /\ k = Key(k.s, k.p)
  <1> SUFFICES ASSUME NEW k \in Keys PROVE k.s \in Seeds /\ k.p \in Prefixes /\ k = Key(k.s, k.p)
    OBVIOUS
  <1>1. PICK s \in Seeds, p \in Prefixes : k = Key(s, p)
    BY DEF Keys
  <1>2. k = [s |-> s, p |-> p]
    BY <1>1, KeyForm
  <1>3. k.s = s /\ k.p = p
    BY <1>2
  <1> QED
    BY <1>1, <1>3

LEMMA NoKeyOut == NoKey \notin Keys
  BY KeysForm, Assumptions DEF NoKey, Sizes, NONE

LEMMA KeyEq == \A s1, p1, s2, p2 : Key(s1, p1) = Key(s2, p2) <=> s1 = s2 /\ p1 = p2
  BY KeyForm

(* A page of any content but Absent is not the store's answer for an        *)
(* object it lacks.                                                         *)
LEMMA PageNotAbsent == \A c, l : c # Absent => PageOf(c, l) # AbsentPage
  <1> SUFFICES ASSUME NEW c, NEW l, c # Absent PROVE PageOf(c, l) # AbsentPage
    OBVIOUS
  <1>1. PICK j \in Ranks : TRUE
    BY Assumptions DEF Sizes
  <1>2. PageOf(c, l)[j].c # Absent
    BY DEF PageOf, Slice, Zero, Absent, NONE
  <1>3. AbsentPage[j].c = Absent
    BY DEF AbsentPage
  <1> QED
    BY <1>2, <1>3

LEMMA ContentsDiffer ==
  /\ \A s, p : Page(s, p) # Absent
  /\ \A s, u : \A q \in Requests : Live(s, q, u) # Absent
  /\ Zero # Absent
  <1>1. Absent.p = NONE /\ Absent.u = "absent" /\ NONE # "absent"
    BY DEF Absent, NONE
  <1>2. \A s, p : Page(s, p).u = NONE
    BY DEF Page
  <1>3. \A s, q, u : Live(s, q, u).q = q /\ Absent.q = NONE /\ Live(s, q, u).u = u
    BY DEF Live, Absent
  <1>4. \A s, u : \A q \in Requests : Live(s, q, u) # Absent
    <2> SUFFICES ASSUME NEW s, NEW u, NEW q \in Requests, Live(s, q, u) = Absent PROVE FALSE
      OBVIOUS
    <2>1. q # NONE
      BY Assumptions DEF Sizes
    <2> QED
      BY <1>1, <1>3, <2>1
  <1>5. Zero.u = NONE
    BY DEF Zero
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5

(* The want of a full item is the page its key names.                       *)
LEMMA WantFull == \A q \in Requests : \A i, s : i \in Full[q] => Want(q, i, s) = Page(s, Prefix[q][i])
  BY DEF Want

LEMMA WantUnkeyed == \A q \in Requests : \A i, s : i \in Unkeyed => Want(q, i, s) = Live(s, q, i)
  BY Assumptions DEF Want, Sizes, FullNames

LEMMA ItemKeyFull == \A q \in Requests : \A i : i \in Full[q] => ItemKey(q, i) = Key(ds[q], Prefix[q][i])
  BY DEF ItemKey

(* Gathering heads from a page that holds c gives c's slice of them: the   *)
(* resharding of a whole page is faithful (T4 and Cover).                   *)
LEMMA GatherHolds ==
  ASSUME NEW f \in Frames, NEW c, NEW H \in SUBSET Heads, Holds(f, c)
  PROVE  Gather(f, H) = Slice(c, H)
  <1> DEFINE l == Lay(f)
             from == {j \in Ranks : Part[l][j] \cap H # {}}
  <1>1. l \in Layouts /\ Part[l] \in [Ranks -> SUBSET Heads]
    BY Assumptions DEF Sizes, Lay
  <1>2. \A j \in Ranks : content[f][j] = Slice(c, Part[l][j])
    BY DEF Holds, PageOf
  <1>3. CASE H = {}
    BY <1>3 DEF Gather, Slice
  <1>4. CASE H # {}
    <2>1. from # {}
      <3>1. PICK x \in H : TRUE
        BY <1>4
      <3>2. x \in UNION {Part[l][j] : j \in Ranks}
        BY <1>1, Cover
      <3> QED
        BY <3>2
    <2>2. \A j \in from : content[f][j].c = c
      BY <1>2 DEF Slice
    <2>3. content[f][CHOOSE j \in from : TRUE].c = c
      BY <2>1, <2>2
    <2>4. \A j \in from : content[f][j] = Slice(c, Part[l][j])
      BY <1>2
    <2> QED
      BY <2>1, <2>3, <2>4 DEF Gather
  <1> QED
    BY <1>3, <1>4

(* A set whose elements are all equal has at most one.                      *)
LEMMA AtMostOne == ASSUME NEW S, \A x, y \in S : x = y PROVE Cardinality(S) <= 1
  <1>1. CASE S = {}
    BY <1>1, FS_EmptySet
  <1>2. CASE S # {}
    <2>1. PICK x \in S : TRUE
      BY <1>2
    <2>2. S = {x}
      BY <2>1
    <2> QED
      BY <2>2, FS_Singleton
  <1> QED
    BY <1>1, <1>2

-----------------------------------------------------------------------------
(* The pages a request holds, by the clauses on its prefill and decode.     *)
LEMMA PrefillHeld ==
  ASSUME IndInv, NEW q \in Requests, pstate[q] = "computed", NEW i \in ItemsOf(q)
  PROVE  /\ pf[q][i] \in Frames /\ FrameReplica[pf[q][i]] = rp[q]
         /\ owner[pf[q][i]] = q \/ q \in pins[pf[q][i]]
  BY DEF IndInv, PrefillInv, PrefillOf, ItemsOf

LEMMA DecodeHeld ==
  ASSUME IndInv, NEW q \in Requests, Active(q), NEW i \in ItemsOf(q), df[q][i] # NONE
  PROVE  /\ HasPages(q)
         /\ df[q][i] \in Frames /\ FrameReplica[df[q][i]] = rd[q]
         /\ owner[df[q][i]] = q \/ q \in pins[df[q][i]]
         /\ via[q][i] # "hit" => owner[df[q][i]] = q
  <1>1. i \in Items
    BY DEF ItemsOf, Items, FullNames
  <1>2. HasPages(q)
    BY <1>1 DEF IndInv, DecodeInv, DecodeOf
  <1> QED
    BY <1>2 DEF IndInv, DecodeInv, DecodeOf

(* The pages of a request end distinct prefixes.                           *)
LEMMA PrefixDistinct ==
  \A q \in Requests : \A i, j \in Full[q] : i # j => Prefix[q][i] # Prefix[q][j]
  BY Assumptions DEF Sizes

(* The clause on a request's decode in five parts, so that a step can show *)
(* each part apart.                                                         *)
DA(x) ==
    HasPages(x) =>
        /\ phase[x] # "new"
        /\ \A i \in Items : i \notin ItemsOf(x) => fill[x][i] = NONE /\ via[x][i] = NONE
        /\ \A i \in ItemsOf(x) : fill[x][i] # NONE /\ df[x][i] \in Frames
DB(x) == ~HasPages(x) => \A i \in Items : df[x][i] = NONE /\ via[x][i] = NONE
DC(x) ==
    HasPages(x) /\ Active(x) =>
        /\ \A i \in ItemsOf(x) :
              /\ FrameReplica[df[x][i]] = rd[x]
              /\ via[x][i] = "hit" =>
                    i \in Full[x] /\ fill[x][i] = "ok"
                    /\ fkey[df[x][i]] = ItemKey(x, i) /\ x \in pins[df[x][i]]
              /\ via[x][i] # "hit" => owner[df[x][i]] = x
        /\ \A i, j \in ItemsOf(x) : i # j => df[x][i] # df[x][j]
DD(x) ==
    /\ phase[x] = "routed" =>
          /\ \A i \in Items : fill[x][i] \in {NONE, "ok", "wait"} /\ via[x][i] \in {NONE, "hit"}
          /\ \A i \in Items : fill[x][i] = "ok" <=> via[x][i] = "hit"
    /\ phase[x] \in {"handoff", "decode"} => HasPages(x)
    /\ phase[x] = "decode" => \A i \in ItemsOf(x) : Delivered(x, i)
DE(x) ==
    \A i \in ItemsOf(x) :
        /\ via[x][i] \in {"push", "read"} => ps[x] = ds[x]
        /\ via[x][i] \in {"pull_host", "pull_store"} => i \in Full[x]
        /\ phase[x] = "handoff" /\ via[x][i] = "push" /\ fill[x][i] = "wait" => pstate[x] = "computed"

LEMMA DecodeSplit == \A x : DecodeOf(x) <=> DA(x) /\ DB(x) /\ DC(x) /\ DD(x) /\ DE(x)
  BY DEF DecodeOf, DA, DB, DC, DD, DE

LEMMA DecodeSplitNext == \A x : DecodeOf(x)' <=> DA(x)' /\ DB(x)' /\ DC(x)' /\ DD(x)' /\ DE(x)'
  BY DEF DecodeOf, DA, DB, DC, DD, DE

(* A request's clause on its decode holds after a step that leaves its      *)
(* route, items and fills alone, the keys and owners of the pages it holds  *)
(* and its pins on them, and keeps the prefill computed while a push it     *)
(* chose waits.                                                             *)
LEMMA DecodeKeptBy ==
  ASSUME NEW x \in Requests, DecodeOf(x),
         phase'[x] = phase[x], rd'[x] = rd[x], ps'[x] = ps[x], ds'[x] = ds[x],
         fill'[x] = fill[x], via'[x] = via[x], df'[x] = df[x],
         \A i \in ItemsOf(x) : phase[x] = "handoff" /\ via[x][i] = "push" /\ fill[x][i] = "wait"
                                => pstate'[x] = "computed",
         HasPages(x) /\ Active(x) =>
            \A i \in ItemsOf(x) :
                /\ fkey'[df[x][i]] = fkey[df[x][i]]
                /\ owner'[df[x][i]] = owner[df[x][i]]
                /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
  PROVE  DecodeOf(x)'
  <1>1. HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
    BY DEF HasPages, Active
  <1>2. \A i : ItemKey(x, i)' = ItemKey(x, i) /\ Delivered(x, i)' = Delivered(x, i)
    BY DEF ItemKey, Delivered
  <1>3. DA(x) /\ DB(x) /\ DC(x) /\ DD(x) /\ DE(x)
    BY DecodeSplit
  <1>4. DA(x)' /\ DB(x)'
    BY <1>1, <1>3 DEF DA, DB
  <1>5. DC(x)'
    <2> SUFFICES ASSUME HasPages(x)', Active(x)'
                 PROVE  /\ \A i \in ItemsOf(x) :
                              /\ FrameReplica[df'[x][i]] = rd'[x]
                              /\ via'[x][i] = "hit" =>
                                    i \in Full[x] /\ fill'[x][i] = "ok"
                                    /\ fkey'[df'[x][i]] = ItemKey(x, i)' /\ x \in pins'[df'[x][i]]
                              /\ via'[x][i] # "hit" => owner'[df'[x][i]] = x
                        /\ \A i, j \in ItemsOf(x) : i # j => df'[x][i] # df'[x][j]
      BY DEF DC
    <2>1. HasPages(x) /\ Active(x)
      BY <1>1
    <2>2. \A i \in ItemsOf(x) :
            /\ FrameReplica[df[x][i]] = rd[x]
            /\ via[x][i] = "hit" =>
                  i \in Full[x] /\ fill[x][i] = "ok"
                  /\ fkey[df[x][i]] = ItemKey(x, i) /\ x \in pins[df[x][i]]
            /\ via[x][i] # "hit" => owner[df[x][i]] = x
      BY <2>1, <1>3 DEF DC
    <2>3. \A i, j \in ItemsOf(x) : i # j => df[x][i] # df[x][j]
      BY <2>1, <1>3 DEF DC
    <2>4. \A i \in ItemsOf(x) : /\ fkey'[df[x][i]] = fkey[df[x][i]]
                                /\ owner'[df[x][i]] = owner[df[x][i]]
                                /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
      BY <2>1
    <2> QED
      BY <2>2, <2>3, <2>4, <1>2
  <1>6. DD(x)'
    BY <1>1, <1>2, <1>3 DEF DD
  <1>7. DE(x)'
    BY <1>3 DEF DE
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, DecodeSplitNext

LEMMA DecodeKept ==
  ASSUME NEW x \in Requests, DecodeOf(x),
         phase'[x] = phase[x], rd'[x] = rd[x], ps'[x] = ps[x], ds'[x] = ds[x],
         fill'[x] = fill[x], via'[x] = via[x], df'[x] = df[x],
         pstate[x] = "computed" => pstate'[x] = "computed",
         HasPages(x) /\ Active(x) =>
            \A i \in ItemsOf(x) :
                /\ fkey'[df[x][i]] = fkey[df[x][i]]
                /\ owner'[df[x][i]] = owner[df[x][i]]
                /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
  PROVE  DecodeOf(x)'
  <1>1. \A i \in ItemsOf(x) : phase[x] = "handoff" /\ via[x][i] = "push" /\ fill[x][i] = "wait"
                                => pstate'[x] = "computed"
    BY DEF DecodeOf
  <1> QED
    BY <1>1, DecodeKeptBy

-----------------------------------------------------------------------------
(* What a free device page is not: a page of a request's prefill or decode  *)
(* while they hold it, a page a copy or a move touches, a leased page.      *)
LEMMA FreeUnused ==
  ASSUME IndInv, NEW r, NEW f \in FreeFrames(r)
  PROVE  /\ f \in Frames /\ FrameReplica[f] = r
         /\ owner[f] = NONE /\ fkey[f] = NoKey /\ pins[f] = {} /\ lease[f] = {}
         /\ \A q \in Requests : pstate[q] = "computed" => \A i \in ItemsOf(q) : pf[q][i] # f
         /\ \A q \in Requests : Active(q) => \A i \in ItemsOf(q) : df[q][i] # f
         /\ \A t \in xfers : t.dst # f /\ (t.held => t.src # f)
         /\ \A m \in moves : m.src # f /\ m.dst # f
  <1> USE Assumptions DEF Design, Sizes
  <1>1. f \in Frames /\ FrameReplica[f] = r /\ owner[f] = NONE /\ fkey[f] = NoKey /\ pins[f] = {}
        /\ lease[f] = {} /\ f \notin Held
    BY DEF FreeFrames, FramesOf, Free, Unleased
  <1>2. \A q \in Requests : pstate[q] = "computed" => \A i \in ItemsOf(q) : pf[q][i] # f
    BY <1>1, PrefillHeld
  <1>3. \A q \in Requests : Active(q) => \A i \in ItemsOf(q) : df[q][i] # f
    BY <1>1, DecodeHeld
  <1>4. \A t \in xfers : t.dst # f /\ (t.held => t.src # f)
    BY <1>1 DEF Held
  <1>5. \A m \in moves : m.src # f /\ m.dst # f
    BY <1>1 DEF Held, IndInv, MoveInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5

-----------------------------------------------------------------------------
(* Each clause of IndInv holds after a step that leaves the variables it   *)
(* reads unchanged.                                                         *)
LEMMA TypeKept ==
  ASSUME TypeInv,
         UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, seed>>,
         UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill>>
  PROVE  TypeInv'
  BY DEF TypeInv

LEMMA RouteKept ==
  ASSUME RouteInv, UNCHANGED <<phase, pstate, fill, rp, rd, ps, ds, pf>>
  PROVE  RouteInv'
  BY DEF RouteInv, RouteOf

LEMMA PrefillKept ==
  ASSUME PrefillInv, UNCHANGED <<pstate, pf, rp, content, ps, fkey, pins, owner>>
  PROVE  PrefillInv'
  BY DEF PrefillInv, PrefillOf, Holds

LEMMA DecodeKeptAll ==
  ASSUME DecodeInv, UNCHANGED <<fill, via, df, phase, rd, fkey, pins, owner, ds, ps, pstate>>
  PROVE  DecodeInv'
  BY DEF DecodeInv, DecodeOf, HasPages, Active, ItemKey, Delivered

LEMMA CopyKept ==
  ASSUME CopyInv, UNCHANGED <<xfers, phase, fill, df, via, pf, pstate, ds, hkey>>
  PROVE  CopyInv'
  BY DEF CopyInv, CopyOk, ItemKey, Lay

LEMMA OwnKept ==
  ASSUME OwnInv, UNCHANGED <<owner, pstate, pf, fill, phase, df, via>>
  PROVE  OwnInv'
  BY DEF OwnInv, HasPages, Active

LEMMA LeaseKept ==
  ASSUME LeaseInv, UNCHANGED <<lease, pstate, pf>>
  PROVE  LeaseInv'
  BY DEF LeaseInv

LEMMA MoveKept ==
  ASSUME MoveInv, UNCHANGED <<moves, fkey, hkey>>
  PROVE  MoveInv'
  BY DEF MoveInv, Hosted, SlotsOf

LEMMA KeyKept ==
  ASSUME KeyInv, UNCHANGED <<fkey, content, hkey, hcontent, store, owner, pins>>
  PROVE  KeyInv'
  BY DEF KeyInv, Holds

LEMMA RestKept ==
  ASSUME Faithful, Filled, Resharded,
         UNCHANGED <<misread, phase, fill, df, content, ds, xfers, lease, ps>>
  PROVE  Faithful' /\ Filled' /\ Resharded'
  BY DEF Faithful, Filled, Resharded, Holds, Active, Delivered

(* A get's key is a key: the item's, under the decode's seed.               *)
LEMMA GetKeyed ==
  ASSUME IndInv, NEW t \in xfers, t.kind = "get"
  PROVE  t.k \in Keys /\ t.k # NoKey
  <1>1. CopyOk(t)
    BY DEF IndInv, CopyInv
  <1>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ phase[t.q] = "handoff" /\ t.k = ItemKey(t.q, t.i)
        /\ via[t.q][t.i] \in {"pull_host", "pull_store"}
    BY <1>1 DEF CopyOk
  <1>3. t.i \in Full[t.q] /\ ds[t.q] \in Seeds
    BY <1>2 DEF IndInv, DecodeInv, DecodeOf, RouteInv, RouteOf
  <1>4. Prefix[t.q][t.i] \in Prefixes
    BY <1>2, <1>3, Assumptions DEF Sizes
  <1>a. t.k = Key(ds[t.q], Prefix[t.q][t.i])
    BY <1>2, <1>3, ItemKeyFull
  <1>b. <<ds[t.q], Prefix[t.q][t.i]>> \in Seeds \X Prefixes
    BY <1>3, <1>4
  <1>5. \E x \in Seeds \X Prefixes : t.k = Key(x[1], x[2])
    BY <1>a, <1>b
  <1>6. t.k \in Keys
    BY <1>5 DEF Keys
  <1> QED
    BY <1>6, NoKeyOut

-----------------------------------------------------------------------------
THEOREM InitInv == Init => IndInv
<1> SUFFICES ASSUME Init PROVE IndInv
  OBVIOUS
<1> USE Assumptions DEF Init, Design, Sizes, NONE
<1>1. TypeInv
  <2>1. DOMAIN content = Frames /\ \A f \in Frames : DOMAIN content[f] = Ranks
        /\ \A f0 \in Frames : content[f0] = [j \in Ranks |-> content[f0][j]]
    BY DEF PageOf
  <2>2. fkey \in [Frames -> Keys \cup {NoKey}] /\ owner \in [Frames -> Requests \cup {NONE}]
        /\ pins \in [Frames -> SUBSET Requests] /\ lease \in [Frames -> SUBSET Requests]
        /\ hkey \in [Slots -> Keys \cup {NoKey}] /\ DOMAIN hcontent = Slots
        /\ DOMAIN store = Keys /\ \A k \in Keys : DOMAIN store[k] = Layouts
    OBVIOUS
  <2>3. seed \in [Replicas -> Seeds] /\ phase \in [Requests -> Phases]
        /\ rp \in [Requests -> Replicas \cup {NONE}] /\ rd \in [Requests -> Replicas \cup {NONE}]
        /\ ps \in [Requests -> Seeds \cup {NONE}] /\ ds \in [Requests -> Seeds \cup {NONE}]
        /\ pstate \in [Requests -> {"none", "computed", "released"}]
    BY DEF Phases
  <2>4. pf \in [Requests -> [Items -> Frames \cup {NONE}]] /\ df \in [Requests -> [Items -> Frames \cup {NONE}]]
        /\ via \in [Requests -> [Items -> Ways]] /\ fill \in [Requests -> [Items -> Fills]]
    BY DEF Ways, Fills
  <2> QED
    BY <2>1, <2>2, <2>3, <2>4 DEF TypeInv
<1>2. RouteInv /\ PrefillInv /\ LeaseInv
  BY DEF RouteInv, RouteOf, PrefillInv, LeaseInv
<1>3. DecodeInv
  <2>1. \A q \in Requests : ItemsOf(q) \subseteq Items
    BY DEF ItemsOf, Items, FullNames
  <2>2. \A q \in Requests : ~HasPages(q) /\ phase[q] = "new"
    BY DEF HasPages
  <2>3. \A q \in Requests : \A i \in Items : df[q][i] = NONE /\ via[q][i] = NONE /\ fill[q][i] = NONE
    OBVIOUS
  <2>4. \A q \in Requests : DecodeOf(q)
    <3> SUFFICES ASSUME NEW q \in Requests PROVE DecodeOf(q)
      OBVIOUS
    <3>1. ~HasPages(q) /\ phase[q] = "new" /\ \A i \in Items : df[q][i] = NONE /\ via[q][i] = NONE
      BY <2>2, <2>3
    <3>2. \A i \in ItemsOf(q) : via[q][i] = NONE
      BY <3>1, <2>1
    <3> QED
      BY <3>1, <3>2 DEF DecodeOf
  <2> QED
    BY <2>4 DEF DecodeInv
<1>4. CopyInv /\ MoveInv /\ OwnInv
  BY DEF CopyInv, MoveInv, OwnInv
<1>5. KeyInv
  BY NoKeyOut DEF KeyInv
<1>6. Faithful /\ Filled /\ Resharded
  BY DEF Faithful, Filled, Resharded, Active
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF IndInv

THEOREM InvSafe == IndInv => Safety
<1> SUFFICES ASSUME IndInv PROVE Safety
  OBVIOUS
<1> USE Assumptions DEF Design, Sizes
<1>1. Faithful /\ Filled /\ Resharded
  BY DEF IndInv
<1>5. Reserved /\ UnkeyedPushed
  <2> SUFFICES ASSUME NEW t \in xfers
               PROVE  owner[t.dst] = t.q /\ FrameReplica[t.dst] = rd[t.q]
                      /\ (t.kind = "get" => t.i \in Full[t.q])
    BY DEF Reserved, UnkeyedPushed
  <2>1. CopyOk(t)
    BY DEF IndInv, CopyInv
  <2>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ Active(t.q) /\ t.dst = df[t.q][t.i]
        /\ via[t.q][t.i] \in {"push", "read", "pull_host", "pull_store"}
    BY <2>1 DEF CopyOk, Active
  <2>3. df[t.q][t.i] # NONE
    BY <2>1 DEF IndInv, DecodeInv, DecodeOf, CopyOk, HasPages
  <2>4. owner[t.dst] = t.q /\ FrameReplica[t.dst] = rd[t.q]
    BY <2>2, <2>3, DecodeHeld
  <2>5. t.kind = "get" => t.i \in Full[t.q]
    BY <2>1, <2>2 DEF IndInv, DecodeInv, DecodeOf, CopyOk
  <2> QED
    BY <2>4, <2>5
<1>6. Holding
  <2>1. \A q \in Requests : Active(q) =>
          \A i \in ItemsOf(q) : df[q][i] # NONE => owner[df[q][i]] = q \/ q \in pins[df[q][i]]
    BY DecodeHeld
  <2>2. \A q \in Requests : pstate[q] = "computed" =>
          \A i \in ItemsOf(q) : pf[q][i] # NONE => owner[pf[q][i]] = q \/ q \in pins[pf[q][i]]
    BY PrefillHeld
  <2>3. \A t \in xfers : t.held =>
          CASE t.kind = "push" -> owner[t.src] = t.q \/ t.q \in pins[t.src]
            [] t.src = STORE -> TRUE
            [] OTHER -> hkey[t.src] = t.k
    <3> SUFFICES ASSUME NEW t \in xfers, t.held
                 PROVE  CASE t.kind = "push" -> owner[t.src] = t.q \/ t.q \in pins[t.src]
                           [] t.src = STORE -> TRUE
                           [] OTHER -> hkey[t.src] = t.k
      OBVIOUS
    <3>1. CopyOk(t)
      BY DEF IndInv, CopyInv
    <3>2. CASE t.kind = "push"
      <4>1. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ t.src = pf[t.q][t.i] /\ pstate[t.q] = "computed"
        BY <3>1, <3>2 DEF CopyOk
      <4> QED
        BY <3>2, <4>1, PrefillHeld
    <3>3. CASE t.kind = "read"
      BY <3>1, <3>3 DEF CopyOk
    <3>4. CASE t.kind = "get"
      <4>1. t.src = STORE \/ (t.src \in Slots /\ hkey[t.src] = t.k)
        BY <3>1, <3>4 DEF CopyOk
      <4> QED
        BY <3>4, <4>1
    <3> QED
      BY <3>1, <3>2, <3>3, <3>4 DEF CopyOk
  <2>4. \A m \in moves : m.held =>
          CASE m.from = "device" -> fkey[m.src] = m.k
            [] m.from = "host" -> hkey[m.src] = m.k
            [] OTHER -> TRUE
    BY DEF IndInv, MoveInv
  <2> QED
    BY <2>1, <2>2, <2>3, <2>4 DEF Holding
<1>2. Integrity
  <2>2. \A k \in Keys : Page(k.s, k.p) \in Content /\ Matches(k, Page(k.s, k.p))
    <3> SUFFICES ASSUME NEW k \in Keys PROVE Page(k.s, k.p) \in Content /\ Matches(k, Page(k.s, k.p))
      OBVIOUS
    <3>1. k.s \in Seeds /\ k.p \in Prefixes /\ k.p # NONE
      BY KeysForm
    <3>2. <<k.s, k.p>> \in Seeds \X Prefixes
      BY <3>1
    <3>3. Page(k.s, k.p) \in Content
      BY <3>2 DEF Content
    <3>4. Matches(k, Page(k.s, k.p))
      BY <3>1 DEF Matches, Page
    <3> QED
      BY <3>3, <3>4
  <2>3. \A f \in Frames : fkey[f] # NoKey =>
          \E c \in Content : Matches(fkey[f], c) /\ content[f] = PageOf(c, Lay(f))
    BY <2>2 DEF IndInv, TypeInv, KeyInv, Holds
  <2>4. \A h \in Slots : hkey[h] # NoKey =>
          \E c \in Content : Matches(hkey[h], c) /\ hcontent[h] = PageOf(c, SlotLayout[h])
    BY <2>2 DEF IndInv, TypeInv, KeyInv
  <2>5. \A k \in Keys, l \in Layouts : store[k][l] # AbsentPage =>
          \E c \in Content : Matches(k, c) /\ store[k][l] = PageOf(c, l)
    BY <2>2 DEF IndInv, KeyInv
  <2> QED
    BY <2>3, <2>4, <2>5 DEF Integrity
<1>3. LeaseHeld
  <2> SUFFICES ASSUME NEW f \in Frames, NEW q \in lease[f] PROVE owner[f] = q \/ q \in pins[f]
    BY DEF LeaseHeld
  <2>1. q \in Requests
    BY DEF IndInv, TypeInv
  <2>2. pstate[q] = "computed" /\ \E i \in ItemsOf(q) : pf[q][i] = f
    BY <2>1 DEF IndInv, LeaseInv
  <2>3. PICK i \in ItemsOf(q) : pf[q][i] = f
    BY <2>2
  <2> QED
    BY <2>1, <2>2, <2>3, PrefillHeld
<1>4. OneKey
  <2>1. \A r \in Replicas, k \in Keys : Cardinality(Cached(r, k)) <= 1
    <3> SUFFICES ASSUME NEW r \in Replicas, NEW k \in Keys PROVE Cardinality(Cached(r, k)) <= 1
      OBVIOUS
    <3>1. \A x, y \in Cached(r, k) : x = y
      BY NoKeyOut DEF IndInv, KeyInv, Cached, FramesOf
    <3> QED
      BY <3>1, AtMostOne
  <2>2. \A n \in Nodes, k \in Keys, l \in Layouts : Cardinality(Hosted(n, k, l)) <= 1
    <3> SUFFICES ASSUME NEW n \in Nodes, NEW k \in Keys, NEW l \in Layouts
                 PROVE Cardinality(Hosted(n, k, l)) <= 1
      OBVIOUS
    <3>1. \A x, y \in Hosted(n, k, l) : x = y
      BY NoKeyOut DEF IndInv, KeyInv, Hosted, SlotsOf
    <3> QED
      BY <3>1, AtMostOne
  <2>3. \A f \in Frames : owner[f] # NONE => fkey[f] = NoKey
    BY DEF IndInv, KeyInv
  <2> QED
    BY <2>1, <2>2, <2>3 DEF OneKey
<1> QED
  BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Safety
=============================================================================
