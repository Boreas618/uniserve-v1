--------------------------- MODULE PlaneInductive ---------------------------
(***************************************************************************)
(* The inductive invariant of the KV data plane's design (no hazard):      *)
(* IndInv holds initially, is kept by every step of Next, and implies      *)
(* Safety (D1 to D7 and D9 of PlaneSafety); D3 to D6 follow from the        *)
(* clauses on the pages, copies and moves, D1, D2 and D7 are clauses of it. *)
(* G1 is an action property that holds of every step directly. Each        *)
(* conjunct is a named clause so that the proof and the model checker can   *)
(* name the clause a step breaks.                                           *)
(***************************************************************************)
EXTENDS PlaneSafety

(* The assumptions the proof rests on, of the configuration: the design's   *)
(* guards in force, the constants well formed, the names of the model's     *)
(* values distinct, every layout covering every head (the ASSUME of         *)
(* KvPlane), at least one rank, and the pages of a request ending distinct  *)
(* prefixes.                                                                *)
Design == Hazards = {}

Sizes ==
    /\ ReplicaNode \in [Replicas -> Nodes]
    /\ FrameReplica \in [Frames -> Replicas]
    /\ SlotNode \in [Slots -> Nodes]
    /\ Part \in [Layouts -> [Ranks -> SUBSET Heads]]
    /\ ReplicaLayout \in [Replicas -> Layouts]
    /\ SlotLayout \in [Slots -> Layouts]
    /\ Full \in [Requests -> SUBSET FullNames]
    /\ \A q \in Requests : Prefix[q] \in [Full[q] -> Prefixes]
    /\ \A q \in Requests : \A i, j \in Full[q] : i # j => Prefix[q][i] # Prefix[q][j]
    /\ FullNames \cap Unkeyed = {}
    /\ InitialSeed \in [Replicas -> Seeds]
    /\ InitialRole \in [Replicas -> Roles]
    /\ MaxSwitches \in Nat /\ MaxMoves \in Nat
    /\ Ranks # {}
    /\ NONE \notin Requests \cup Frames \cup Replicas \cup Seeds \cup Items \cup Prefixes
    /\ STORE \notin Frames \cup Slots
    /\ Frames \cap Slots = {}
    /\ "any" \notin Seeds

-----------------------------------------------------------------------------
(* The request's items and its route.                                       *)
Fills == {NONE, "ok", "wait", "moving", "miss", "redone"}
Ways == {NONE, "hit", "compute", "push", "read", "pull_host", "pull_store"}
Phases == {"new", "routed", "handoff", "decode", "done"}

(* Whether the decode has reserved request q's pages.                       *)
HasPages(q) == \E i \in Items : fill[q][i] # NONE

TypeInv ==
    /\ DOMAIN content = Frames /\ \A f \in Frames : DOMAIN content[f] = Ranks
    /\ \A f \in Frames : content[f] = [j \in Ranks |-> content[f][j]]
    /\ fkey \in [Frames -> Keys \cup {NoKey}]
    /\ owner \in [Frames -> Requests \cup {NONE}]
    /\ pins \in [Frames -> SUBSET Requests]
    /\ lease \in [Frames -> SUBSET Requests]
    /\ hkey \in [Slots -> Keys \cup {NoKey}]
    /\ DOMAIN hcontent = Slots
    /\ DOMAIN store = Keys /\ \A k \in Keys : DOMAIN store[k] = Layouts
    /\ seed \in [Replicas -> Seeds]
    /\ phase \in [Requests -> Phases]
    /\ rp \in [Requests -> Replicas \cup {NONE}]
    /\ rd \in [Requests -> Replicas \cup {NONE}]
    /\ ps \in [Requests -> Seeds \cup {NONE}]
    /\ ds \in [Requests -> Seeds \cup {NONE}]
    /\ pstate \in [Requests -> {"none", "computed", "released"}]
    /\ pf \in [Requests -> [Items -> Frames \cup {NONE}]]
    /\ df \in [Requests -> [Items -> Frames \cup {NONE}]]
    /\ via \in [Requests -> [Items -> Ways]]
    /\ fill \in [Requests -> [Items -> Fills]]

(* A request routed is bound to two replicas and their seeds; one not yet   *)
(* routed has done nothing.                                                 *)
RouteOf(q) ==
    /\ phase[q] = "new" => pstate[q] = "none" /\ \A i \in Items : fill[q][i] = NONE
    /\ phase[q] # "new" =>
          /\ rp[q] \in Replicas /\ rd[q] \in Replicas /\ rp[q] # rd[q]
          /\ ps[q] \in Seeds /\ ds[q] \in Seeds
    /\ phase[q] \in {"handoff", "decode"} => pstate[q] # "none"
    /\ pstate[q] # "none" => \A i \in ItemsOf(q) : pf[q][i] \in Frames

RouteInv == \A q \in Requests : RouteOf(q)

(* The prefill's pages while it holds them: each item's page on the         *)
(* prefill's replica, holding what the request needs, a full page cached   *)
(* under its key and pinned, an unkeyed item private.                       *)
PrefillOf(q, i) ==
    /\ pf[q][i] \in Frames
    /\ FrameReplica[pf[q][i]] = rp[q]
    /\ Holds(pf[q][i], Want(q, i, ps[q]))
    /\ i \in Full[q] => fkey[pf[q][i]] = Key(ps[q], Prefix[q][i]) /\ q \in pins[pf[q][i]]
    /\ i \in Unkeyed => owner[pf[q][i]] = q

PrefillInv == \A q \in Requests : pstate[q] = "computed" => \A i \in ItemsOf(q) : PrefillOf(q, i)

(* The decode's pages once reserved: each item's page on the decode's       *)
(* replica, a hit cached under the item's key and pinned, every other      *)
(* private to the request, all distinct; the fill and the way of each item  *)
(* agree with the phase.                                                    *)
DecodeOf(q) ==
    /\ HasPages(q) =>
          /\ phase[q] # "new"
          /\ \A i \in Items : i \notin ItemsOf(q) => fill[q][i] = NONE /\ via[q][i] = NONE
          /\ \A i \in ItemsOf(q) : fill[q][i] # NONE /\ df[q][i] \in Frames
    /\ ~HasPages(q) => \A i \in Items : df[q][i] = NONE /\ via[q][i] = NONE
    /\ HasPages(q) /\ Active(q) =>
          /\ \A i \in ItemsOf(q) :
                /\ FrameReplica[df[q][i]] = rd[q]
                /\ via[q][i] = "hit" =>
                      i \in Full[q] /\ fill[q][i] = "ok"
                      /\ fkey[df[q][i]] = ItemKey(q, i) /\ q \in pins[df[q][i]]
                /\ via[q][i] # "hit" => owner[df[q][i]] = q
          /\ \A i, j \in ItemsOf(q) : i # j => df[q][i] # df[q][j]
    /\ phase[q] = "routed" =>
          /\ \A i \in Items : fill[q][i] \in {NONE, "ok", "wait"} /\ via[q][i] \in {NONE, "hit"}
          /\ \A i \in Items : fill[q][i] = "ok" <=> via[q][i] = "hit"
    /\ phase[q] \in {"handoff", "decode"} => HasPages(q)
    /\ phase[q] = "decode" => \A i \in ItemsOf(q) : Delivered(q, i)
    /\ \A i \in ItemsOf(q) :
          /\ via[q][i] \in {"push", "read"} => ps[q] = ds[q]
          /\ via[q][i] \in {"pull_host", "pull_store"} => i \in Full[q]
          /\ phase[q] = "handoff" /\ via[q][i] = "push" /\ fill[q][i] = "wait" =>
                pstate[q] = "computed"

DecodeInv == \A q \in Requests : DecodeOf(q)

(* Copies in flight: one per item at most, each of a request in its         *)
(* handoff whose item is moving, from its prefill's page or a tier into its *)
(* decode's page; an item moving has its copy.                              *)
CopyOk(t) ==
    /\ t = Copy(t.kind, t.q, t.i, t.src, t.dst, t.k, t.l, t.held, t.left)
    /\ t.kind \in {"push", "read", "get"}
    /\ t.q \in Requests
    /\ t.i \in ItemsOf(t.q)
    /\ phase[t.q] = "handoff"
    /\ fill[t.q][t.i] = "moving"
    /\ t.dst = df[t.q][t.i]
    /\ t.kind \in {"push", "read"} =>
          /\ via[t.q][t.i] = t.kind
          /\ t.src = pf[t.q][t.i]
          /\ t.held = (t.kind = "push")
          /\ t.left \subseteq Ranks
    /\ t.kind = "push" => pstate[t.q] = "computed"
    /\ t.kind = "get" =>
          /\ via[t.q][t.i] \in {"pull_host", "pull_store"}
          /\ t.held
          /\ t.left = {}
          /\ t.k = ItemKey(t.q, t.i)
          /\ \/ t.src = STORE /\ t.l = Lay(t.dst)
             \/ t.src \in Slots /\ SlotLayout[t.src] = Lay(t.dst) /\ hkey[t.src] = t.k

CopyInv ==
    /\ \A t \in xfers : CopyOk(t)
    /\ \A t1, t2 \in xfers : t1.q = t2.q /\ t1.i = t2.i => t1 = t2
    /\ \A q \in Requests : \A i \in ItemsOf(q) :
          phase[q] = "handoff" /\ fill[q][i] = "moving" => \E t \in xfers : t.q = q /\ t.i = i

(* A private page is a request's unkeyed item on its prefill, while the    *)
(* prefill holds its pages, or its item on its decode that is not a hit,   *)
(* while the request is under way.                                         *)
OwnInv ==
    \A f \in Frames : owner[f] # NONE =>
        /\ owner[f] \in Requests
        /\ \E i \in ItemsOf(owner[f]) :
              \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
              \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"

(* A lease is the prefill's, on one of its pages, while it holds them.      *)
LeaseInv ==
    \A f \in Frames : \A q \in lease[f] :
        pstate[q] = "computed" /\ \E i \in ItemsOf(q) : pf[q][i] = f

(* Moves in flight: each from a page its holder keeps under the move's key, *)
(* within one layout; a demotion or a prefetch into a free host page whose  *)
(* node and layout hold the key nowhere else, and no other such move.       *)
MoveInv ==
    /\ \A m \in moves :
        /\ m.held
        /\ m.k \in Keys
        /\ m.l \in Layouts
        /\ m.from = "device" => m.src \in Frames /\ m.l = Lay(m.src) /\ fkey[m.src] = m.k
        /\ m.from = "host" => m.src \in Slots /\ m.l = SlotLayout[m.src] /\ hkey[m.src] = m.k
        /\ m.from \notin {"device", "host"} => m.src = STORE
        /\ m.to = "host" =>
              /\ m.dst \in Slots
              /\ SlotLayout[m.dst] = m.l
              /\ hkey[m.dst] = NoKey
              /\ Hosted(SlotNode[m.dst], m.k, m.l) = {}
        /\ m.to # "host" => m.dst = STORE
    /\ \A m1, m2 \in moves :
          m1 # m2 /\ m1.to = "host" /\ m2.to = "host" =>
              /\ m1.dst # m2.dst
              /\ ~(SlotNode[m1.dst] = SlotNode[m2.dst] /\ m1.k = m2.k /\ m1.l = m2.l)

(* D2, stated by the content each key names, and D7, stated pairwise.       *)
KeyInv ==
    /\ \A f \in Frames : fkey[f] # NoKey => Holds(f, Page(fkey[f].s, fkey[f].p))
    /\ \A h \in Slots : hkey[h] # NoKey => hcontent[h] = PageOf(Page(hkey[h].s, hkey[h].p), SlotLayout[h])
    /\ \A k \in Keys, l \in Layouts : store[k][l] # AbsentPage => store[k][l] = PageOf(Page(k.s, k.p), l)
    /\ \A f, g \in Frames :
          f # g /\ FrameReplica[f] = FrameReplica[g] /\ fkey[f] = fkey[g] => fkey[f] = NoKey
    /\ \A h, g \in Slots :
          h # g /\ SlotNode[h] = SlotNode[g] /\ SlotLayout[h] = SlotLayout[g] /\ hkey[h] = hkey[g]
              => hkey[h] = NoKey
    /\ \A f \in Frames : owner[f] # NONE => fkey[f] = NoKey
    /\ \A f \in Frames : pins[f] # {} => fkey[f] # NoKey

IndInv ==
    /\ TypeInv
    /\ RouteInv
    /\ PrefillInv
    /\ DecodeInv
    /\ CopyInv
    /\ OwnInv
    /\ LeaseInv
    /\ MoveInv
    /\ KeyInv
    /\ Faithful
    /\ Filled
    /\ Resharded
=============================================================================
