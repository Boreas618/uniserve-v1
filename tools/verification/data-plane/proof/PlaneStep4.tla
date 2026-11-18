------------------------------ MODULE PlaneStep4 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the starts of a handoff's copies       *)
(* (StartPush, StartRead, StartGet) and the decode's own computation of an *)
(* item no path delivered (Recompute).                                     *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* A copy starts for an item that waits: the shape shared by StartPush,     *)
(* StartRead and a StartGet that finds a source.                            *)
LEMMA NewCopy ==
  ASSUME IndInv, NEW q \in Requests, NEW i \in ItemsOf(q), NEW t0,
         phase[q] = "handoff", fill[q][i] = "wait",
         via[q][i] \in {"push", "read", "pull_host", "pull_store"},
         t0.q = q, t0.i = i, t0.kind \in {"push", "read", "get"},
         CopyOk(t0)',
         t0.kind \in {"push", "read"} => t0.left = Ranks,
         xfers' = xfers \cup {t0},
         fill' = [fill EXCEPT ![q][i] = "moving"],
         UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>,
         UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. i \in Items /\ fill'[q][i] = "moving"
        /\ \A x \in Requests, j \in Items : (x # q \/ j # i) => fill'[x][j] = fill[x][j]
    BY DEF ItemsOf, Items, FullNames
  <1>2. \A t \in xfers : ~(t.q = q /\ t.i = i)
    BY DEF IndInv, CopyInv, CopyOk
  <1>3. \A x \in Requests : HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
    <2>1. HasPages(q)
      BY DEF IndInv, DecodeInv, DecodeOf
    <2> QED
      BY <1>1, <2>1 DEF HasPages, Active, NONE
  <1>4. TypeInv'
    <2>1. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
      OBVIOUS
    <2>2. fill' \in [Requests -> [Items -> Fills]]
      BY <1>1 DEF Fills
    <2> QED
      BY <2>1, <2>2
  <1>5. RouteInv' /\ PrefillInv'
    <2>1. \A x \in Requests : phase[x] = "new" => fill'[x] = fill[x]
      BY <1>1
    <2> QED
      BY <2>1 DEF IndInv, RouteInv, RouteOf, PrefillInv, PrefillOf, Holds
  <1>6. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. CASE x # q
      <3>1. fill'[x] = fill[x]
        BY <2>2, <1>1
      <3> QED
        BY <2>1, <3>1, DecodeKept
    <2>3. CASE x = q
      <3>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
        BY <2>1, <2>3, DecodeSplit
      <3>2. \A j \in Items : fill'[q][j] # NONE <=> fill[q][j] # NONE
        BY <1>1 DEF NONE
      <3>3. \A j \in Items : fill'[q][j] = "ok" <=> fill[q][j] = "ok"
        BY <1>1
      <3>4. \A j \in Items : fill'[q][j] = "wait" => fill[q][j] = "wait"
        BY <1>1
      <3>5. \A j \in Items : Delivered(q, j)' = Delivered(q, j)
        BY <1>1 DEF Delivered
      <3>6. \A j : ItemKey(q, j)' = ItemKey(q, j)
        BY DEF ItemKey
      <3>7. DA(q)' /\ DB(q)'
        BY <3>1, <3>2, <1>3 DEF DA, DB, ItemsOf, Items, FullNames
      <3>8. DC(q)'
        BY <3>1, <3>3, <3>6, <1>3 DEF DC, ItemsOf, Items, FullNames
      <3>9. DD(q)' /\ DE(q)'
        BY <3>1, <3>3, <3>4, <3>5, <1>3, <2>3 DEF DD, DE, ItemsOf, Items, FullNames
      <3> QED
        BY <2>3, <3>7, <3>8, <3>9, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>7. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q \in Requests /\ t.i \in Items
        BY DEF IndInv, CopyInv, CopyOk, ItemsOf, Items, FullNames
      <3>2. fill'[t.q][t.i] = fill[t.q][t.i]
        BY <3>1, <1>1, <1>2
      <3> QED
        BY <3>1, <3>2 DEF CopyOk, ItemKey, Lay
    <2>2. \A t1, t2 \in xfers' : t1.q = t2.q /\ t1.i = t2.i => t1 = t2
      BY <1>2 DEF IndInv, CopyInv
    <2>4. \A x \in Requests : \A j \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][j] = "moving" => \E t \in xfers' : t.q = x /\ t.i = j
      <3> SUFFICES ASSUME NEW x \in Requests, NEW j \in ItemsOf(x), phase'[x] = "handoff",
                          fill'[x][j] = "moving"
                   PROVE  \E t \in xfers' : t.q = x /\ t.i = j
        OBVIOUS
      <3>1. CASE x = q /\ j = i
        BY <3>1
      <3>2. CASE ~(x = q /\ j = i)
        <4>1. fill[x][j] = "moving" /\ j \in Items
          BY <3>2, <1>1 DEF ItemsOf, Items, FullNames
        <4> QED
          BY <4>1 DEF IndInv, CopyInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>4 DEF CopyInv
  <1>8. OwnInv'
    BY <1>3 DEF IndInv, OwnInv
  <1>9. LeaseInv' /\ MoveInv' /\ KeyInv' /\ Faithful'
    BY DEF IndInv, LeaseInv, MoveInv, KeyInv, Faithful, Hosted, Holds
  <1>10. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW j \in ItemsOf(x), Delivered(x, j)'
                 PROVE  Holds(df[x][j], Want(x, j, ds[x]))
      BY DEF Filled, Holds
    <2>1. ~(x = q /\ j = i) /\ j \in Items
      BY <1>1 DEF Delivered, ItemsOf, Items, FullNames
    <2>2. Delivered(x, j) /\ Active(x)
      BY <2>1, <1>1, <1>3 DEF Delivered
    <2> QED
      BY <2>2 DEF IndInv, Filled
  <1>11. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers', t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease[t.src], NEW j \in Ranks \ t.left
                 PROVE  content[t.dst][j] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][j])
      BY DEF Resharded
    <2>1. t # t0
      OBVIOUS
    <2> QED
      BY <2>1 DEF IndInv, Resharded
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepStartPush ==
  ASSUME IndInv, NEW q \in Requests, NEW i \in ItemsOf(q), StartPush(q, i)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>a. PICK t0 : t0 = Copy("push", q, i, pf[q][i], df[q][i], NoKey, NONE, TRUE, Ranks)
    OBVIOUS
  <1>1. /\ phase[q] = "handoff" /\ via[q][i] = "push" /\ fill[q][i] = "wait"
        /\ xfers' = xfers \cup {t0}
        /\ fill' = [fill EXCEPT ![q][i] = "moving"]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY <1>a DEF StartPush, device, tiers, known, env
  <1>2. pstate[q] = "computed"
    BY <1>1 DEF IndInv, DecodeInv, DecodeOf
  <1>3. CopyOk(t0)'
    <2>1. i \in Items
      BY DEF ItemsOf, Items, FullNames
    <2> QED
      BY <1>a, <1>1, <1>2, <2>1 DEF CopyOk, Copy
  <1> QED
    BY <1>1, <1>3, NewCopy, <1>a DEF Copy

THEOREM StepStartRead ==
  ASSUME IndInv, NEW q \in Requests, NEW i \in ItemsOf(q), StartRead(q, i)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>a. PICK t0 : t0 = Copy("read", q, i, pf[q][i], df[q][i], NoKey, NONE, FALSE, Ranks)
    OBVIOUS
  <1>1. /\ phase[q] = "handoff" /\ via[q][i] = "read" /\ fill[q][i] = "wait"
        /\ xfers' = xfers \cup {t0}
        /\ fill' = [fill EXCEPT ![q][i] = "moving"]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY <1>a DEF StartRead, device, tiers, known, env
  <1>3. CopyOk(t0)'
    <2>1. i \in Items
      BY DEF ItemsOf, Items, FullNames
    <2> QED
      BY <1>a, <1>1, <2>1 DEF CopyOk, Copy
  <1> QED
    BY <1>1, <1>3, NewCopy, <1>a DEF Copy

-----------------------------------------------------------------------------
THEOREM StepStartGet ==
  ASSUME IndInv, NEW q \in Requests, NEW i \in ItemsOf(q), StartGet(q, i)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE k == ItemKey(q, i)
             n == ReplicaNode[rd[q]]
             l == Lay(df[q][i])
             sources ==
               IF via[q][i] = "pull_store" THEN {<<STORE, x, TRUE>> : x \in Objects(k, l)}
               ELSE IF "StaleAddress" \in Hazards THEN
                   {<<e.at, NONE, FALSE>> : e \in {x \in dir[n] : x.tier = "host" /\ x.k = k}}
               ELSE {<<h, NONE, TRUE>> : h \in Answers(n, k, l)}
  <1>1. /\ phase[q] = "handoff" /\ via[q][i] \in {"pull_host", "pull_store"} /\ fill[q][i] = "wait"
        /\ IF sources = {}
           THEN /\ fill' = [fill EXCEPT ![q][i] = "miss"]
                /\ xfers' = xfers
           ELSE \E src \in sources :
                  /\ xfers' = xfers \cup {Copy("get", q, i, src[1], df[q][i], k, src[2], src[3], {})}
                  /\ fill' = [fill EXCEPT ![q][i] = "moving"]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY DEF StartGet, device, tiers, known, env
  <1>2. i \in Items /\ i \in Full[q] /\ df[q][i] \in Frames
    <2>1. i \in Full[q]
      BY <1>1 DEF IndInv, DecodeInv, DecodeOf
    <2> QED
      BY <2>1, <1>1 DEF ItemsOf, Items, FullNames, IndInv, DecodeInv, DecodeOf
  (* Every source the guards admit is the store's object of the decode's     *)
  (* layout or a host page of its node in that layout under the item's key. *)
  <1>3. \A src \in sources :
          /\ src[3] = TRUE
          /\ \/ src[1] = STORE /\ src[2] = l
             \/ src[1] \in Slots /\ SlotLayout[src[1]] = l /\ hkey[src[1]] = k
    BY DEF Objects, Answers, Hosted, SlotsOf
  <1>4. CASE sources = {}
    <2>1. fill' = [fill EXCEPT ![q][i] = "miss"] /\ xfers' = xfers
      BY <1>1, <1>4
    <2>2. fill'[q][i] = "miss"
          /\ \A x \in Requests, j \in Items : (x # q \/ j # i) => fill'[x][j] = fill[x][j]
      BY <2>1, <1>2
    <2>3. \A x \in Requests : HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
      <3>1. HasPages(q)
        BY <1>1 DEF IndInv, DecodeInv, DecodeOf
      <3> QED
        BY <2>2, <3>1, <1>1 DEF HasPages, Active, NONE
    <2>4. TypeInv'
      <3>1. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
            /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
        BY <1>1
      <3>2. fill' \in [Requests -> [Items -> Fills]]
        BY <2>1, <1>2 DEF Fills
      <3> QED
        BY <3>1, <3>2, <1>1
    <2>5. RouteInv' /\ PrefillInv' /\ OwnInv' /\ LeaseInv' /\ MoveInv' /\ KeyInv' /\ Faithful'
      <3>1. \A x \in Requests : phase[x] = "new" => fill'[x] = fill[x]
        BY <2>2, <1>1
      <3> QED
        BY <3>1, <2>3, <1>1 DEF IndInv, RouteInv, RouteOf, PrefillInv, PrefillOf, Holds, OwnInv,
                                  LeaseInv, MoveInv, KeyInv, Faithful, Hosted
    <2>6. DecodeInv'
      <3> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
        BY DEF DecodeInv
      <3>1. DecodeOf(x)
        BY DEF IndInv, DecodeInv
      <3>2. CASE x # q
        <4>1. fill'[x] = fill[x]
          BY <3>2, <2>1
        <4> QED
          BY <3>1, <4>1, <1>1, DecodeKept
      <3>3. CASE x = q
        <4>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
          BY <3>1, <3>3, DecodeSplit
        <4>2. \A j \in Items : /\ fill'[q][j] # NONE <=> fill[q][j] # NONE
                               /\ fill'[q][j] = "ok" <=> fill[q][j] = "ok"
                               /\ fill'[q][j] = "wait" => fill[q][j] = "wait"
                               /\ Delivered(q, j)' = Delivered(q, j)
          BY <2>2, <1>1 DEF NONE, Delivered
        <4>3. \A j : ItemKey(q, j)' = ItemKey(q, j)
          BY <1>1 DEF ItemKey
        <4>4. DA(q)' /\ DB(q)' /\ DC(q)' /\ DD(q)' /\ DE(q)'
          BY <4>1, <4>2, <4>3, <2>3, <1>1 DEF DA, DB, DC, DD, DE, ItemsOf, Items, FullNames
        <4> QED
          BY <3>3, <4>4, DecodeSplitNext
      <3> QED
        BY <3>2, <3>3
    <2>7. CopyInv'
      <3>1. \A t \in xfers : ~(t.q = q /\ t.i = i)
        BY <1>1 DEF IndInv, CopyInv, CopyOk
      <3>2. \A t \in xfers : CopyOk(t)'
        <4> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
          OBVIOUS
        <4>1. CopyOk(t) /\ t.q \in Requests /\ t.i \in Items
          BY DEF IndInv, CopyInv, CopyOk, ItemsOf, Items, FullNames
        <4>2. fill'[t.q][t.i] = fill[t.q][t.i]
          BY <4>1, <2>2, <3>1
        <4> QED
          BY <4>1, <4>2, <1>1 DEF CopyOk, ItemKey, Lay
      <3>3. \A x \in Requests : \A j \in ItemsOf(x) :
              phase'[x] = "handoff" /\ fill'[x][j] = "moving" => \E t \in xfers' : t.q = x /\ t.i = j
        <4> SUFFICES ASSUME NEW x \in Requests, NEW j \in ItemsOf(x), phase'[x] = "handoff",
                            fill'[x][j] = "moving"
                     PROVE  \E t \in xfers : t.q = x /\ t.i = j
          BY <2>1
        <4>1. ~(x = q /\ j = i) /\ j \in Items
          BY <2>2 DEF ItemsOf, Items, FullNames
        <4> QED
          BY <4>1, <2>2, <1>1 DEF IndInv, CopyInv
      <3> QED
        BY <3>2, <3>3, <2>1 DEF IndInv, CopyInv
    <2>8. Filled' /\ Resharded'
      <3>1. \A x \in Requests : \A j \in ItemsOf(x) : Delivered(x, j)' => Delivered(x, j)
        BY <2>2 DEF Delivered, ItemsOf, Items, FullNames
      <3> QED
        BY <3>1, <2>1, <2>3, <1>1 DEF IndInv, Filled, Resharded, Holds
    <2> QED
      BY <2>4, <2>5, <2>6, <2>7, <2>8 DEF IndInv
  <1>5. CASE sources # {}
    <2>1. PICK src \in sources :
            /\ xfers' = xfers \cup {Copy("get", q, i, src[1], df[q][i], k, src[2], src[3], {})}
            /\ fill' = [fill EXCEPT ![q][i] = "moving"]
      BY <1>1, <1>5
    <2>a. PICK c : c = Copy("get", q, i, src[1], df[q][i], k, src[2], src[3], {})
      OBVIOUS
    <2>2. CopyOk(c)'
      <3>1. src[3] = TRUE /\ (\/ src[1] = STORE /\ src[2] = l
                              \/ src[1] \in Slots /\ SlotLayout[src[1]] = l /\ hkey[src[1]] = k)
        BY <1>3
      <3> QED
        BY <3>1, <2>a, <2>1, <1>1, <1>2 DEF CopyOk, Copy, ItemKey, Lay
    <2>3. /\ c.q = q /\ c.i = i /\ c.kind = "get" /\ xfers' = xfers \cup {c}
          /\ fill' = [fill EXCEPT ![q][i] = "moving"]
      BY <2>1, <2>a DEF Copy
    <2>4. /\ phase[q] = "handoff" /\ fill[q][i] = "wait"
          /\ via[q][i] \in {"push", "read", "pull_host", "pull_store"}
          /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
          /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
      BY <1>1
    <2>5. c.kind \in {"push", "read"} => c.left = Ranks
      BY <2>3
    <2> QED
      BY <2>2, <2>3, <2>4, <2>5, NewCopy
  <1> QED
    BY <1>4, <1>5


-----------------------------------------------------------------------------
(* The decode computes an item no path delivered into its own page.         *)
THEOREM StepRecompute ==
  ASSUME IndInv, NEW q \in Requests, NEW i \in ItemsOf(q), Recompute(q, i)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE g == df[q][i]
  <1>1. /\ phase[q] = "handoff" /\ fill[q][i] = "miss"
        /\ content' = [content EXCEPT ![g] = PageOf(Want(q, i, ds[q]), Lay(g))]
        /\ fill' = [fill EXCEPT ![q][i] = "redone"]
        /\ UNCHANGED <<fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, xfers, moves, nmoves, misread>>
    BY DEF Recompute, tiers, known, env, flight, g
  <1>2. i \in Items /\ HasPages(q) /\ Active(q)
    BY <1>1 DEF ItemsOf, Items, FullNames, IndInv, DecodeInv, DecodeOf, Active
  (* The page is q's own, unkeyed, and no other request's or copy's.         *)
  <1>3. /\ g \in Frames /\ owner[g] = q /\ fkey[g] = NoKey /\ via[q][i] # "hit"
        /\ \A x \in Requests : pstate[x] = "computed" => \A j \in ItemsOf(x) : pf[x][j] # g
        /\ \A x \in Requests : Active(x) => \A j \in ItemsOf(x) : (x # q \/ j # i) => df[x][j] # g
        /\ \A t \in xfers : t.dst # g
        /\ \A m \in moves : m.from = "device" => m.src # g
    <2>1. via[q][i] # "hit"
      BY <1>1, <1>2 DEF IndInv, DecodeInv, DecodeOf
    <2>2. g \in Frames /\ owner[g] = q /\ FrameReplica[g] = rd[q]
      BY <2>1, <1>2 DEF IndInv, DecodeInv, DecodeOf, g
    <2>3. fkey[g] = NoKey
      BY <2>2 DEF IndInv, KeyInv, NONE
    <2>4. \A x \in Requests : pstate[x] = "computed" => \A j \in ItemsOf(x) : pf[x][j] # g
      <3> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW j \in ItemsOf(x), pf[x][j] = g
                   PROVE  FALSE
        OBVIOUS
      <3>1. owner[g] = x \/ x \in pins[g]
        BY PrefillHeld
      <3>2. x \in pins[g] => fkey[g] # NoKey
        BY <2>2 DEF IndInv, KeyInv
      <3>3. x = q
        BY <3>1, <3>2, <2>2, <2>3
      <3>4. FrameReplica[pf[q][j]] = rp[q] /\ rp[q] # rd[q]
        BY <3>3, <1>1 DEF IndInv, PrefillInv, PrefillOf, RouteInv, RouteOf
      <3> QED
        BY <3>3, <3>4, <2>2
    <2>5. \A x \in Requests : Active(x) => \A j \in ItemsOf(x) : (x # q \/ j # i) => df[x][j] # g
      <3> SUFFICES ASSUME NEW x \in Requests, Active(x), NEW j \in ItemsOf(x), x # q \/ j # i,
                          df[x][j] = g
                   PROVE  FALSE
        OBVIOUS
      <3>1. owner[g] = x \/ x \in pins[g]
        BY <2>2, DecodeHeld
      <3>2. x \in pins[g] => fkey[g] # NoKey
        BY <2>2 DEF IndInv, KeyInv
      <3>3. x = q /\ j # i
        BY <3>1, <3>2, <2>2, <2>3
      <3> QED
        BY <3>3, <1>2 DEF IndInv, DecodeInv, DecodeOf, g
    <2>6. \A t \in xfers : t.dst # g
      <3> SUFFICES ASSUME NEW t \in xfers, t.dst = g PROVE FALSE
        OBVIOUS
      <3>1. CopyOk(t)
        BY DEF IndInv, CopyInv
      <3>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ Active(t.q) /\ df[t.q][t.i] = g
            /\ fill[t.q][t.i] = "moving"
        BY <3>1 DEF CopyOk, Active
      <3>3. t.q = q /\ t.i = i
        BY <3>2, <2>5
      <3> QED
        BY <3>2, <3>3, <1>1
    <2>7. \A m \in moves : m.from = "device" => m.src # g
      BY <2>3, NoKeyOut DEF IndInv, MoveInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7
  <1>4. \A f \in Frames : f # g => content'[f] = content[f]
    BY <1>1
  <1>5. content'[g] = PageOf(Want(q, i, ds[q]), Lay(g))
    BY <1>1, <1>3
  <1>6. fill'[q][i] = "redone"
        /\ \A x \in Requests, j \in Items : (x # q \/ j # i) => fill'[x][j] = fill[x][j]
    BY <1>1, <1>2
  <1>7. \A x \in Requests : HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
    BY <1>6, <1>2, <1>1 DEF HasPages, Active, NONE
  <1>8. TypeInv'
    <2>1. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
      <3>1. content'[g] = [j \in Ranks |-> content'[g][j]] /\ DOMAIN content'[g] = Ranks
        BY <1>5 DEF PageOf
      <3>2. DOMAIN content' = Frames
        BY <1>1
      <3> QED
        BY <3>1, <3>2, <1>4
    <2>2. fill' \in [Requests -> [Items -> Fills]]
      BY <1>1, <1>2 DEF Fills
    <2> QED
      BY <2>1, <2>2, <1>1
  <1>9. RouteInv' /\ OwnInv' /\ LeaseInv'
    <2>1. \A x \in Requests : phase[x] = "new" => fill'[x] = fill[x]
      BY <1>6, <1>1
    <2> QED
      BY <2>1, <1>7, <1>1 DEF IndInv, RouteInv, RouteOf, OwnInv, LeaseInv
  <1>10. PrefillInv'
    BY <1>1, <1>3, <1>4 DEF IndInv, PrefillInv, PrefillOf, Holds
  <1>11. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. CASE x # q
      <3>1. fill'[x] = fill[x]
        BY <2>2, <1>1
      <3> QED
        BY <2>1, <3>1, <1>1, DecodeKept
    <2>3. CASE x = q
      <3>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
        BY <2>1, <2>3, DecodeSplit
      <3>2. \A j \in Items : /\ fill'[q][j] # NONE <=> fill[q][j] # NONE
                             /\ fill'[q][j] = "ok" <=> fill[q][j] = "ok"
                             /\ fill'[q][j] = "wait" => fill[q][j] = "wait"
                             /\ Delivered(q, j) => Delivered(q, j)'
        BY <1>6, <1>1 DEF NONE, Delivered
      <3>3. \A j : ItemKey(q, j)' = ItemKey(q, j)
        BY <1>1 DEF ItemKey
      <3>4. DA(q)' /\ DB(q)' /\ DC(q)' /\ DD(q)' /\ DE(q)'
        BY <3>1, <3>2, <3>3, <1>7, <1>1 DEF DA, DB, DC, DD, DE, ItemsOf, Items, FullNames
      <3> QED
        BY <2>3, <3>4, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>12. CopyInv'
    <2>1. \A t \in xfers : ~(t.q = q /\ t.i = i)
      BY <1>1 DEF IndInv, CopyInv, CopyOk
    <2>2. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q \in Requests /\ t.i \in Items
        BY DEF IndInv, CopyInv, CopyOk, ItemsOf, Items, FullNames
      <3>2. fill'[t.q][t.i] = fill[t.q][t.i]
        BY <3>1, <1>6, <2>1
      <3> QED
        BY <3>1, <3>2, <1>1 DEF CopyOk, ItemKey, Lay
    <2>3. \A x \in Requests : \A j \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][j] = "moving" => \E t \in xfers' : t.q = x /\ t.i = j
      <3> SUFFICES ASSUME NEW x \in Requests, NEW j \in ItemsOf(x), phase'[x] = "handoff",
                          fill'[x][j] = "moving"
                   PROVE  \E t \in xfers : t.q = x /\ t.i = j
        BY <1>1
      <3>1. ~(x = q /\ j = i) /\ j \in Items
        BY <1>6 DEF ItemsOf, Items, FullNames
      <3> QED
        BY <3>1, <1>6, <1>1 DEF IndInv, CopyInv
    <2> QED
      BY <2>2, <2>3, <1>1 DEF IndInv, CopyInv
  <1>13. MoveInv' /\ Faithful'
    BY <1>1 DEF IndInv, MoveInv, Hosted, Faithful
  <1>14. KeyInv'
    <2>1. \A f \in Frames : fkey[f] # NoKey => f # g
      BY <1>3
    <2> QED
      BY <2>1, <1>1, <1>4 DEF IndInv, KeyInv, Holds
  <1>15. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW j \in ItemsOf(x), Delivered(x, j)'
                 PROVE  content'[df[x][j]] = PageOf(Want(x, j, ds[x]), Lay(df[x][j]))
      BY <1>1 DEF Filled, Holds
    <2>1. CASE x = q /\ j = i
      BY <2>1, <1>5
    <2>2. CASE ~(x = q /\ j = i)
      <3>1. j \in Items /\ Delivered(x, j) /\ Active(x)
        BY <2>2, <1>6, <1>7 DEF Delivered, ItemsOf, Items, FullNames
      <3>2. df[x][j] # g
        BY <2>2, <3>1, <1>3
      <3>3. df[x][j] \in Frames
        BY <3>1, DecodeHeld, DecodeHeld DEF IndInv, DecodeInv, DecodeOf, Delivered, HasPages, NONE
      <3> QED
        BY <3>1, <3>2, <3>3, <1>4 DEF IndInv, Filled, Holds
    <2> QED
      BY <2>1, <2>2
  <1>16. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers, t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease[t.src], NEW j \in Ranks \ t.left
                 PROVE  content'[t.dst][j] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][j])
      BY <1>1 DEF Resharded
    <2>1. t.dst # g /\ t.dst \in Frames
      <3>1. CopyOk(t)
        BY DEF IndInv, CopyInv
      <3>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ Active(t.q) /\ t.dst = df[t.q][t.i]
        BY <3>1 DEF CopyOk, Active
      <3>3. df[t.q][t.i] # NONE
        BY <3>1 DEF IndInv, DecodeInv, DecodeOf, CopyOk, HasPages
      <3> QED
        BY <3>2, <3>3, <1>3, DecodeHeld
    <2> QED
      BY <2>1, <1>4 DEF IndInv, Resharded
  <1> QED
    BY <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15, <1>16 DEF IndInv
=============================================================================
