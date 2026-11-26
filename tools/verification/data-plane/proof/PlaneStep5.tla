------------------------------ MODULE PlaneStep5 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for a handoff's copies in flight: a        *)
(* rank's spans (Span, the head-range resharding), the end of a push       *)
(* (FinishPush), a read's acknowledgement (Ack), a transport's failure     *)
(* (Fail) and the end of a get (FinishGet).                                *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* What a copy's destination is: the decode's own page of the copy's item, *)
(* unkeyed, and no other request's, item's, copy's or move's page.         *)
LEMMA DstFrame ==
  ASSUME IndInv, NEW t \in xfers
  PROVE  /\ t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ t.i \in Items
         /\ phase[t.q] = "handoff" /\ HasPages(t.q) /\ Active(t.q)
         /\ fill[t.q][t.i] = "moving" /\ via[t.q][t.i] # "hit"
         /\ t.dst = df[t.q][t.i] /\ t.dst \in Frames
         /\ owner[t.dst] = t.q /\ fkey[t.dst] = NoKey /\ FrameReplica[t.dst] = rd[t.q]
         /\ \A x \in Requests : pstate[x] = "computed" => \A j \in ItemsOf(x) : pf[x][j] # t.dst
         /\ \A x \in Requests : Active(x) =>
               \A j \in ItemsOf(x) : (x # t.q \/ j # t.i) => df[x][j] # t.dst
         /\ \A t2 \in xfers : t2 # t => t2.dst # t.dst
         /\ \A m \in moves : m.from = "device" => m.src # t.dst
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. CopyOk(t)
    BY DEF IndInv, CopyInv
  <1>2. /\ t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ t.i \in Items
        /\ phase[t.q] = "handoff" /\ Active(t.q) /\ HasPages(t.q)
        /\ fill[t.q][t.i] = "moving" /\ t.dst = df[t.q][t.i]
        /\ via[t.q][t.i] \in {"push", "read", "pull_host", "pull_store"}
    BY <1>1 DEF CopyOk, Active, ItemsOf, Items, FullNames, IndInv, DecodeInv, DecodeOf
  <1>3. t.dst \in Frames /\ owner[t.dst] = t.q /\ FrameReplica[t.dst] = rd[t.q]
    BY <1>2 DEF IndInv, DecodeInv, DecodeOf
  <1>4. fkey[t.dst] = NoKey
    BY <1>2, <1>3 DEF IndInv, KeyInv, NONE
  <1>5. \A x \in Requests : pstate[x] = "computed" => \A j \in ItemsOf(x) : pf[x][j] # t.dst
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW j \in ItemsOf(x),
                        pf[x][j] = t.dst
                 PROVE  FALSE
      OBVIOUS
    <2>1. owner[t.dst] = x \/ x \in pins[t.dst]
      BY PrefillHeld
    <2>2. x \in pins[t.dst] => fkey[t.dst] # NoKey
      BY <1>3 DEF IndInv, KeyInv
    <2>3. x = t.q
      BY <2>1, <2>2, <1>3, <1>4
    <2>4. FrameReplica[pf[x][j]] = rp[x] /\ rp[x] # rd[x]
      BY <2>3, <1>2 DEF IndInv, PrefillInv, PrefillOf, RouteInv, RouteOf
    <2> QED
      BY <2>3, <2>4, <1>3
  <1>6. \A x \in Requests : Active(x) =>
          \A j \in ItemsOf(x) : (x # t.q \/ j # t.i) => df[x][j] # t.dst
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x), NEW j \in ItemsOf(x), x # t.q \/ j # t.i,
                        df[x][j] = t.dst
                 PROVE  FALSE
      OBVIOUS
    <2>1. owner[t.dst] = x \/ x \in pins[t.dst]
      BY <1>3, DecodeHeld
    <2>2. x \in pins[t.dst] => fkey[t.dst] # NoKey
      BY <1>3 DEF IndInv, KeyInv
    <2>3. x = t.q /\ j # t.i
      BY <2>1, <2>2, <1>3, <1>4
    <2> QED
      BY <2>3, <1>2 DEF IndInv, DecodeInv, DecodeOf
  <1>7. \A t2 \in xfers : t2 # t => t2.dst # t.dst
    <2> SUFFICES ASSUME NEW t2 \in xfers, t2 # t, t2.dst = t.dst PROVE FALSE
      OBVIOUS
    <2>1. CopyOk(t2)
      BY DEF IndInv, CopyInv
    <2>2. t2.q \in Requests /\ t2.i \in ItemsOf(t2.q) /\ Active(t2.q) /\ df[t2.q][t2.i] = t.dst
      BY <2>1 DEF CopyOk, Active
    <2>3. t2.q = t.q /\ t2.i = t.i
      BY <2>2, <1>6
    <2> QED
      BY <2>3 DEF IndInv, CopyInv
  <1>8. \A m \in moves : m.from = "device" => m.src # t.dst
    BY <1>4, NoKeyOut DEF IndInv, MoveInv
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8

-----------------------------------------------------------------------------
(* A copy ends: its item is delivered (its page holding what the request   *)
(* needs) or missed, and nothing else changes but its page, the leases     *)
(* (only ended) and the copies in flight.                                  *)
LEMMA EndCopy ==
  ASSUME IndInv, NEW t \in xfers, NEW v \in {"ok", "miss"},
         xfers' = xfers \ {t},
         fill' = [fill EXCEPT ![t.q][t.i] = v],
         v = "ok" => content'[t.dst] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst)),
         \A f \in Frames : f # t.dst => content'[f] = content[f],
         DOMAIN content' = Frames, \A f \in Frames : DOMAIN content'[f] = Ranks,
         \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]],
         lease' \in [Frames -> SUBSET Requests], \A f \in Frames : lease'[f] \subseteq lease[f],
         UNCHANGED <<fkey, owner, pins, hkey, hcontent, store, dir, seen, role, seed, switches>>,
         UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE q == t.q
             i == t.i
  <1>1. /\ q \in Requests /\ i \in ItemsOf(q) /\ i \in Items
        /\ phase[q] = "handoff" /\ HasPages(q) /\ Active(q)
        /\ fill[q][i] = "moving" /\ via[q][i] # "hit"
        /\ t.dst = df[q][i] /\ t.dst \in Frames /\ fkey[t.dst] = NoKey
        /\ \A x \in Requests : pstate[x] = "computed" => \A j \in ItemsOf(x) : pf[x][j] # t.dst
        /\ \A x \in Requests : Active(x) =>
              \A j \in ItemsOf(x) : (x # q \/ j # i) => df[x][j] # t.dst
        /\ \A t2 \in xfers : t2 # t => t2.dst # t.dst
    BY DstFrame
  <1>2. fill'[q][i] = v
        /\ \A x \in Requests, j \in Items : (x # q \/ j # i) => fill'[x][j] = fill[x][j]
    BY <1>1
  <1>3. \A x \in Requests : HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
    BY <1>1, <1>2 DEF HasPages, Active, NONE
  <1>4. \A t2 \in xfers : t2 # t => ~(t2.q = q /\ t2.i = i)
    BY DEF IndInv, CopyInv
  <1>5. TypeInv'
    BY <1>2 DEF Fills
  <1>6. RouteInv' /\ OwnInv'
    <2>1. \A x \in Requests : phase[x] = "new" => fill'[x] = fill[x]
      BY <1>1, <1>2
    <2> QED
      BY <2>1, <1>3 DEF IndInv, RouteInv, RouteOf, OwnInv
  <1>7. PrefillInv'
    BY <1>1 DEF IndInv, PrefillInv, PrefillOf, Holds
  <1>8. DecodeInv'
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
      <3>2. \A j \in Items : /\ fill'[q][j] # NONE <=> fill[q][j] # NONE
                             /\ via[q][j] = "hit" => (fill'[q][j] = "ok" <=> fill[q][j] = "ok")
                             /\ fill'[q][j] = "wait" => fill[q][j] = "wait"
                             /\ Delivered(q, j) => Delivered(q, j)'
        BY <1>1, <1>2 DEF NONE, Delivered
      <3>3. \A j : ItemKey(q, j)' = ItemKey(q, j)
        BY DEF ItemKey
      <3>4. DA(q)' /\ DB(q)' /\ DC(q)' /\ DD(q)' /\ DE(q)'
        BY <3>1, <3>2, <3>3, <1>3, <1>1 DEF DA, DB, DC, DD, DE, ItemsOf, Items, FullNames
      <3> QED
        BY <2>3, <3>4, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>9. CopyInv'
    <2>1. \A t2 \in xfers' : CopyOk(t2)'
      <3> SUFFICES ASSUME NEW t2 \in xfers, t2 # t PROVE CopyOk(t2)'
        OBVIOUS
      <3>1. CopyOk(t2) /\ t2.q \in Requests /\ t2.i \in Items
        BY DEF IndInv, CopyInv, CopyOk, ItemsOf, Items, FullNames
      <3>2. fill'[t2.q][t2.i] = fill[t2.q][t2.i]
        BY <3>1, <1>2, <1>4
      <3> QED
        BY <3>1, <3>2 DEF CopyOk, ItemKey, Lay
    <2>2. \A x \in Requests : \A j \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][j] = "moving" => \E t2 \in xfers' : t2.q = x /\ t2.i = j
      <3> SUFFICES ASSUME NEW x \in Requests, NEW j \in ItemsOf(x), phase'[x] = "handoff",
                          fill'[x][j] = "moving"
                   PROVE  \E t2 \in xfers' : t2.q = x /\ t2.i = j
        OBVIOUS
      <3>1. ~(x = q /\ j = i) /\ j \in Items
        BY <1>2 DEF ItemsOf, Items, FullNames
      <3>2. PICK t2 \in xfers : t2.q = x /\ t2.i = j
        BY <3>1, <1>2 DEF IndInv, CopyInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2 DEF IndInv, CopyInv
  <1>10. LeaseInv'
    BY DEF IndInv, LeaseInv
  <1>11. MoveInv' /\ Faithful'
    BY DEF IndInv, MoveInv, Hosted, Faithful
  <1>12. KeyInv'
    <2>1. \A f \in Frames : fkey[f] # NoKey => content'[f] = content[f]
      BY <1>1
    <2> QED
      BY <2>1 DEF IndInv, KeyInv, Holds
  <1>13. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW j \in ItemsOf(x), Delivered(x, j)'
                 PROVE  content'[df[x][j]] = PageOf(Want(x, j, ds[x]), Lay(df[x][j]))
      BY DEF Filled, Holds
    <2>1. CASE x = q /\ j = i
      <3>1. v = "ok"
        BY <2>1, <1>2 DEF Delivered
      <3> QED
        BY <2>1, <3>1, <1>1
    <2>2. CASE ~(x = q /\ j = i)
      <3>1. j \in Items /\ Delivered(x, j) /\ Active(x)
        BY <2>2, <1>2, <1>3 DEF Delivered, ItemsOf, Items, FullNames
      <3>2. df[x][j] # t.dst
        BY <2>2, <3>1, <1>1
      <3>3. df[x][j] \in Frames
        BY <3>1 DEF IndInv, DecodeInv, DecodeOf, Delivered, HasPages, NONE
      <3> QED
        BY <3>1, <3>2, <3>3, <1>1 DEF IndInv, Filled, Holds
    <2> QED
      BY <2>1, <2>2
  <1>14. Resharded'
    <2> SUFFICES ASSUME NEW t2 \in xfers, t2 # t, t2.kind \in {"push", "read"},
                        t2.kind = "push" \/ t2.q \in lease'[t2.src], NEW j \in Ranks \ t2.left
                 PROVE  content'[t2.dst][j] = Slice(Want(t2.q, t2.i, ps[t2.q]), Part[Lay(t2.dst)][j])
      BY DEF Resharded
    <2>1. t2.dst # t.dst /\ t2.dst \in Frames
      BY <1>1, DstFrame
    <2>2. t2.src \in Frames
      BY DEF IndInv, CopyInv, CopyOk, RouteInv, RouteOf
    <2>3. t2.q \in lease'[t2.src] => t2.q \in lease[t2.src]
      BY <2>2
    <2> QED
      BY <2>1, <2>3 DEF IndInv, Resharded
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14 DEF IndInv

-----------------------------------------------------------------------------
(* A push's or a read's destination ranks all written hold the content its *)
(* source names, which for its request is what the decode needs.           *)
LEMMA Written ==
  ASSUME IndInv, NEW t \in xfers, t.kind \in {"push", "read"}, t.left = {},
         t.kind = "push" \/ t.q \in lease[t.src]
  PROVE  content[t.dst] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))
  <1>1. \A j \in Ranks : content[t.dst][j] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][j])
    BY DEF IndInv, Resharded
  <1>2. ps[t.q] = ds[t.q] /\ t.dst \in Frames
    <2>1. CopyOk(t)
      BY DEF IndInv, CopyInv
    <2>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ via[t.q][t.i] = t.kind
      BY <2>1 DEF CopyOk
    <2> QED
      BY <2>2, DstFrame DEF IndInv, DecodeInv, DecodeOf
  <1>3. DOMAIN content[t.dst] = Ranks /\ content[t.dst] = [j \in Ranks |-> content[t.dst][j]]
    BY <1>2 DEF IndInv, TypeInv
  <1>4. \A j \in Ranks : content[t.dst][j] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))[j]
    BY <1>1, <1>2 DEF PageOf
  <1>5. DOMAIN PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst)) = Ranks
    BY DEF PageOf
  <1> QED
    BY <1>3, <1>4, <1>5 DEF PageOf

-----------------------------------------------------------------------------
THEOREM StepFinishPush ==
  ASSUME IndInv, NEW t \in xfers, FinishPush(t)
  PROVE  IndInv'
  <1>1. /\ t.kind = "push" /\ t.left = {} /\ xfers' = xfers \ {t}
        /\ phase[t.q] = "handoff"
        /\ fill' = [fill EXCEPT ![t.q][t.i] = "ok"]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY DstFrame DEF FinishPush, device, tiers, known, env
  <1>2. content[t.dst] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))
    BY <1>1, Written
  <1>3. DOMAIN content = Frames /\ (\A f \in Frames : DOMAIN content[f] = Ranks)
        /\ (\A f \in Frames : content[f] = [j \in Ranks |-> content[f][j]])
        /\ lease \in [Frames -> SUBSET Requests]
    BY DEF IndInv, TypeInv
  <1> QED
    BY <1>1, <1>2, <1>3, EndCopy

THEOREM StepAck ==
  ASSUME IndInv, NEW t \in xfers, Ack(t)
  PROVE  IndInv'
  <1>0. t.src \in Frames
    BY DstFrame DEF Ack, IndInv, CopyInv, CopyOk, RouteInv, RouteOf
  <1> DEFINE kept == t.q \in lease[t.src]
             v == IF kept THEN "ok" ELSE "miss"
  <1>1. /\ t.kind = "read" /\ t.left = {} /\ xfers' = xfers \ {t}
        /\ fill' = [fill EXCEPT ![t.q][t.i] = v]
        /\ lease' = [lease EXCEPT ![t.src] = @ \ {t.q}]
        /\ UNCHANGED <<content, fkey, owner, pins, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY DstFrame DEF Ack, tiers, known, env, Design
  <1>2. v = "ok" => content[t.dst] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))
    BY <1>1, Written
  <1>3. DOMAIN content = Frames /\ (\A f \in Frames : DOMAIN content[f] = Ranks)
        /\ (\A f \in Frames : content[f] = [j \in Ranks |-> content[f][j]])
        /\ lease' \in [Frames -> SUBSET Requests] /\ \A f \in Frames : lease'[f] \subseteq lease[f]
    BY <1>0, <1>1 DEF IndInv, TypeInv
  <1>4. v \in {"ok", "miss"}
    OBVIOUS
  <1> HIDE DEF v
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, EndCopy

THEOREM StepFail ==
  ASSUME IndInv, NEW t \in xfers, Fail(t)
  PROVE  IndInv'
  <1>0. t.kind \in {"push", "read"} /\ t.src \in Frames
    BY DstFrame DEF Fail, IndInv, CopyInv, CopyOk, RouteInv, RouteOf
  <1>1. /\ xfers' = xfers \ {t}
        /\ fill' = [fill EXCEPT ![t.q][t.i] = "miss"]
        /\ lease' = IF t.kind = "read" THEN [lease EXCEPT ![t.src] = @ \ {t.q}] ELSE lease
        /\ UNCHANGED <<content, fkey, owner, pins, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY DstFrame DEF Fail, tiers, known, env
  <1>2. DOMAIN content = Frames /\ (\A f \in Frames : DOMAIN content[f] = Ranks)
        /\ (\A f \in Frames : content[f] = [j \in Ranks |-> content[f][j]])
        /\ lease' \in [Frames -> SUBSET Requests] /\ \A f \in Frames : lease'[f] \subseteq lease[f]
    BY <1>0, <1>1 DEF IndInv, TypeInv
  <1> QED
    BY <1>1, <1>2, EndCopy

THEOREM StepFinishGet ==
  ASSUME IndInv, NEW t \in xfers, FinishGet(t)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE c == IF t.src = STORE THEN store[t.k][t.l] ELSE hcontent[t.src]
             got == c # AbsentPage
  <1>1. /\ t.kind = "get"
        /\ content' = IF got THEN [content EXCEPT ![t.dst] = c] ELSE content
        /\ fill' = [fill EXCEPT ![t.q][t.i] = IF got THEN "ok" ELSE "miss"]
        /\ xfers' = xfers \ {t}
        /\ UNCHANGED <<fkey, owner, pins, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, moves, nmoves, misread>>
    BY DstFrame DEF FinishGet, tiers, known, env
  <1>2. /\ t.q \in Requests /\ t.i \in Full[t.q] /\ t.k = ItemKey(t.q, t.i) /\ t.dst \in Frames
        /\ \/ t.src = STORE /\ t.l = Lay(t.dst)
           \/ t.src \in Slots /\ SlotLayout[t.src] = Lay(t.dst) /\ hkey[t.src] = t.k
    <2>1. CopyOk(t)
      BY DEF IndInv, CopyInv
    <2>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ via[t.q][t.i] \in {"pull_host", "pull_store"}
      BY <2>1, <1>1 DEF CopyOk
    <2> QED
      BY <2>1, <2>2, <1>1, DstFrame DEF CopyOk, IndInv, DecodeInv, DecodeOf
  <1>3. /\ t.k = [s |-> ds[t.q], p |-> Prefix[t.q][t.i]] /\ t.k \in Keys
        /\ Page(t.k.s, t.k.p) = Want(t.q, t.i, ds[t.q])
    <2>1. ds[t.q] \in Seeds /\ Prefix[t.q][t.i] \in Prefixes
      BY <1>2, DstFrame DEF IndInv, RouteInv, RouteOf
    <2>2. t.k = Key(ds[t.q], Prefix[t.q][t.i])
      BY <1>2, ItemKeyFull
    <2>3. t.k \in Keys
      <3>1. \E x \in Seeds \X Prefixes : t.k = Key(x[1], x[2])
        BY <2>1, <2>2
      <3> QED
        BY <3>1 DEF Keys
    <2> QED
      BY <1>2, <2>2, <2>3, KeyForm, WantFull
  <1>4. got => c = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))
    <2>1. CASE t.src = STORE
      <3>1. c = store[t.k][Lay(t.dst)] /\ Lay(t.dst) \in Layouts
        BY <2>1, <1>2 DEF Lay
      <3> QED
        BY <2>1, <3>1, <1>3 DEF IndInv, KeyInv
    <2>2. CASE t.src # STORE
      <3>1. t.src \in Slots /\ SlotLayout[t.src] = Lay(t.dst) /\ hkey[t.src] = t.k /\ c = hcontent[t.src]
        BY <2>2, <1>2
      <3>2. hkey[t.src] # NoKey
        BY <3>1, <1>3, NoKeyOut
      <3> QED
        BY <3>1, <3>2, <1>3 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2
  <1> DEFINE v == IF got THEN "ok" ELSE "miss"
  <1>5. /\ fill' = [fill EXCEPT ![t.q][t.i] = v]
        /\ v = "ok" => content'[t.dst] = PageOf(Want(t.q, t.i, ds[t.q]), Lay(t.dst))
        /\ \A f \in Frames : f # t.dst => content'[f] = content[f]
        /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
        /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
    <2>1. got => DOMAIN c = Ranks /\ c = [j \in Ranks |-> c[j]]
      BY <1>4 DEF PageOf
    <2> QED
      BY <1>1, <1>4, <1>2, <2>1
  <1>6. v \in {"ok", "miss"} /\ lease' \in [Frames -> SUBSET Requests]
        /\ \A f \in Frames : lease'[f] \subseteq lease[f]
    BY <1>1
  <1> HIDE DEF v, c, got
  <1> QED
    BY <1>1, <1>5, <1>6, EndCopy

-----------------------------------------------------------------------------
(* A rank of a push's or a read's destination is written from the source's *)
(* ranks that hold its heads.                                               *)
THEOREM StepSpan ==
  ASSUME IndInv, NEW t \in xfers, NEW j \in Ranks, Span(t, j)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE H == Part[Lay(t.dst)][j]
             t1 == [t EXCEPT !.left = @ \ {j}]
  <1>1. /\ t.kind \in {"push", "read"} /\ j \in t.left
        /\ content' = [content EXCEPT ![t.dst][j] = Gather(t.src, H)]
        /\ xfers' = (xfers \ {t}) \cup {t1}
        /\ UNCHANGED <<fkey, owner, pins, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, moves, nmoves, misread>>
    BY DEF Span, tiers, known, env, reqs
  <1>2. /\ t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ t.i \in Items
        /\ t.dst \in Frames /\ fkey[t.dst] = NoKey
        /\ \A x \in Requests : pstate[x] = "computed" => \A i \in ItemsOf(x) : pf[x][i] # t.dst
        /\ \A x \in Requests : Active(x) =>
              \A i \in ItemsOf(x) : (x # t.q \/ i # t.i) => df[x][i] # t.dst
        /\ \A t2 \in xfers : t2 # t => t2.dst # t.dst
    BY DstFrame
  <1>3. CopyOk(t)
    BY DEF IndInv, CopyInv
  <1>4. /\ t = Copy(t.kind, t.q, t.i, t.src, t.dst, t.k, t.l, t.held, t.left)
        /\ t.src = pf[t.q][t.i] /\ t.held = (t.kind = "push") /\ t.left \subseteq Ranks
        /\ t.src \in Frames
    BY <1>1, <1>3 DEF CopyOk, IndInv, RouteInv, RouteOf
  <1>5. /\ t1 = Copy(t.kind, t.q, t.i, t.src, t.dst, t.k, t.l, t.held, t.left \ {j})
        /\ t1.kind = t.kind /\ t1.q = t.q /\ t1.i = t.i /\ t1.src = t.src /\ t1.dst = t.dst
        /\ t1.k = t.k /\ t1.l = t.l /\ t1.held = t.held /\ t1.left = t.left \ {j}
    BY <1>4 DEF Copy
  <1>6. /\ \A f \in Frames : f # t.dst => content'[f] = content[f]
        /\ content'[t.dst] = [content[t.dst] EXCEPT ![j] = Gather(t.src, H)]
        /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
        /\ \A f \in Frames : content'[f] = [j0 \in Ranks |-> content'[f][j0]]
    BY <1>1, <1>2
  <1>7. TypeInv'
    BY <1>1, <1>6
  <1>8. RouteInv' /\ OwnInv' /\ LeaseInv' /\ MoveInv' /\ Faithful'
    BY <1>1 DEF IndInv, RouteInv, RouteOf, OwnInv, HasPages, Active, LeaseInv, MoveInv, Hosted, Faithful
  <1>9. PrefillInv'
    BY <1>1, <1>2, <1>6 DEF IndInv, PrefillInv, PrefillOf, Holds
  <1>10. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2> QED
      BY <2>1, <1>1, DecodeKept
  <1>11. CopyInv'
    <2>1. CopyOk(t1)'
      BY <1>1, <1>3, <1>5 DEF CopyOk, ItemKey, Lay
    <2>2. \A t2 \in xfers : t2 # t => CopyOk(t2)'
      BY <1>1 DEF IndInv, CopyInv, CopyOk, ItemKey, Lay
    <2>3. \A t2 \in xfers : t2 # t => ~(t2.q = t.q /\ t2.i = t.i)
      BY DEF IndInv, CopyInv
    <2>4. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t2 \in xfers' : t2.q = x /\ t2.i = i
      <3> SUFFICES ASSUME NEW x \in Requests, NEW i \in ItemsOf(x), phase'[x] = "handoff",
                          fill'[x][i] = "moving"
                   PROVE  \E t2 \in xfers' : t2.q = x /\ t2.i = i
        OBVIOUS
      <3>1. PICK t2 \in xfers : t2.q = x /\ t2.i = i
        BY <1>1 DEF IndInv, CopyInv
      <3>2. CASE t2 = t
        BY <3>1, <3>2, <1>5, <1>1
      <3>3. CASE t2 # t
        BY <3>1, <3>3, <1>1
      <3> QED
        BY <3>2, <3>3
    <2>5. \A t2 \in xfers' : CopyOk(t2)'
      BY <2>1, <2>2, <1>1
    <2>6. \A t2, t3 \in xfers' : t2.q = t3.q /\ t2.i = t3.i => t2 = t3
      <3> SUFFICES ASSUME NEW t2 \in xfers', NEW t3 \in xfers', t2.q = t3.q, t2.i = t3.i
                   PROVE  t2 = t3
        OBVIOUS
      <3>1. CASE t2 = t1 /\ t3 = t1
        BY <3>1
      <3>2. CASE t2 = t1 /\ t3 # t1
        BY <3>2, <2>3, <1>1, <1>5
      <3>3. CASE t2 # t1 /\ t3 = t1
        BY <3>3, <2>3, <1>1, <1>5
      <3>4. CASE t2 # t1 /\ t3 # t1
        BY <3>4, <1>1 DEF IndInv, CopyInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2> QED
      BY <2>4, <2>5, <2>6 DEF CopyInv
  <1>12. KeyInv'
    <2>1. \A f \in Frames : fkey[f] # NoKey => content'[f] = content[f]
      BY <1>2, <1>6
    <2> QED
      BY <2>1, <1>1 DEF IndInv, KeyInv, Holds
  <1>13. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x), NEW i \in ItemsOf(x), Delivered(x, i)
                 PROVE  content'[df[x][i]] = PageOf(Want(x, i, ds[x]), Lay(df[x][i]))
      BY <1>1 DEF Filled, Holds, Active, Delivered
    <2>1. ~(x = t.q /\ i = t.i)
      BY DstFrame DEF Delivered
    <2>2. df[x][i] # t.dst /\ df[x][i] \in Frames
      BY <2>1, <1>2 DEF IndInv, DecodeInv, DecodeOf, Delivered, HasPages, NONE, ItemsOf, Items, FullNames
    <2> QED
      BY <2>2, <1>6 DEF IndInv, Filled, Holds
  <1>14. Resharded'
    <2> SUFFICES ASSUME NEW t2 \in xfers', t2.kind \in {"push", "read"},
                        t2.kind = "push" \/ t2.q \in lease[t2.src], NEW r \in Ranks \ t2.left
                 PROVE  content'[t2.dst][r] = Slice(Want(t2.q, t2.i, ps[t2.q]), Part[Lay(t2.dst)][r])
      BY <1>1 DEF Resharded
    <2>1. CASE t2 = t1
      <3>1. t.kind = "push" \/ t.q \in lease[t.src]
        BY <2>1, <1>5
      (* The source holds what the request needs while it is held for the copy. *)
      <3>2. Holds(t.src, Want(t.q, t.i, ps[t.q]))
        <4>1. pstate[t.q] = "computed"
          <5>1. CASE t.kind = "push"
            BY <5>1, <1>3 DEF CopyOk
          <5>2. CASE t.q \in lease[t.src]
            BY <5>2, <1>4 DEF IndInv, LeaseInv
          <5> QED
            BY <3>1, <5>1, <5>2
        <4> QED
          BY <4>1, <1>2, <1>4 DEF IndInv, PrefillInv, PrefillOf
      <3>3. H \subseteq Heads
        <4>1. Lay(t.dst) \in Layouts
          BY <1>2 DEF Lay
        <4> QED
          BY <4>1 DEF H
      <3>4. Gather(t.src, H) = Slice(Want(t.q, t.i, ps[t.q]), H)
        BY <3>2, <3>3, <1>4, GatherHolds
      <3>5. CASE r = j
        BY <2>1, <3>4, <3>5, <1>5, <1>6, <1>2
      <3>6. CASE r # j
        <4>1. r \in Ranks \ t.left
          BY <2>1, <3>6, <1>5
        <4>2. content[t.dst][r] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][r])
          BY <4>1, <3>1, <1>1 DEF IndInv, Resharded
        <4> QED
          BY <2>1, <3>6, <4>2, <1>5, <1>6, <1>2
      <3> QED
        BY <3>5, <3>6
    <2>2. CASE t2 # t1
      <3>1. t2 \in xfers /\ t2 # t
        BY <2>2, <1>1, <1>5
      <3>2. t2.dst # t.dst /\ t2.dst \in Frames
        BY <3>1, <1>2, DstFrame
      <3> QED
        BY <3>1, <3>2, <1>6 DEF IndInv, Resharded
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14 DEF IndInv
=============================================================================
