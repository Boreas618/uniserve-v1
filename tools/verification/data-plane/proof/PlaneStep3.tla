------------------------------ MODULE PlaneStep3 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for a request's end: Finish (the decode's  *)
(* pages cached or freed), Release (the prefill's) and Abort.              *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
THEOREM StepFinish ==
  ASSUME IndInv, NEW q \in Requests, Finish(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE r == rd[q]
             mine == {f \in FramesOf(r) : owner[f] = q}
             item(f) == CHOOSE i \in ItemsOf(q) : df[q][i] = f
             publish == {f \in mine : item(f) \in Full[q] /\ Cached(r, ItemKey(q, item(f))) = {}}
  <1>1. /\ phase[q] = "decode"
        /\ fkey' = [f \in Frames |-> IF f \in publish THEN ItemKey(q, item(f)) ELSE fkey[f]]
        /\ owner' = [f \in Frames |-> IF f \in mine THEN NONE ELSE owner[f]]
        /\ pins' = [f \in Frames |-> IF FrameReplica[f] = r THEN pins[f] \ {q} ELSE pins[f]]
        /\ phase' = [phase EXCEPT ![q] = "done"]
        /\ UNCHANGED <<content, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF Finish, tiers, known, env, flight
  <1>2. /\ \A f : f \in mine <=> f \in Frames /\ FrameReplica[f] = r /\ owner[f] = q
        /\ \A f : f \in publish <=> f \in mine /\ item(f) \in Full[q] /\ Cached(r, ItemKey(q, item(f))) = {}
    BY DEF mine, publish, FramesOf
  <1>3. /\ Active(q) /\ HasPages(q) /\ \A i \in ItemsOf(q) : Delivered(q, i)
        /\ r \in Replicas /\ r # rp[q] /\ ds[q] \in Seeds
    BY <1>1 DEF IndInv, DecodeInv, DecodeOf, RouteInv, RouteOf, Active, r
  <1>4. ItemsOf(q) \subseteq Items /\ ItemsOf(q) = Full[q] \cup Unkeyed /\ Full[q] \cap Unkeyed = {}
    BY DEF ItemsOf, Items, FullNames
  (* The pages request q owns on its decode are its items' pages there.     *)
  <1>5. \A f \in mine : item(f) \in ItemsOf(q) /\ df[q][item(f)] = f
    <2> SUFFICES ASSUME NEW f \in mine PROVE \E i \in ItemsOf(q) : df[q][i] = f
      BY DEF item
    <2>1. f \in Frames /\ FrameReplica[f] = r /\ owner[f] = q
      BY <1>2
    <2>2. \E i \in ItemsOf(q) :
            \/ pstate[q] = "computed" /\ i \in Unkeyed /\ pf[q][i] = f
            \/ HasPages(q) /\ Active(q) /\ df[q][i] = f /\ via[q][i] # "hit"
      BY <2>1 DEF IndInv, OwnInv, NONE
    <2>3. \A i \in ItemsOf(q) : pstate[q] = "computed" => FrameReplica[pf[q][i]] = rp[q]
      BY DEF IndInv, PrefillInv, PrefillOf
    <2> QED
      BY <2>1, <2>2, <2>3, <1>3
  <1>6. \A f \in mine : fkey[f] = NoKey /\ Holds(f, Want(q, item(f), ds[q]))
    <2> SUFFICES ASSUME NEW f \in mine PROVE fkey[f] = NoKey /\ Holds(f, Want(q, item(f), ds[q]))
      OBVIOUS
    <2>1. fkey[f] = NoKey
      BY <1>2 DEF IndInv, KeyInv, NONE
    <2>2. Holds(df[q][item(f)], Want(q, item(f), ds[q]))
      BY <1>5, <1>3 DEF IndInv, Filled
    <2> QED
      BY <2>1, <2>2, <1>5
  <1>7. \A f \in publish : /\ item(f) \in Full[q]
                           /\ ItemKey(q, item(f)) = Key(ds[q], Prefix[q][item(f)])
                           /\ ItemKey(q, item(f)) = [s |-> ds[q], p |-> Prefix[q][item(f)]]
                           /\ ItemKey(q, item(f)) \in Keys
                           /\ Holds(f, Page(ds[q], Prefix[q][item(f)]))
    <2> SUFFICES ASSUME NEW f \in publish
                 PROVE  /\ item(f) \in Full[q]
                        /\ ItemKey(q, item(f)) = Key(ds[q], Prefix[q][item(f)])
                        /\ ItemKey(q, item(f)) = [s |-> ds[q], p |-> Prefix[q][item(f)]]
                        /\ ItemKey(q, item(f)) \in Keys
                        /\ Holds(f, Page(ds[q], Prefix[q][item(f)]))
      OBVIOUS
    <2>1. item(f) \in Full[q] /\ f \in mine
      BY <1>2
    <2>2. ItemKey(q, item(f)) = Key(ds[q], Prefix[q][item(f)])
      BY <2>1, ItemKeyFull
    <2>3. <<ds[q], Prefix[q][item(f)]>> \in Seeds \X Prefixes
      BY <2>1, <1>3
    <2>4. ItemKey(q, item(f)) = [s |-> ds[q], p |-> Prefix[q][item(f)]]
      BY <2>2, KeyForm
    <2>5. ItemKey(q, item(f)) \in Keys
      <3>1. \E x \in Seeds \X Prefixes : ItemKey(q, item(f)) = Key(x[1], x[2])
        BY <2>2, <2>3
      <3> QED
        BY <3>1 DEF Keys
    <2>6. Holds(f, Page(ds[q], Prefix[q][item(f)]))
      <3>1. Want(q, item(f), ds[q]) = Page(ds[q], Prefix[q][item(f)])
        BY <2>1, WantFull
      <3>2. Holds(f, Want(q, item(f), ds[q]))
        BY <2>1, <1>6
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>4, <2>5, <2>6
  (* Every page but those it owns keeps its owner; its key, unless published. *)
  <1>8. \A f \in Frames : /\ f \notin mine => owner'[f] = owner[f]
                          /\ f \notin publish => fkey'[f] = fkey[f]
                          /\ \A x \in Requests : x # q => (x \in pins'[f] <=> x \in pins[f])
                          /\ pins'[f] \subseteq pins[f]
    BY <1>1
  <1>9. \A x \in Requests : x # q => phase'[x] = phase[x]
    BY <1>1
  <1>10. \A t \in xfers : t.q # q
    BY <1>1 DEF IndInv, CopyInv, CopyOk
  <1>11. TypeInv'
    <2>1. fkey' \in [Frames -> Keys \cup {NoKey}]
      BY <1>1, <1>7
    <2>2. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
      BY <1>1
    <2>3. owner' \in [Frames -> Requests \cup {NONE}] /\ pins' \in [Frames -> SUBSET Requests]
          /\ phase' \in [Requests -> Phases]
      BY <1>1 DEF Phases
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3 DEF TypeInv
  <1>12. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. RouteOf(x)
      BY DEF IndInv, RouteInv
    <2> QED
      BY <2>1, <1>1, <1>9 DEF RouteOf
  <1>13. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY <1>1 DEF PrefillInv
    <2>1. PrefillOf(x, i)
      BY DEF IndInv, PrefillInv
    <2>2. pf[x][i] \in Frames /\ pf[x][i] \notin mine
      <3>1. CASE x = q
        BY <3>1, <2>1, <1>2, <1>3 DEF PrefillOf
      <3>2. CASE x # q
        <4>1. owner[pf[x][i]] = x \/ (x \in pins[pf[x][i]] /\ fkey[pf[x][i]] # NoKey)
          BY <2>1 DEF IndInv, KeyInv, PrefillOf, ItemsOf
        <4> QED
          BY <3>2, <4>1, <2>1, <1>2 DEF IndInv, KeyInv, PrefillOf
      <3> QED
        BY <3>1, <3>2
    <2>3. x \in pins[pf[x][i]] => x \in pins'[pf[x][i]]
      <3>1. CASE x = q
        BY <3>1, <2>1, <1>1, <1>3 DEF PrefillOf
      <3>2. CASE x # q
        BY <3>2, <2>2, <1>8
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <1>8, <1>1 DEF PrefillOf, Holds
  <1>14. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. CASE x # q
      <3>1. HasPages(x) /\ Active(x) => \A i \in ItemsOf(x) :
              /\ df[x][i] \in Frames /\ df[x][i] \notin mine /\ df[x][i] \notin publish
        <4> SUFFICES ASSUME HasPages(x), Active(x), NEW i \in ItemsOf(x)
                     PROVE  df[x][i] \in Frames /\ df[x][i] \notin mine
          BY <1>2
        <4>1. df[x][i] \in Frames /\ (owner[df[x][i]] = x \/ (x \in pins[df[x][i]] /\ fkey[df[x][i]] # NoKey))
          BY <2>1 DEF DecodeOf, IndInv, KeyInv
        <4> QED
          BY <4>1, <2>2, <1>2 DEF IndInv, KeyInv
      <3> QED
        BY <2>1, <2>2, <3>1, <1>1, <1>8, <1>9, DecodeKept
    <2>3. CASE x = q
      <3>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
        BY <2>1, <2>3, DecodeSplit
      <3>2. ~Active(q)' /\ phase'[q] = "done"
        BY <1>1 DEF Active
      <3>3. HasPages(q)' = HasPages(q)
        BY <1>1 DEF HasPages
      <3>4. DA(q)' /\ DB(q)' /\ DC(q)' /\ DD(q)' /\ DE(q)'
        BY <3>1, <3>2, <3>3, <1>1 DEF DA, DB, DC, DD, DE
      <3> QED
        BY <2>3, <3>4, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>15. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q # q /\ t.q \in Requests
        BY <1>10 DEF IndInv, CopyInv, CopyOk
      <3> QED
        BY <3>1, <1>1, <1>9 DEF CopyOk, ItemKey, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      BY <1>1, <1>9 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, CopyInv
  <1>16. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE
                 PROVE  /\ owner'[f] \in Requests
                        /\ \E i \in ItemsOf(owner'[f]) :
                              \/ pstate[owner'[f]] = "computed" /\ i \in Unkeyed /\ pf[owner'[f]][i] = f
                              \/ HasPages(owner'[f]) /\ phase'[owner'[f]] \in {"routed", "handoff", "decode"}
                                 /\ df[owner'[f]][i] = f /\ via[owner'[f]][i] # "hit"
      BY <1>1 DEF OwnInv, HasPages, Active
    <2>1. f \notin mine /\ owner'[f] = owner[f]
      BY <1>1, <1>2 DEF NONE
    <2>2. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
            \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
            \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
      BY <2>1 DEF IndInv, OwnInv
    <2>3. CASE owner[f] = q
      <3>1. \A i \in ItemsOf(q) : df[q][i] = f => FrameReplica[f] = r
        BY <1>3 DEF IndInv, DecodeInv, DecodeOf
      <3>2. FrameReplica[f] # r
        BY <2>1, <2>3, <1>2
      <3> QED
        BY <2>1, <2>2, <2>3, <3>1, <3>2 DEF Active
    <2>4. CASE owner[f] # q
      <3>1. phase'[owner[f]] = phase[owner[f]]
        BY <2>4, <2>2, <1>9
      <3> QED
        BY <2>1, <2>2, <3>1 DEF Active
    <2> QED
      BY <2>3, <2>4
  <1>17. LeaseInv'
    BY <1>1 DEF IndInv, LeaseInv
  <1>18. MoveInv'
    <2>1. \A m \in moves : m.from = "device" => m.src \notin publish
      BY <1>2, <1>6, NoKeyOut DEF IndInv, MoveInv
    <2> QED
      BY <2>1, <1>1, <1>8 DEF IndInv, MoveInv, Hosted
  <1>19. KeyInv'
    <2>1. \A f \in Frames : fkey'[f] # NoKey =>
            content[f] = PageOf(Page(fkey'[f].s, fkey'[f].p), Lay(f))
      <3> SUFFICES ASSUME NEW f \in Frames, fkey'[f] # NoKey
                   PROVE  content[f] = PageOf(Page(fkey'[f].s, fkey'[f].p), Lay(f))
        OBVIOUS
      <3>1. CASE f \in publish
        BY <3>1, <1>1, <1>7 DEF Holds
      <3>2. CASE f \notin publish
        BY <3>2, <1>8 DEF IndInv, KeyInv, Holds
      <3> QED
        BY <3>1, <3>2
    <2>2. \A f, g \in Frames :
            f # g /\ FrameReplica[f] = FrameReplica[g] /\ fkey'[f] = fkey'[g] => fkey'[f] = NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, NEW g \in Frames, f # g,
                          FrameReplica[f] = FrameReplica[g], fkey'[f] = fkey'[g], fkey'[f] # NoKey
                   PROVE  FALSE
        OBVIOUS
      <3>1. CASE f \in publish /\ g \in publish
        <4>1. item(f) # item(g)
          BY <3>1, <1>2, <1>5
        <4>2. item(f) \in Full[q] /\ item(g) \in Full[q]
          BY <3>1, <1>7
        <4>0. fkey'[f] = ItemKey(q, item(f)) /\ fkey'[g] = ItemKey(q, item(g))
          BY <3>1, <1>1
        <4>a. ItemKey(q, item(f)) = [s |-> ds[q], p |-> Prefix[q][item(f)]]
              /\ ItemKey(q, item(g)) = [s |-> ds[q], p |-> Prefix[q][item(g)]]
          BY <3>1, <1>7
        <4>b. [s |-> ds[q], p |-> Prefix[q][item(f)]] = [s |-> ds[q], p |-> Prefix[q][item(g)]]
          BY <4>0, <4>a
        <4>3. Prefix[q][item(f)] = Prefix[q][item(g)]
          BY <4>b
        <4> QED
          BY <4>1, <4>2, <4>3, PrefixDistinct
      <3>2. CASE f \in publish /\ g \notin publish
        <4>1. fkey[g] = ItemKey(q, item(f)) /\ FrameReplica[g] = r
          BY <3>2, <1>1, <1>2, <1>8
        <4> QED
          BY <3>2, <4>1, <1>2 DEF Cached, FramesOf
      <3>3. CASE f \notin publish /\ g \in publish
        <4>1. fkey[f] = ItemKey(q, item(g)) /\ FrameReplica[f] = r
          BY <3>3, <1>1, <1>2, <1>8
        <4> QED
          BY <3>3, <4>1, <1>2 DEF Cached, FramesOf
      <3>4. CASE f \notin publish /\ g \notin publish
        BY <3>4, <1>8 DEF IndInv, KeyInv
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2>3. \A f \in Frames : owner'[f] # NONE => fkey'[f] = NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE PROVE fkey'[f] = NoKey
        OBVIOUS
      <3>1. f \notin mine /\ f \notin publish /\ owner'[f] = owner[f]
        BY <1>1, <1>2 DEF NONE
      <3> QED
        BY <3>1, <1>8 DEF IndInv, KeyInv
    <2>4. \A f \in Frames : pins'[f] # {} => fkey'[f] # NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, pins'[f] # {} PROVE fkey'[f] # NoKey
        OBVIOUS
      <3>1. pins[f] # {} /\ fkey[f] # NoKey
        BY <1>8 DEF IndInv, KeyInv
      <3>2. f \notin publish
        BY <3>1, <1>2, <1>6
      <3> QED
        BY <3>1, <3>2, <1>8
    <2>5. /\ \A h \in Slots : hkey'[h] # NoKey =>
               hcontent'[h] = PageOf(Page(hkey'[h].s, hkey'[h].p), SlotLayout[h])
          /\ \A k \in Keys, l \in Layouts : store'[k][l] # AbsentPage =>
               store'[k][l] = PageOf(Page(k.s, k.p), l)
          /\ \A h, g \in Slots :
               h # g /\ SlotNode[h] = SlotNode[g] /\ SlotLayout[h] = SlotLayout[g] /\ hkey'[h] = hkey'[g]
                 => hkey'[h] = NoKey
      BY <1>1 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <1>1 DEF KeyInv, Holds
  <1>20. Faithful' /\ Resharded'
    <2>1. \A t \in xfers : t.q # q
      BY <1>10
    <2> QED
      BY <1>1, <1>9, <2>1 DEF IndInv, Faithful, Resharded
  <1>21. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  Holds(df[x][i], Want(x, i, ds[x]))
      BY <1>1 DEF Filled, Holds
    <2>1. x # q /\ Active(x) /\ Delivered(x, i)
      BY <1>1, <1>9 DEF Active, Delivered
    <2> QED
      BY <2>1 DEF IndInv, Filled
  <1> QED
    BY <1>11, <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepRelease ==
  ASSUME IndInv, NEW q \in Requests, Release(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE r == rp[q]
  <1>1. /\ pstate[q] = "computed" /\ phase[q] \in {"handoff", "decode", "done"}
        /\ ~Pushing(q)
        /\ \A f \in Frames : q \notin lease[f]
        /\ owner' = [f \in Frames |-> IF owner[f] = q /\ FrameReplica[f] = r THEN NONE ELSE owner[f]]
        /\ pins' = [f \in Frames |-> IF FrameReplica[f] = r THEN pins[f] \ {q} ELSE pins[f]]
        /\ pstate' = [pstate EXCEPT ![q] = "released"]
        /\ UNCHANGED <<content, fkey, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF Release, tiers, known, env, flight, r
  <1>2. r \in Replicas /\ rd[q] # r /\ rd[q] \in Replicas
    BY <1>1 DEF IndInv, RouteInv, RouteOf, r
  <1>3. /\ \A t \in xfers : ~(t.kind = "push" /\ t.q = q)
        /\ \A i \in ItemsOf(q) : ~(phase[q] = "handoff" /\ via[q][i] = "push" /\ fill[q][i] = "wait")
    BY <1>1 DEF Pushing
  <1>4. \A f \in Frames : /\ owner'[f] # NONE => owner'[f] = owner[f]
                          /\ owner[f] # q => owner'[f] = owner[f]
                          /\ FrameReplica[f] # r => owner'[f] = owner[f] /\ pins'[f] = pins[f]
                          /\ \A x \in Requests : x # q => (x \in pins'[f] <=> x \in pins[f])
                          /\ pins'[f] \subseteq pins[f]
    BY <1>1
  <1>5. \A x \in Requests : x # q => pstate'[x] = pstate[x]
    BY <1>1
  <1>6. TypeInv'
    <2>1. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
      BY <1>1
    <2>2. owner' \in [Frames -> Requests \cup {NONE}] /\ pins' \in [Frames -> SUBSET Requests]
          /\ pstate' \in [Requests -> {"none", "computed", "released"}]
      BY <1>1
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TypeInv
  <1>7. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. RouteOf(x)
      BY DEF IndInv, RouteInv
    <2> QED
      BY <2>1, <1>1, <1>5 DEF RouteOf
  <1>8. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate'[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY DEF PrefillInv
    <2>1. x # q /\ pstate[x] = "computed"
      BY <1>1, <1>5
    <2>2. PrefillOf(x, i)
      BY <2>1 DEF IndInv, PrefillInv
    <2>3. pf[x][i] \in Frames /\ (owner[pf[x][i]] = x \/ x \in pins[pf[x][i]])
      BY <2>1, PrefillHeld
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1, <1>4 DEF PrefillOf, Holds
  <1>9. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. HasPages(x) /\ Active(x) => \A i \in ItemsOf(x) :
            /\ fkey[df[x][i]] = fkey[df[x][i]]
            /\ owner'[df[x][i]] = owner[df[x][i]]
            /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
      <3> SUFFICES ASSUME HasPages(x), Active(x), NEW i \in ItemsOf(x)
                   PROVE  /\ owner'[df[x][i]] = owner[df[x][i]]
                          /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
        OBVIOUS
      <3>1. df[x][i] \in Frames /\ FrameReplica[df[x][i]] = rd[x]
            /\ (owner[df[x][i]] = x \/ x \in pins[df[x][i]])
        BY <2>1 DEF DecodeOf
      <3>2. CASE x = q
        BY <3>1, <3>2, <1>2, <1>4
      <3>3. CASE x # q
        <4>1. owner[df[x][i]] = x \/ fkey[df[x][i]] # NoKey
          BY <3>1 DEF IndInv, KeyInv
        <4> QED
          BY <3>1, <3>3, <4>1, <1>4 DEF IndInv, KeyInv, NONE
      <3> QED
        BY <3>2, <3>3
    <2>3. \A i \in ItemsOf(x) : phase[x] = "handoff" /\ via[x][i] = "push" /\ fill[x][i] = "wait"
                               => pstate'[x] = "computed"
      <3>1. CASE x = q
        BY <3>1, <1>3
      <3>2. CASE x # q
        BY <3>2, <2>1, <1>5 DEF DecodeOf
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1, DecodeKeptBy
  <1>10. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t)
        BY DEF IndInv, CopyInv
      <3>2. t.kind = "push" => t.q # q
        BY <1>3
      <3> QED
        BY <3>1, <3>2, <1>1, <1>5 DEF CopyOk, ItemKey, Lay
    <2> QED
      BY <2>1, <1>1 DEF IndInv, CopyInv
  <1>11. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE
                 PROVE  /\ owner'[f] \in Requests
                        /\ \E i \in ItemsOf(owner'[f]) :
                              \/ pstate'[owner'[f]] = "computed" /\ i \in Unkeyed /\ pf[owner'[f]][i] = f
                              \/ HasPages(owner'[f]) /\ Active(owner'[f]) /\ df[owner'[f]][i] = f
                                 /\ via[owner'[f]][i] # "hit"
      BY <1>1 DEF OwnInv, HasPages, Active
    <2>1. owner'[f] = owner[f] /\ ~(owner[f] = q /\ FrameReplica[f] = r)
      BY <1>1, <1>4
    <2>2. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
            \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
            \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
      BY <2>1 DEF IndInv, OwnInv
    <2>3. CASE owner[f] = q
      <3>1. \A i \in ItemsOf(q) : FrameReplica[pf[q][i]] = r
        BY <1>1 DEF IndInv, PrefillInv, PrefillOf, r
      <3> QED
        BY <2>1, <2>2, <2>3, <3>1
    <2>4. CASE owner[f] # q
      BY <2>1, <2>2, <2>4, <1>5
    <2> QED
      BY <2>3, <2>4
  <1>12. LeaseInv'
    <2> SUFFICES ASSUME NEW f \in Frames, NEW x \in lease[f]
                 PROVE  pstate'[x] = "computed" /\ \E i \in ItemsOf(x) : pf[x][i] = f
      BY <1>1 DEF LeaseInv
    <2>1. x # q
      BY <1>1
    <2> QED
      BY <2>1, <1>5 DEF IndInv, LeaseInv
  <1>13. MoveInv' /\ Faithful' /\ Filled'
    BY <1>1 DEF IndInv, MoveInv, Hosted, Faithful, Filled, Holds, Active, Delivered
  <1>14. KeyInv'
    <2>1. \A f \in Frames : owner'[f] # NONE => fkey[f] = NoKey
      BY <1>4 DEF IndInv, KeyInv
    <2>2. \A f \in Frames : pins'[f] # {} => fkey[f] # NoKey
      BY <1>4 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, KeyInv, Holds
  <1>15. Resharded'
    BY <1>1 DEF IndInv, Resharded
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14, <1>15 DEF IndInv

-----------------------------------------------------------------------------
THEOREM StepAbort ==
  ASSUME IndInv, NEW q \in Requests, Abort(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE r == rd[q]
  <1>1. /\ phase[q] \in {"routed", "handoff"}
        /\ \A t \in xfers : t.q # q
        /\ owner' = [f \in Frames |-> IF owner[f] = q /\ FrameReplica[f] = r THEN NONE ELSE owner[f]]
        /\ pins' = [f \in Frames |-> IF FrameReplica[f] = r THEN pins[f] \ {q} ELSE pins[f]]
        /\ phase' = [phase EXCEPT ![q] = "done"]
        /\ UNCHANGED <<content, fkey, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF Abort, tiers, known, env, flight, r
  <1>2. r \in Replicas /\ rp[q] # r
    BY <1>1 DEF IndInv, RouteInv, RouteOf, r
  <1>3. \A f \in Frames : /\ owner'[f] # NONE => owner'[f] = owner[f]
                          /\ owner[f] # q => owner'[f] = owner[f]
                          /\ FrameReplica[f] # r => owner'[f] = owner[f] /\ pins'[f] = pins[f]
                          /\ \A x \in Requests : x # q => (x \in pins'[f] <=> x \in pins[f])
                          /\ pins'[f] \subseteq pins[f]
    BY <1>1
  <1>4. \A x \in Requests : x # q => phase'[x] = phase[x]
    BY <1>1
  <1>5. TypeInv'
    <2>1. /\ DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f \in Frames : content'[f] = [j \in Ranks |-> content'[f][j]]
      BY <1>1
    <2>2. owner' \in [Frames -> Requests \cup {NONE}] /\ pins' \in [Frames -> SUBSET Requests]
          /\ phase' \in [Requests -> Phases]
      BY <1>1 DEF Phases
    <2> QED
      BY <1>1, <2>1, <2>2 DEF TypeInv
  <1>6. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. RouteOf(x)
      BY DEF IndInv, RouteInv
    <2> QED
      BY <2>1, <1>1, <1>4 DEF RouteOf
  <1>7. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY <1>1 DEF PrefillInv
    <2>1. PrefillOf(x, i)
      BY DEF IndInv, PrefillInv
    <2>2. pf[x][i] \in Frames /\ (owner[pf[x][i]] = x \/ x \in pins[pf[x][i]])
      BY PrefillHeld
    <2>3. x = q => FrameReplica[pf[x][i]] # r
      BY <2>1, <1>2 DEF PrefillOf
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1, <1>3 DEF PrefillOf, Holds
  <1>8. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. CASE x # q
      <3>1. HasPages(x) /\ Active(x) => \A i \in ItemsOf(x) :
              /\ owner'[df[x][i]] = owner[df[x][i]]
              /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
        <4> SUFFICES ASSUME HasPages(x), Active(x), NEW i \in ItemsOf(x)
                     PROVE  /\ owner'[df[x][i]] = owner[df[x][i]]
                            /\ x \in pins[df[x][i]] => x \in pins'[df[x][i]]
          OBVIOUS
        <4>1. df[x][i] \in Frames /\ (owner[df[x][i]] = x \/ fkey[df[x][i]] # NoKey)
          BY <2>1 DEF DecodeOf, IndInv, KeyInv
        <4> QED
          BY <4>1, <2>2, <1>3 DEF IndInv, KeyInv, NONE
      <3> QED
        BY <2>1, <2>2, <3>1, <1>1, <1>4, DecodeKept
    <2>3. CASE x = q
      <3>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
        BY <2>1, <2>3, DecodeSplit
      <3>2. ~Active(q)' /\ phase'[q] = "done" /\ HasPages(q)' = HasPages(q)
        BY <1>1 DEF Active, HasPages
      <3>3. DA(q)' /\ DB(q)' /\ DC(q)' /\ DD(q)' /\ DE(q)'
        BY <3>1, <3>2, <1>1 DEF DA, DB, DC, DD, DE
      <3> QED
        BY <2>3, <3>3, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>9. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      BY <1>1, <1>4 DEF IndInv, CopyInv, CopyOk, ItemKey, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      BY <1>1, <1>4 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, CopyInv
  <1>10. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE
                 PROVE  /\ owner'[f] \in Requests
                        /\ \E i \in ItemsOf(owner'[f]) :
                              \/ pstate[owner'[f]] = "computed" /\ i \in Unkeyed /\ pf[owner'[f]][i] = f
                              \/ HasPages(owner'[f]) /\ phase'[owner'[f]] \in {"routed", "handoff", "decode"}
                                 /\ df[owner'[f]][i] = f /\ via[owner'[f]][i] # "hit"
      BY <1>1 DEF OwnInv, HasPages, Active
    <2>1. owner'[f] = owner[f] /\ ~(owner[f] = q /\ FrameReplica[f] = r)
      BY <1>1, <1>3
    <2>2. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
            \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
            \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
      BY <2>1 DEF IndInv, OwnInv
    <2>3. CASE owner[f] = q
      <3>1. \A i \in ItemsOf(q) : HasPages(q) /\ Active(q) => FrameReplica[df[q][i]] = r
        BY DEF IndInv, DecodeInv, DecodeOf, r
      <3> QED
        BY <2>1, <2>2, <2>3, <3>1 DEF Active
    <2>4. CASE owner[f] # q
      <3>1. phase'[owner[f]] = phase[owner[f]]
        BY <2>4, <2>2, <1>4
      <3> QED
        BY <2>1, <2>2, <3>1 DEF Active
    <2> QED
      BY <2>3, <2>4
  <1>11. LeaseInv' /\ MoveInv' /\ Faithful' /\ Resharded'
    BY <1>1 DEF IndInv, LeaseInv, MoveInv, Hosted, Faithful, Resharded
  <1>12. KeyInv'
    <2>1. \A f \in Frames : owner'[f] # NONE => fkey[f] = NoKey
      BY <1>3 DEF IndInv, KeyInv
    <2>2. \A f \in Frames : pins'[f] # {} => fkey[f] # NoKey
      BY <1>3 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, KeyInv, Holds
  <1>13. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  Holds(df[x][i], Want(x, i, ds[x]))
      BY <1>1 DEF Filled, Holds
    <2>1. x # q /\ Active(x) /\ Delivered(x, i)
      BY <1>1, <1>4 DEF Active, Delivered
    <2> QED
      BY <2>1 DEF IndInv, Filled
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13 DEF IndInv
=============================================================================
