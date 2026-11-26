------------------------------ MODULE PlaneStep1 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for a request's first steps: Route,        *)
(* Compute (the prefill) and Reserve (the decode).                         *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
THEOREM StepRoute ==
  ASSUME IndInv, NEW q \in Requests, Route(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. PICK p \in Replicas, d \in Replicas :
          /\ p # d
          /\ rp' = [rp EXCEPT ![q] = p]
          /\ rd' = [rd EXCEPT ![q] = d]
          /\ ps' = [ps EXCEPT ![q] = seed[p]]
          /\ ds' = [ds EXCEPT ![q] = seed[d]]
    BY DEF Route
  <1>2. /\ phase[q] = "new" /\ phase' = [phase EXCEPT ![q] = "routed"]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF Route, device, tiers, known, env, flight
  (* Request q has done nothing: no page, copy, lease or fill of its own.    *)
  <1>3. /\ pstate[q] = "none" /\ \A i \in Items : fill[q][i] = NONE
        /\ ~HasPages(q) /\ \A i \in Items : df[q][i] = NONE /\ via[q][i] = NONE
        /\ \A t \in xfers : t.q # q
        /\ \A f \in Frames : q \notin lease[f]
    <2>1. RouteOf(q) /\ DecodeOf(q)
      BY DEF IndInv, RouteInv, DecodeInv
    <2>2. pstate[q] = "none" /\ \A i \in Items : fill[q][i] = NONE
      BY <1>2, <2>1 DEF RouteOf
    <2>3. ~HasPages(q)
      BY <2>2 DEF HasPages
    <2>4. \A t \in xfers : t.q # q
      BY <1>2 DEF IndInv, CopyInv, CopyOk
    <2>5. \A f \in Frames : q \notin lease[f]
      BY <2>2 DEF IndInv, LeaseInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF DecodeOf
  <1>4. \A x \in Requests : x # q =>
          /\ phase'[x] = phase[x] /\ rp'[x] = rp[x] /\ rd'[x] = rd[x]
          /\ ps'[x] = ps[x] /\ ds'[x] = ds[x]
    BY <1>1, <1>2
  <1>5. phase'[q] = "routed" /\ rp'[q] = p /\ rd'[q] = d /\ ps'[q] = seed[p] /\ ds'[q] = seed[d]
    BY <1>1, <1>2
  <1>6. TypeInv'
    BY <1>1, <1>2 DEF Phases
  <1>7. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. CASE x = q
      BY <2>1, <1>5, <1>2, <1>1, <1>3 DEF RouteOf
    <2>2. CASE x # q
      BY <2>2, <1>4, <1>2 DEF IndInv, RouteInv, RouteOf
    <2> QED
      BY <2>1, <2>2
  <1>8. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY <1>2 DEF PrefillInv
    <2>1. x # q
      BY <1>3
    <2>2. PrefillOf(x, i)
      BY DEF IndInv, PrefillInv
    <2> QED
      BY <2>1, <2>2, <1>4, <1>2 DEF PrefillOf, Holds
  <1>9. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. CASE x = q
      <3>1. ~HasPages(q)' /\ \A i \in Items : df'[q][i] = NONE /\ via'[q][i] = NONE
        BY <1>3, <1>2 DEF HasPages
      <3>2. \A i \in ItemsOf(q) : via'[q][i] = NONE
        BY <3>1 DEF ItemsOf, Items, FullNames
      <3>3. \A i \in Items : fill'[q][i] = NONE
        BY <1>3, <1>2
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, <1>5 DEF DecodeOf, NONE
    <2>2. CASE x # q
      <3>1. DecodeOf(x)
        BY DEF IndInv, DecodeInv
      <3>2. HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
        BY <2>2, <1>4, <1>2 DEF HasPages, Active
      <3>3. \A i \in Items : ItemKey(x, i)' = ItemKey(x, i) /\ Delivered(x, i)' = Delivered(x, i)
        BY <2>2, <1>4, <1>2 DEF ItemKey, Delivered
      <3> QED
        BY <2>2, <3>1, <1>4, <1>2, DecodeKept
    <2> QED
      BY <2>1, <2>2
  <1>10. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q # q /\ t.q \in Requests
        BY <1>3 DEF IndInv, CopyInv, CopyOk
      <3>2. \A i : ItemKey(t.q, i)' = ItemKey(t.q, i)
        BY <3>1, <1>4 DEF ItemKey
      <3> QED
        BY <3>1, <3>2, <1>4, <1>2 DEF CopyOk, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      BY <1>2, <1>4, <1>5 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>2 DEF IndInv, CopyInv
  <1>11. LeaseInv' /\ MoveInv' /\ KeyInv' /\ Faithful'
    BY <1>2 DEF IndInv, LeaseInv, MoveInv, KeyInv, Faithful, Hosted, Holds
  <1>12. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  Holds(df[x][i], Want(x, i, ds'[x]))
      BY <1>2 DEF Filled, Holds
    <2>1. x # q
      <3>1. i \in Items
        BY DEF ItemsOf, Items, FullNames
      <3> QED
        BY <3>1, <1>3, <1>2 DEF Delivered, NONE
    <2> QED
      BY <2>1, <1>4, <1>2 DEF IndInv, Filled, Active, Delivered
  <1>13. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers', t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease'[t.src], NEW j \in Ranks \ t.left
                 PROVE  content'[t.dst][j] = Slice(Want(t.q, t.i, ps'[t.q]), Part[Lay(t.dst)][j])
      BY DEF Resharded
    <2>1. t \in xfers /\ t.q # q /\ t.q \in Requests
      BY <1>2, <1>3 DEF IndInv, CopyInv, CopyOk
    <2> QED
      BY <2>1, <1>4, <1>2 DEF IndInv, Resharded
  <1>14. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner[f] # NONE
                 PROVE  /\ owner[f] \in Requests
                        /\ \E i \in ItemsOf(owner[f]) :
                              \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
                              \/ HasPages(owner[f])' /\ Active(owner[f])' /\ df[owner[f]][i] = f
                                 /\ via[owner[f]][i] # "hit"
      BY <1>2 DEF OwnInv
    <2>1. owner[f] \in Requests /\ owner[f] # q
      BY <1>3 DEF IndInv, OwnInv
    <2>2. HasPages(owner[f])' = HasPages(owner[f]) /\ Active(owner[f])' = Active(owner[f])
      BY <2>1, <1>4, <1>2 DEF HasPages, Active
    <2> QED
      BY <2>1, <2>2 DEF IndInv, OwnInv
  <1> QED
    BY <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12, <1>13, <1>14 DEF IndInv

-----------------------------------------------------------------------------
(* The prefill computes request q's prompt.                                 *)
THEOREM StepCompute ==
  ASSUME IndInv, NEW q \in Requests, Compute(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE r == rp[q]
             s == ps[q]
             hit == {i \in Full[q] : Cached(r, Key(s, Prefix[q][i])) # {}}
             need == ItemsOf(q) \ hit
             at(i) == CHOOSE f \in Cached(r, Key(s, Prefix[q][i])) : TRUE
  <1>1. /\ phase[q] = "routed" /\ pstate[q] = "none"
        /\ pstate' = [pstate EXCEPT ![q] = "computed"]
        /\ UNCHANGED <<lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, df, via, fill, xfers, moves, nmoves>>
    BY DEF Compute, tiers, known, env, flight
  <1>2. PICK a \in [Items -> Frames] :
          /\ Distinct(a, need, FreeFrames(r))
          /\ LET new == {a[i] : i \in need}
                 item(f) == CHOOSE i \in need : a[i] = f
                 reused == {at(i) : i \in hit}
             IN /\ pf' = [pf EXCEPT ![q] = [i \in Items |->
                              IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]]
                /\ content' = [f \in Frames |->
                              IF f \in new THEN PageOf(Want(q, item(f), s), Lay(f)) ELSE content[f]]
                /\ fkey' = [f \in Frames |->
                              IF f \in new /\ item(f) \in Full[q]
                              THEN Key(s, Prefix[q][item(f)]) ELSE fkey[f]]
                /\ owner' = [f \in Frames |->
                              IF f \in new /\ item(f) \in Unkeyed THEN q ELSE owner[f]]
                /\ pins' = [f \in Frames |->
                              IF f \in reused \/ (f \in new /\ item(f) \in Full[q])
                              THEN pins[f] \cup {q} ELSE pins[f]]
                /\ misread' = misread \cup
                              {[q |-> q, i |-> i, at |-> "prefill"] :
                                  i \in {j \in hit : ~Holds(at(j), Want(q, j, s))}}
    BY DEF Compute, Assignments
  <1> DEFINE new == {a[i] : i \in need}
             item(f) == CHOOSE i \in need : a[i] = f
             reused == {at(i) : i \in hit}
  (* The step's equations in the names above, whose definitions stay hidden. *)
  <1>3. /\ pf' = [pf EXCEPT ![q] = [i \in Items |->
                    IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]]
        /\ content' = [f \in Frames |->
                    IF f \in new THEN PageOf(Want(q, item(f), s), Lay(f)) ELSE content[f]]
        /\ fkey' = [f \in Frames |->
                    IF f \in new /\ item(f) \in Full[q] THEN Key(s, Prefix[q][item(f)]) ELSE fkey[f]]
        /\ owner' = [f \in Frames |-> IF f \in new /\ item(f) \in Unkeyed THEN q ELSE owner[f]]
        /\ pins' = [f \in Frames |->
                    IF f \in reused \/ (f \in new /\ item(f) \in Full[q])
                    THEN pins[f] \cup {q} ELSE pins[f]]
        /\ misread' = misread \cup
                    {[q |-> q, i |-> i, at |-> "prefill"] :
                        i \in {j \in hit : ~Holds(at(j), Want(q, j, s))}}
    BY <1>2 DEF new, item, reused
  <1>4. /\ \A i : i \in hit <=> i \in Full[q] /\ Cached(r, Key(s, Prefix[q][i])) # {}
        /\ \A i : i \in need <=> i \in ItemsOf(q) /\ i \notin hit
        /\ \A f : f \in new <=> \E i \in need : a[i] = f
        /\ \A f : f \in reused <=> \E i \in hit : at(i) = f
        /\ \A i \in hit : at(i) \in Cached(r, Key(s, Prefix[q][i]))
    BY DEF hit, need, new, reused, at
  <1>5. r \in Replicas /\ s \in Seeds /\ r = rp[q] /\ s = ps[q]
    BY <1>1 DEF IndInv, RouteInv, RouteOf, r, s
  <1>6. \A i \in hit : /\ i \in Full[q] /\ i \in Items
                       /\ at(i) \in Frames /\ FrameReplica[at(i)] = r
                       /\ fkey[at(i)] = Key(s, Prefix[q][i])
                       /\ Holds(at(i), Want(q, i, s))
    <2> SUFFICES ASSUME NEW i \in hit
                 PROVE  /\ i \in Full[q] /\ i \in Items
                        /\ at(i) \in Frames /\ FrameReplica[at(i)] = r
                        /\ fkey[at(i)] = Key(s, Prefix[q][i])
                        /\ Holds(at(i), Want(q, i, s))
      OBVIOUS
    <2>1. i \in Full[q] /\ i \in Items
      BY <1>4 DEF Items, FullNames
    <2>2. at(i) \in Frames /\ FrameReplica[at(i)] = r /\ fkey[at(i)] = Key(s, Prefix[q][i])
      BY <1>4 DEF Cached, FramesOf
    <2>3. Prefix[q][i] \in Prefixes
      BY <2>1
    <2>4. fkey[at(i)] = [s |-> s, p |-> Prefix[q][i]]
      BY <2>2, KeyForm
    <2>5. fkey[at(i)] # NoKey
      BY <2>4, <1>5 DEF NoKey, NONE
    <2>6. Holds(at(i), Page(s, Prefix[q][i]))
      BY <2>2, <2>4, <2>5 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <2>6, WantFull
  <1>7. \A i \in need : /\ a[i] \in FreeFrames(r)
                        /\ \A j \in need : i # j => a[i] # a[j]
                        /\ i \in ItemsOf(q) /\ i \in Items
    BY <1>2, <1>4 DEF Distinct, ItemsOf, Items, FullNames
  <1>8. \A i \in need : item(a[i]) = i
    BY <1>7 DEF item
  <1>9. \A f \in new : item(f) \in need /\ a[item(f)] = f
    BY <1>4, <1>8
  <1>10. \A f \in new : /\ f \in Frames /\ FrameReplica[f] = r
                        /\ owner[f] = NONE /\ fkey[f] = NoKey /\ pins[f] = {} /\ lease[f] = {}
                        /\ \A x \in Requests : pstate[x] = "computed" => \A i \in ItemsOf(x) : pf[x][i] # f
                        /\ \A x \in Requests : Active(x) => \A i \in ItemsOf(x) : df[x][i] # f
                        /\ \A t \in xfers : t.dst # f /\ (t.held => t.src # f)
                        /\ \A m \in moves : m.src # f /\ m.dst # f
    BY <1>9, <1>7, FreeUnused
  <1>11. \A i \in hit : at(i) \notin new
    BY <1>6, <1>10, <1>5, KeyForm DEF NoKey, NONE
  <1>12. Full[q] \cap Unkeyed = {} /\ ItemsOf(q) = Full[q] \cup Unkeyed
    BY DEF ItemsOf, FullNames
  (* Every page but the new ones keeps its content, key and owner; pins grow. *)
  <1>13. \A f \in Frames : f \notin new =>
            content'[f] = content[f] /\ fkey'[f] = fkey[f] /\ owner'[f] = owner[f]
    BY <1>3
  <1>14. \A f \in Frames : pins[f] \subseteq pins'[f] /\ pins'[f] \subseteq pins[f] \cup {q}
    BY <1>3
  <1>15. \A i \in need :
            /\ content'[a[i]] = PageOf(Want(q, i, s), Lay(a[i]))
            /\ i \in Full[q] => fkey'[a[i]] = Key(s, Prefix[q][i]) /\ q \in pins'[a[i]] /\ owner'[a[i]] = NONE
            /\ i \in Unkeyed => owner'[a[i]] = q /\ fkey'[a[i]] = NoKey
    <2> SUFFICES ASSUME NEW i \in need
                 PROVE  /\ content'[a[i]] = PageOf(Want(q, i, s), Lay(a[i]))
                        /\ i \in Full[q] => fkey'[a[i]] = Key(s, Prefix[q][i]) /\ q \in pins'[a[i]]
                                            /\ owner'[a[i]] = NONE
                        /\ i \in Unkeyed => owner'[a[i]] = q /\ fkey'[a[i]] = NoKey
      OBVIOUS
    <2>1. a[i] \in new /\ item(a[i]) = i /\ a[i] \in Frames
      BY <1>4, <1>8, <1>10
    <2>2. owner[a[i]] = NONE /\ fkey[a[i]] = NoKey
      BY <2>1, <1>10
    <2> QED
      BY <2>1, <2>2, <1>3, <1>12
  <1>16. \A i \in hit : q \in pins'[at(i)]
    BY <1>3, <1>4, <1>6
  <1>17. /\ \A i \in Items : pf'[q][i] = IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE
         /\ \A x \in Requests : x # q => pf'[x] = pf[x]
    BY <1>3
  <1>18. TypeInv'
    <2>1. DOMAIN content' = Frames /\ \A f \in Frames : DOMAIN content'[f] = Ranks
          /\ \A f0 \in Frames : content'[f0] = [j \in Ranks |-> content'[f0][j]]
      BY <1>3 DEF PageOf
    <2>2. fkey' \in [Frames -> Keys \cup {NoKey}]
      <3>1. \A f \in new : item(f) \in Full[q] => Key(s, Prefix[q][item(f)]) \in Keys
        <4> SUFFICES ASSUME NEW f \in new, item(f) \in Full[q]
                     PROVE  Key(s, Prefix[q][item(f)]) \in Keys
          OBVIOUS
        <4>1. <<s, Prefix[q][item(f)]>> \in Seeds \X Prefixes
          BY <1>5
        <4> QED
          BY <4>1 DEF Keys
      <3> QED
        BY <1>3, <3>1
    <2>3. owner' \in [Frames -> Requests \cup {NONE}] /\ pins' \in [Frames -> SUBSET Requests]
      BY <1>3
    <2>4. pf' \in [Requests -> [Items -> Frames \cup {NONE}]]
      <3>1. \A i \in Items : (IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE)
                                \in Frames \cup {NONE}
        BY <1>6
      <3>2. [i \in Items |-> IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]
              \in [Items -> Frames \cup {NONE}]
        BY <3>1
      <3> QED
        BY <3>2, <1>3
    <2>5. pstate' \in [Requests -> {"none", "computed", "released"}]
      BY <1>1
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5
  <1>19. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. CASE x = q
      <3>1. \A i \in ItemsOf(q) : pf'[q][i] \in Frames
        <4> SUFFICES ASSUME NEW i \in ItemsOf(q) PROVE pf'[q][i] \in Frames
          OBVIOUS
        <4>1. i \in Items
          BY <1>12 DEF Items, FullNames
        <4>2. CASE i \in hit
          BY <4>1, <4>2, <1>17, <1>6
        <4>3. CASE i \notin hit
          BY <4>1, <4>3, <1>17, <1>4
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <2>1, <3>1, <1>1 DEF IndInv, RouteInv, RouteOf
    <2>2. CASE x # q
      BY <2>2, <1>1, <1>17 DEF IndInv, RouteInv, RouteOf
    <2> QED
      BY <2>1, <2>2
  <1>20. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate'[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY DEF PrefillInv
    <2>1. CASE x = q
      <3>1. CASE i \in hit
        <4>1. pf'[x][i] = at(i) /\ at(i) \notin new
          BY <2>1, <3>1, <1>17, <1>6, <1>11
        <4>2. content'[at(i)] = content[at(i)] /\ fkey'[at(i)] = fkey[at(i)]
          BY <3>1, <4>1, <1>13, <1>6
        <4> QED
          BY <2>1, <3>1, <4>1, <4>2, <1>6, <1>16, <1>1, <1>12, <1>5 DEF PrefillOf, Holds
      <3>2. CASE i \notin hit
        <4>1. i \in need /\ i \in Items
          BY <2>1, <3>2, <1>4 DEF ItemsOf, Items, FullNames
        <4>2. pf'[x][i] = a[i]
          BY <2>1, <3>2, <4>1, <1>17
        <4>3. a[i] \in Frames /\ FrameReplica[a[i]] = r
          BY <4>1, <1>7 DEF FreeFrames, FramesOf
        <4> QED
          BY <2>1, <4>1, <4>2, <4>3, <1>15, <1>1, <1>5, <1>12 DEF PrefillOf, Holds
      <3> QED
        BY <3>1, <3>2
    <2>2. CASE x # q
      <3>1. pstate[x] = "computed" /\ pf'[x] = pf[x]
        BY <2>2, <1>1, <1>17
      <3>2. PrefillOf(x, i)
        BY <3>1 DEF IndInv, PrefillInv
      <3>3. pf[x][i] \notin new /\ pf[x][i] \in Frames
        BY <3>1, <3>2, <1>10 DEF PrefillOf
      <3> QED
        BY <3>1, <3>2, <3>3, <1>13, <1>14, <1>1 DEF PrefillOf, Holds
    <2> QED
      BY <2>1, <2>2
  <1>21. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. HasPages(x)' = HasPages(x) /\ Active(x)' = Active(x)
          /\ \A i \in Items : ItemKey(x, i)' = ItemKey(x, i) /\ Delivered(x, i)' = Delivered(x, i)
      BY <1>1 DEF HasPages, Active, ItemKey, Delivered
    <2>3. HasPages(x) /\ Active(x) => \A i \in ItemsOf(x) :
            /\ df[x][i] \in Frames /\ df[x][i] \notin new
            /\ fkey'[df[x][i]] = fkey[df[x][i]] /\ owner'[df[x][i]] = owner[df[x][i]]
            /\ pins[df[x][i]] \subseteq pins'[df[x][i]]
      BY <2>1, <1>10, <1>13, <1>14 DEF DecodeOf
    <2>4. \A i \in ItemsOf(x) : pstate[x] = "computed" => pstate'[x] = "computed"
      BY <1>1
    <2> QED
      BY <2>1, <2>3, <1>1, DecodeKept
  <1>22. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t)
        BY DEF IndInv, CopyInv
      <3>2. t.q \in Requests /\ (pstate[t.q] = "computed" => pstate'[t.q] = "computed")
        BY <3>1, <1>1 DEF CopyOk
      <3>3. \A i : ItemKey(t.q, i)' = ItemKey(t.q, i)
        BY <1>1 DEF ItemKey
      <3>4. t.q # q
        BY <3>1, <1>1 DEF CopyOk
      <3>5. pf'[t.q] = pf[t.q]
        BY <3>1, <3>4, <1>17 DEF CopyOk
      <3> QED
        BY <3>1, <3>2, <3>3, <3>5, <1>1 DEF CopyOk, Lay
    <2> QED
      BY <2>1, <1>1 DEF IndInv, CopyInv
  <1>23. LeaseInv'
    <2> SUFFICES ASSUME NEW f \in Frames, NEW x \in lease'[f]
                 PROVE  pstate'[x] = "computed" /\ \E i \in ItemsOf(x) : pf'[x][i] = f
      BY DEF LeaseInv
    <2>1. pstate[x] = "computed" /\ \E i \in ItemsOf(x) : pf[x][i] = f
      BY <1>1 DEF IndInv, LeaseInv
    <2>2. x # q /\ x \in Requests
      BY <2>1, <1>1
    <2> QED
      BY <2>1, <2>2, <1>1, <1>17
  <1>24. MoveInv'
    <2>1. \A m \in moves : m.from = "device" => m.src \notin new
      BY <1>10
    <2> QED
      BY <1>1, <2>1, <1>13 DEF IndInv, MoveInv, Hosted
  <1>25. KeyInv'
    <2>1. \A f \in Frames : fkey'[f] # NoKey =>
            content'[f] = PageOf(Page(fkey'[f].s, fkey'[f].p), Lay(f))
      <3> SUFFICES ASSUME NEW f \in Frames, fkey'[f] # NoKey
                   PROVE  content'[f] = PageOf(Page(fkey'[f].s, fkey'[f].p), Lay(f))
        OBVIOUS
      <3>1. CASE f \in new
        <4>1. item(f) \in need /\ a[item(f)] = f
          BY <3>1, <1>9
        <4>2. item(f) \in Full[q]
          BY <3>1, <4>1, <1>15, <1>7, <1>12
        <4>3. fkey'[f] = [s |-> s, p |-> Prefix[q][item(f)]]
          BY <4>1, <4>2, <1>15, KeyForm
        <4>4. content'[f] = PageOf(Page(s, Prefix[q][item(f)]), Lay(f))
          BY <4>1, <4>2, <1>15, WantFull
        <4> QED
          BY <4>3, <4>4
      <3>2. CASE f \notin new
        BY <3>2, <1>13 DEF IndInv, KeyInv, Holds
      <3> QED
        BY <3>1, <3>2
    <2>2. \A f, g \in Frames :
            f # g /\ FrameReplica[f] = FrameReplica[g] /\ fkey'[f] = fkey'[g] => fkey'[f] = NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, NEW g \in Frames, f # g,
                          FrameReplica[f] = FrameReplica[g], fkey'[f] = fkey'[g], fkey'[f] # NoKey
                   PROVE  FALSE
        OBVIOUS
      (* A new page keyed is of a full item of `need`, under that item's key.  *)
      <3>1. \A y \in new : fkey'[y] # NoKey =>
               /\ item(y) \in need /\ item(y) \in Full[q] /\ a[item(y)] = y
               /\ fkey'[y] = Key(s, Prefix[q][item(y)]) /\ FrameReplica[y] = r
        BY <1>9, <1>15, <1>10, <1>12
      <3>2. CASE f \in new /\ g \in new
        <4>1. item(f) # item(g)
          BY <3>2, <3>1
        <4>2. Prefix[q][item(f)] = Prefix[q][item(g)]
          BY <3>2, <3>1, KeyEq
        <4>3. item(f) \in Full[q] /\ item(g) \in Full[q]
          BY <3>2, <3>1
        <4> QED
          BY <4>1, <4>2, <4>3, PrefixDistinct
      <3>3. CASE f \in new /\ g \notin new
        <4>1. fkey[g] = Key(s, Prefix[q][item(f)]) /\ FrameReplica[g] = r
          BY <3>3, <3>1, <1>13
        <4>2. g \in Cached(r, Key(s, Prefix[q][item(f)]))
          BY <4>1 DEF Cached, FramesOf
        <4> QED
          BY <3>3, <3>1, <4>2, <1>4
      <3>4. CASE f \notin new /\ g \in new
        <4>1. fkey[f] = Key(s, Prefix[q][item(g)]) /\ FrameReplica[f] = r
          BY <3>4, <3>1, <1>13
        <4>2. f \in Cached(r, Key(s, Prefix[q][item(g)]))
          BY <4>1 DEF Cached, FramesOf
        <4> QED
          BY <3>4, <3>1, <4>2, <1>4
      <3>5. CASE f \notin new /\ g \notin new
        BY <3>5, <1>13 DEF IndInv, KeyInv
      <3> QED
        BY <3>2, <3>3, <3>4, <3>5
    <2>3. \A f \in Frames : owner'[f] # NONE => fkey'[f] = NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE PROVE fkey'[f] = NoKey
        OBVIOUS
      <3>1. CASE f \in new
        <4>1. item(f) \in need /\ a[item(f)] = f
          BY <3>1, <1>9
        <4> QED
          BY <4>1, <1>15, <1>12, <1>7
      <3>2. CASE f \notin new
        BY <3>2, <1>13 DEF IndInv, KeyInv
      <3> QED
        BY <3>1, <3>2
    <2>4. \A f \in Frames : pins'[f] # {} => fkey'[f] # NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, pins'[f] # {} PROVE fkey'[f] # NoKey
        OBVIOUS
      <3>1. CASE f \in new
        <4>1. item(f) \in need /\ a[item(f)] = f
          BY <3>1, <1>9
        <4>2. f \notin reused
          BY <3>1, <1>4, <1>11
        <4>3. item(f) \in Full[q]
          BY <3>1, <4>2, <1>3, <1>10
        <4>4. fkey'[f] = [s |-> s, p |-> Prefix[q][item(f)]]
          BY <4>1, <4>3, <1>15, KeyForm
        <4> QED
          BY <4>4, <1>5 DEF NoKey, NONE
      <3>2. CASE f \in reused /\ f \notin new
        <4>1. PICK i \in hit : at(i) = f
          BY <3>2, <1>4
        <4>2. fkey'[f] = [s |-> s, p |-> Prefix[q][i]]
          BY <4>1, <3>2, <1>6, <1>13, KeyForm
        <4> QED
          BY <4>2, <1>5 DEF NoKey, NONE
      <3>3. CASE f \notin reused /\ f \notin new
        <4>1. pins'[f] = pins[f]
          BY <3>3, <1>3
        <4> QED
          BY <3>3, <4>1, <1>13 DEF IndInv, KeyInv
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>5. /\ \A h \in Slots : hkey'[h] # NoKey =>
               hcontent'[h] = PageOf(Page(hkey'[h].s, hkey'[h].p), SlotLayout[h])
          /\ \A k \in Keys, l \in Layouts : store'[k][l] # AbsentPage =>
               store'[k][l] = PageOf(Page(k.s, k.p), l)
          /\ \A h, g \in Slots :
               h # g /\ SlotNode[h] = SlotNode[g] /\ SlotLayout[h] = SlotLayout[g] /\ hkey'[h] = hkey'[g]
                 => hkey'[h] = NoKey
      BY <1>1 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5 DEF KeyInv, Holds
  <1>26. Faithful'
    <2>1. {j \in hit : ~Holds(at(j), Want(q, j, s))} = {}
      BY <1>6
    <2> QED
      BY <1>3, <2>1 DEF IndInv, Faithful
  <1>27. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  content'[df'[x][i]] = PageOf(Want(x, i, ds'[x]), Lay(df'[x][i]))
      BY DEF Filled, Holds
    <2>1. Active(x) /\ Delivered(x, i)
      BY <1>1 DEF Active, Delivered
    <2>2. Holds(df[x][i], Want(x, i, ds[x]))
      BY <2>1 DEF IndInv, Filled
    <2>3. df[x][i] \in Frames /\ df[x][i] \notin new
      <3>1. df[x][i] # NONE
        <4>1. i \in Items
          BY DEF ItemsOf, Items, FullNames
        <4>2. HasPages(x)
          BY <2>1, <4>1 DEF Delivered, HasPages, NONE
        <4> QED
          BY <4>1, <4>2, <2>1 DEF IndInv, DecodeInv, DecodeOf
      <3> QED
        BY <3>1, <2>1, <1>10, DecodeHeld
    <2> QED
      BY <2>2, <2>3, <1>1, <1>13 DEF Holds
  <1>28. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers', t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease'[t.src], NEW j \in Ranks \ t.left
                 PROVE  content'[t.dst][j] = Slice(Want(t.q, t.i, ps'[t.q]), Part[Lay(t.dst)][j])
      BY DEF Resharded
    <2>1. t \in xfers /\ t.dst \notin new
      BY <1>1, <1>10
    <2>2. t.dst \in Frames
      <3>1. CopyOk(t)
        BY <2>1 DEF IndInv, CopyInv
      <3>2. t.q \in Requests /\ t.i \in ItemsOf(t.q) /\ Active(t.q) /\ t.dst = df[t.q][t.i]
        BY <3>1 DEF CopyOk, Active
      <3>3. df[t.q][t.i] # NONE
        BY <3>1 DEF IndInv, DecodeInv, DecodeOf, CopyOk, HasPages
      <3> QED
        BY <3>2, <3>3, DecodeHeld
    <2> QED
      BY <2>1, <2>2, <1>1, <1>13 DEF IndInv, Resharded
  <1>29. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE
                 PROVE  /\ owner'[f] \in Requests
                        /\ \E i \in ItemsOf(owner'[f]) :
                              \/ pstate'[owner'[f]] = "computed" /\ i \in Unkeyed /\ pf'[owner'[f]][i] = f
                              \/ HasPages(owner'[f]) /\ Active(owner'[f]) /\ df[owner'[f]][i] = f
                                 /\ via[owner'[f]][i] # "hit"
      BY <1>1 DEF OwnInv, HasPages, Active
    <2>1. CASE f \in new /\ owner'[f] = q
      <3>1. item(f) \in need /\ a[item(f)] = f
        BY <2>1, <1>9
      <3>2. item(f) \in Unkeyed
        BY <2>1, <3>1, <1>15, <1>12, <1>7
      <3>3. pf'[q][item(f)] = f /\ item(f) \notin hit /\ item(f) \in Items
        BY <3>1, <1>17, <1>4, <1>7
      <3> QED
        BY <2>1, <3>1, <3>2, <3>3, <1>1, <1>7
    <2>2. CASE ~(f \in new /\ owner'[f] = q)
      <3>1. owner'[f] = owner[f]
        BY <2>2, <1>3
      <3>2. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
              \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
              \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
        BY <3>1 DEF IndInv, OwnInv
      <3>3. pstate[owner[f]] = "computed" => owner[f] # q /\ pstate'[owner[f]] = "computed"
                                            /\ pf'[owner[f]] = pf[owner[f]]
        BY <3>2, <1>1, <1>17
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25, <1>26, <1>27, <1>28, <1>29 DEF IndInv
-----------------------------------------------------------------------------
(* The decode reserves request q's pages.                                   *)
THEOREM StepReserve ==
  ASSUME IndInv, NEW q \in Requests, Reserve(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE r == rd[q]
             s == ds[q]
             held == {i \in Full[q] : Cached(r, Key(s, Prefix[q][i])) # {}}
             at(i) == CHOOSE f \in Cached(r, Key(s, Prefix[q][i])) : TRUE
  <1>1. /\ phase[q] = "routed" /\ \A i \in Items : fill[q][i] = NONE
        /\ UNCHANGED <<content, fkey, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, xfers, moves, nmoves, misread>>
    BY DEF Reserve, tiers, known, env, flight
  <1>2. PICK hit \in SUBSET held, a \in [Items -> Frames] :
          /\ Distinct(a, ItemsOf(q) \ hit, FreeFrames(r))
          /\ LET need == ItemsOf(q) \ hit
                 new == {a[i] : i \in need}
                 reused == {at(i) : i \in hit}
             IN /\ df' = [df EXCEPT ![q] = [i \in Items |->
                              IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]]
                /\ owner' = [f \in Frames |-> IF f \in new THEN q ELSE owner[f]]
                /\ pins' = [f \in Frames |-> IF f \in reused THEN pins[f] \cup {q} ELSE pins[f]]
                /\ fill' = [fill EXCEPT ![q] = [i \in Items |->
                              IF i \in hit THEN "ok" ELSE IF i \in need THEN "wait" ELSE NONE]]
                /\ via' = [via EXCEPT ![q] = [i \in Items |->
                              IF i \in hit THEN "hit" ELSE NONE]]
    BY DEF Reserve, Assignments, Pinned
  <1> DEFINE need == ItemsOf(q) \ hit
             new == {a[i] : i \in need}
             reused == {at(i) : i \in hit}
  <1>3. /\ df' = [df EXCEPT ![q] = [i \in Items |->
                    IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]]
        /\ owner' = [f \in Frames |-> IF f \in new THEN q ELSE owner[f]]
        /\ pins' = [f \in Frames |-> IF f \in reused THEN pins[f] \cup {q} ELSE pins[f]]
        /\ fill' = [fill EXCEPT ![q] = [i \in Items |->
                    IF i \in hit THEN "ok" ELSE IF i \in need THEN "wait" ELSE NONE]]
        /\ via' = [via EXCEPT ![q] = [i \in Items |-> IF i \in hit THEN "hit" ELSE NONE]]
    BY <1>2 DEF need, new, reused
  <1>4. /\ \A i : i \in hit => i \in Full[q] /\ Cached(r, Key(s, Prefix[q][i])) # {}
        /\ \A i : i \in need <=> i \in ItemsOf(q) /\ i \notin hit
        /\ \A f : f \in new <=> \E i \in need : a[i] = f
        /\ \A f : f \in reused <=> \E i \in hit : at(i) = f
        /\ \A i \in hit : at(i) \in Cached(r, Key(s, Prefix[q][i]))
    BY <1>2 DEF held, need, new, reused, at
  <1>5. r \in Replicas /\ s \in Seeds /\ r = rd[q] /\ s = ds[q]
    BY <1>1 DEF IndInv, RouteInv, RouteOf, r, s
  <1>6. \A i \in hit : /\ i \in Full[q] /\ i \in Items
                       /\ at(i) \in Frames /\ FrameReplica[at(i)] = r
                       /\ fkey[at(i)] = Key(s, Prefix[q][i]) /\ fkey[at(i)] = ItemKey(q, i)
                       /\ fkey[at(i)] # NoKey
                       /\ Holds(at(i), Want(q, i, s))
    <2> SUFFICES ASSUME NEW i \in hit
                 PROVE  /\ i \in Full[q] /\ i \in Items
                        /\ at(i) \in Frames /\ FrameReplica[at(i)] = r
                        /\ fkey[at(i)] = Key(s, Prefix[q][i]) /\ fkey[at(i)] = ItemKey(q, i)
                        /\ fkey[at(i)] # NoKey
                        /\ Holds(at(i), Want(q, i, s))
      OBVIOUS
    <2>1. i \in Full[q] /\ i \in Items
      BY <1>4 DEF Items, FullNames
    <2>2. at(i) \in Frames /\ FrameReplica[at(i)] = r /\ fkey[at(i)] = Key(s, Prefix[q][i])
      BY <1>4 DEF Cached, FramesOf
    <2>3. fkey[at(i)] = [s |-> s, p |-> Prefix[q][i]]
      BY <2>2, KeyForm
    <2>4. fkey[at(i)] # NoKey
      BY <2>3, <1>5 DEF NoKey, NONE
    <2>5. Holds(at(i), Page(s, Prefix[q][i]))
      BY <2>2, <2>3, <2>4 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <2>4, <2>5, WantFull, ItemKeyFull
  <1>7. \A i \in need : /\ a[i] \in FreeFrames(r)
                        /\ \A j \in need : i # j => a[i] # a[j]
                        /\ i \in ItemsOf(q) /\ i \in Items
    BY <1>2, <1>4 DEF Distinct, need, ItemsOf, Items, FullNames
  <1>8. \A f \in new : /\ f \in Frames /\ FrameReplica[f] = r
                       /\ owner[f] = NONE /\ fkey[f] = NoKey /\ pins[f] = {} /\ lease[f] = {}
                       /\ \A x \in Requests : pstate[x] = "computed" => \A i \in ItemsOf(x) : pf[x][i] # f
                       /\ \A x \in Requests : Active(x) => \A i \in ItemsOf(x) : df[x][i] # f
                       /\ \A t \in xfers : t.dst # f /\ (t.held => t.src # f)
                       /\ \A m \in moves : m.src # f /\ m.dst # f
    BY <1>4, <1>7, FreeUnused
  <1>9. \A i \in hit : at(i) \notin new
    BY <1>6, <1>8
  <1>10. Full[q] \cap Unkeyed = {} /\ ItemsOf(q) = Full[q] \cup Unkeyed /\ ItemsOf(q) \subseteq Items
    BY DEF ItemsOf, FullNames, Items
  <1>11. \A f \in Frames : f \notin new => owner'[f] = owner[f]
    BY <1>3
  <1>12. \A f \in Frames : pins[f] \subseteq pins'[f] /\ pins'[f] \subseteq pins[f] \cup {q}
    BY <1>3
  <1>13. \A i \in need : owner'[a[i]] = q /\ a[i] \in new
    BY <1>3, <1>4, <1>7 DEF FreeFrames, FramesOf
  <1>14. \A i \in hit : q \in pins'[at(i)]
    BY <1>3, <1>4, <1>6
  <1>15. /\ \A i \in Items : df'[q][i] = IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE
         /\ \A i \in Items : fill'[q][i] = IF i \in hit THEN "ok" ELSE IF i \in need THEN "wait" ELSE NONE
         /\ \A i \in Items : via'[q][i] = IF i \in hit THEN "hit" ELSE NONE
         /\ \A x \in Requests : x # q => df'[x] = df[x] /\ fill'[x] = fill[x] /\ via'[x] = via[x]
    BY <1>3
  (* Request q holds no copy, lease, or pin yet on the decode's side.       *)
  <1>16. \A t \in xfers : t.q # q
    BY <1>1 DEF IndInv, CopyInv, CopyOk
  <1>17. TypeInv'
    <2>1. df' \in [Requests -> [Items -> Frames \cup {NONE}]]
      <3>1. [i \in Items |-> IF i \in hit THEN at(i) ELSE IF i \in need THEN a[i] ELSE NONE]
              \in [Items -> Frames \cup {NONE}]
        BY <1>6
      <3> QED
        BY <3>1, <1>3
    <2>2. fill' \in [Requests -> [Items -> Fills]] /\ via' \in [Requests -> [Items -> Ways]]
      <3>1. [i \in Items |-> IF i \in hit THEN "ok" ELSE IF i \in need THEN "wait" ELSE NONE]
              \in [Items -> Fills]
        BY DEF Fills
      <3>2. [i \in Items |-> IF i \in hit THEN "hit" ELSE NONE] \in [Items -> Ways]
        BY DEF Ways
      <3> QED
        BY <3>1, <3>2, <1>3
    <2>3. owner' \in [Frames -> Requests \cup {NONE}] /\ pins' \in [Frames -> SUBSET Requests]
      BY <1>3
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  <1>18. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. CASE x = q
      BY <2>1, <1>1 DEF IndInv, RouteInv, RouteOf
    <2>2. CASE x # q
      BY <2>2, <1>1, <1>15 DEF IndInv, RouteInv, RouteOf
    <2> QED
      BY <2>1, <2>2
  <1>19. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY <1>1 DEF PrefillInv
    <2>1. PrefillOf(x, i)
      BY DEF IndInv, PrefillInv
    <2>2. pf[x][i] \in Frames /\ pf[x][i] \notin new
      BY <2>1, <1>8 DEF PrefillOf
    <2> QED
      BY <2>1, <2>2, <1>1, <1>11, <1>12 DEF PrefillOf, Holds
  <1>20. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. CASE x # q
      <3>1. DecodeOf(x)
        BY DEF IndInv, DecodeInv
      <3>2. HasPages(x) /\ Active(x) => \A i \in ItemsOf(x) :
              /\ df[x][i] \in Frames /\ df[x][i] \notin new
              /\ owner'[df[x][i]] = owner[df[x][i]] /\ pins[df[x][i]] \subseteq pins'[df[x][i]]
        BY <3>1, <1>8, <1>11, <1>12 DEF DecodeOf
      <3> QED
        BY <2>1, <3>1, <3>2, <1>1, <1>15, DecodeKept
    <2>2. CASE x = q
      <3>1. HasPages(q)' <=> ItemsOf(q) # {}
        <4>1. \A i \in Items : fill'[q][i] # NONE <=> i \in ItemsOf(q)
          BY <1>15, <1>4, <1>10 DEF NONE
        <4> QED
          BY <4>1, <1>10 DEF HasPages
      <3>2. \A i \in Items : i \notin ItemsOf(q) => fill'[q][i] = NONE /\ via'[q][i] = NONE
                                                /\ df'[q][i] = NONE
        BY <1>15, <1>4, <1>10 DEF NONE
      <3>3. \A i \in ItemsOf(q) :
              /\ fill'[q][i] # NONE /\ df'[q][i] \in Frames /\ FrameReplica[df'[q][i]] = rd[q]
              /\ via'[q][i] = "hit" =>
                    i \in Full[q] /\ fill'[q][i] = "ok"
                    /\ fkey'[df'[q][i]] = ItemKey(q, i)' /\ q \in pins'[df'[q][i]]
              /\ via'[q][i] # "hit" => owner'[df'[q][i]] = q
        <4> SUFFICES ASSUME NEW i \in ItemsOf(q)
                     PROVE  /\ fill'[q][i] # NONE /\ df'[q][i] \in Frames /\ FrameReplica[df'[q][i]] = rd[q]
                            /\ via'[q][i] = "hit" =>
                                  i \in Full[q] /\ fill'[q][i] = "ok"
                                  /\ fkey'[df'[q][i]] = ItemKey(q, i)' /\ q \in pins'[df'[q][i]]
                            /\ via'[q][i] # "hit" => owner'[df'[q][i]] = q
          OBVIOUS
        <4>0. i \in Items /\ ItemKey(q, i)' = ItemKey(q, i)
          BY <1>10, <1>1 DEF ItemKey
        <4>1. CASE i \in hit
          BY <4>0, <4>1, <1>15, <1>6, <1>14, <1>1 DEF NONE
        <4>2. CASE i \notin hit
          <5>1. i \in need
            BY <4>2, <1>4
          <5>2. a[i] \in Frames /\ FrameReplica[a[i]] = r
            BY <5>1, <1>7 DEF FreeFrames, FramesOf
          <5> QED
            BY <4>0, <4>2, <5>1, <5>2, <1>15, <1>13, <1>5 DEF NONE
        <4> QED
          BY <4>1, <4>2
      <3>4. \A i, j \in ItemsOf(q) : i # j => df'[q][i] # df'[q][j]
        <4> SUFFICES ASSUME NEW i \in ItemsOf(q), NEW j \in ItemsOf(q), i # j, df'[q][i] = df'[q][j]
                     PROVE  FALSE
          OBVIOUS
        <4>1. CASE i \in hit /\ j \in hit
          <5>1. fkey[at(i)] = Key(s, Prefix[q][i]) /\ fkey[at(j)] = Key(s, Prefix[q][j])
            BY <4>1, <1>6
          <5>2. Prefix[q][i] # Prefix[q][j]
            BY <4>1, <1>6, PrefixDistinct
          <5>3. df'[q][i] = at(i) /\ df'[q][j] = at(j)
            BY <4>1, <1>15, <1>10
          <5>4. Key(s, Prefix[q][i]) = Key(s, Prefix[q][j])
            BY <5>1, <5>3
          <5> QED
            BY <5>2, <5>4, KeyEq
        <4>2. CASE i \in hit /\ j \notin hit
          BY <4>2, <1>15, <1>10, <1>4, <1>9, <1>13
        <4>3. CASE i \notin hit /\ j \in hit
          BY <4>3, <1>15, <1>10, <1>4, <1>9, <1>13
        <4>4. CASE i \notin hit /\ j \notin hit
          BY <4>4, <1>15, <1>10, <1>4, <1>7
        <4> QED
          BY <4>1, <4>2, <4>3, <4>4
      <3>5. \A i \in Items : fill'[q][i] \in {NONE, "ok", "wait"} /\ via'[q][i] \in {NONE, "hit"}
                             /\ (fill'[q][i] = "ok" <=> via'[q][i] = "hit")
        BY <1>15 DEF NONE
      <3>6. \A i \in ItemsOf(q) : via'[q][i] \notin {"push", "read", "pull_host", "pull_store"}
        BY <1>15, <1>10 DEF NONE
      <3>7. phase'[q] = "routed" /\ rd'[q] = rd[q]
        BY <1>1
      <3> QED
        BY <2>2, <3>1, <3>2, <3>3, <3>4, <3>5, <3>6, <3>7 DEF DecodeOf, Active
    <2> QED
      BY <2>1, <2>2
  <1>21. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q # q /\ t.q \in Requests
        BY <1>16 DEF IndInv, CopyInv, CopyOk
      <3>2. \A i : ItemKey(t.q, i)' = ItemKey(t.q, i)
        BY <1>1 DEF ItemKey
      <3> QED
        BY <3>1, <3>2, <1>1, <1>15 DEF CopyOk, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      BY <1>1, <1>15 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, CopyInv
  <1>22. LeaseInv' /\ MoveInv' /\ Faithful'
    BY <1>1 DEF IndInv, LeaseInv, MoveInv, Faithful, Hosted
  <1>23. KeyInv'
    <2>1. \A f \in Frames : owner'[f] # NONE => fkey'[f] = NoKey
      BY <1>1, <1>8, <1>11 DEF IndInv, KeyInv
    <2>2. \A f \in Frames : pins'[f] # {} => fkey'[f] # NoKey
      <3> SUFFICES ASSUME NEW f \in Frames, pins'[f] # {} PROVE fkey[f] # NoKey
        BY <1>1
      <3>1. CASE f \in reused
        BY <3>1, <1>4, <1>6
      <3>2. CASE f \notin reused
        BY <3>2, <1>3 DEF IndInv, KeyInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, KeyInv, Holds
  <1>24. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  content[df'[x][i]] = PageOf(Want(x, i, ds[x]), Lay(df'[x][i]))
      BY <1>1 DEF Filled, Holds
    <2>1. CASE x = q
      <3>1. i \in hit
        BY <2>1, <1>15, <1>10 DEF Delivered
      <3> QED
        BY <2>1, <3>1, <1>15, <1>6, <1>10 DEF Holds
    <2>2. CASE x # q
      BY <2>2, <1>15, <1>1 DEF IndInv, Filled, Holds, Active, Delivered
    <2> QED
      BY <2>1, <2>2
  <1>25. Resharded'
    BY <1>1 DEF IndInv, Resharded
  <1>26. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner'[f] # NONE
                 PROVE  /\ owner'[f] \in Requests
                        /\ \E i \in ItemsOf(owner'[f]) :
                              \/ pstate[owner'[f]] = "computed" /\ i \in Unkeyed /\ pf[owner'[f]][i] = f
                              \/ (\E j \in Items : fill'[owner'[f]][j] # NONE) /\ Active(owner'[f])
                                 /\ df'[owner'[f]][i] = f /\ via'[owner'[f]][i] # "hit"
      BY <1>1 DEF OwnInv, Active, HasPages
    <2>1. CASE f \in new
      <3>1. PICK i \in need : a[i] = f
        BY <2>1, <1>4
      <3>2. owner'[f] = q /\ i \in ItemsOf(q) /\ i \in Items /\ i \notin hit
        BY <3>1, <1>13, <1>7, <1>4
      <3>3. df'[q][i] = f /\ via'[q][i] = NONE /\ fill'[q][i] = "wait"
        BY <3>1, <3>2, <1>15
      <3>4. (\E j \in Items : fill'[q][j] # NONE) /\ Active(q)
        BY <3>2, <3>3, <1>1 DEF Active, NONE
      <3> QED
        BY <3>2, <3>3, <3>4 DEF NONE
    <2>2. CASE f \notin new
      <3>1. owner'[f] = owner[f]
        BY <2>2, <1>11
      <3>2. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
              \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
              \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
        BY <3>1 DEF IndInv, OwnInv
      <3>3. HasPages(owner[f]) => owner[f] # q
        BY <1>1 DEF HasPages
      <3>4. owner[f] # q => /\ (\E j \in Items : fill'[owner[f]][j] # NONE) = HasPages(owner[f])
                            /\ df'[owner[f]] = df[owner[f]] /\ via'[owner[f]] = via[owner[f]]
        BY <3>2, <1>15 DEF HasPages
      <3> QED
        BY <3>1, <3>2, <3>3, <3>4
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>17, <1>18, <1>19, <1>20, <1>21, <1>22, <1>23, <1>24, <1>25, <1>26 DEF IndInv
=============================================================================
