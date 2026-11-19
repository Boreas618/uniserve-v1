------------------------------ MODULE PlaneStep2 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for a request's handoff and end: Choose,   *)
(* Decode, Finish, Release (the prefill's), Abort, and a lease's Expire.   *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* The KV program chooses how request q's items reach the decode.          *)
THEOREM StepChoose ==
  ASSUME IndInv, NEW q \in Requests, Choose(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ phase[q] = "routed" /\ pstate[q] \in {"computed", "released"}
        /\ \E i \in Items : fill[q][i] # NONE
        /\ phase' = [phase EXCEPT ![q] = "handoff"]
        /\ UNCHANGED <<content, fkey, owner, pins, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<rp, rd, ps, ds, pstate, pf, df, xfers, moves, nmoves, misread>>
    BY DEF Choose, tiers, known, env, flight
  <1>2. PICK full \in Paths, tail \in TailPaths :
          /\ Found(q, full)
          /\ LET refused == (ps[q] # ds[q] /\ "SeedBlind" \notin Hazards) \/ pstate[q] = "released"
                 path(i) == IF i \in Full[q] THEN full ELSE tail
                 way(i) == IF fill[q][i] # "wait" THEN via[q][i]
                           ELSE IF refused /\ path(i) \in {"push", "read"} THEN "compute"
                           ELSE path(i)
                 leased == {pf[q][i] : i \in {j \in ItemsOf(q) : fill[q][j] = "wait" /\ way(j) = "read"}}
             IN /\ via' = [via EXCEPT ![q] = [i \in Items |-> IF i \in ItemsOf(q) THEN way(i) ELSE NONE]]
                /\ fill' = [fill EXCEPT ![q] = [i \in Items |->
                              IF i \in ItemsOf(q) /\ fill[q][i] = "wait" /\ way(i) = "compute"
                              THEN "miss" ELSE fill[q][i]]]
                /\ lease' = [f \in Frames |-> IF f \in leased THEN lease[f] \cup {q} ELSE lease[f]]
    BY DEF Choose
  <1> DEFINE refused == (ps[q] # ds[q] /\ "SeedBlind" \notin Hazards) \/ pstate[q] = "released"
             path(i) == IF i \in Full[q] THEN full ELSE tail
             way(i) == IF fill[q][i] # "wait" THEN via[q][i]
                       ELSE IF refused /\ path(i) \in {"push", "read"} THEN "compute"
                       ELSE path(i)
             leased == {pf[q][i] : i \in {j \in ItemsOf(q) : fill[q][j] = "wait" /\ way(j) = "read"}}
  <1>3. /\ via' = [via EXCEPT ![q] = [i \in Items |-> IF i \in ItemsOf(q) THEN way(i) ELSE NONE]]
        /\ fill' = [fill EXCEPT ![q] = [i \in Items |->
                      IF i \in ItemsOf(q) /\ fill[q][i] = "wait" /\ way(i) = "compute"
                      THEN "miss" ELSE fill[q][i]]]
        /\ lease' = [f \in Frames |-> IF f \in leased THEN lease[f] \cup {q} ELSE lease[f]]
    BY <1>2 DEF refused, path, way, leased
  <1>4. ItemsOf(q) \subseteq Items /\ ItemsOf(q) = Full[q] \cup Unkeyed /\ Full[q] \cap Unkeyed = {}
    BY DEF ItemsOf, Items, FullNames
  <1>5. DecodeOf(q) /\ HasPages(q) /\ RouteOf(q)
    BY <1>1 DEF IndInv, DecodeInv, RouteInv, HasPages
  (* Each item of q is a hit or waits; one that waits has no way yet.       *)
  <1>6. \A i \in ItemsOf(q) :
          /\ fill[q][i] \in {"ok", "wait"}
          /\ fill[q][i] = "ok" <=> via[q][i] = "hit"
          /\ fill[q][i] = "wait" => via[q][i] = NONE
    BY <1>1, <1>4, <1>5 DEF DecodeOf, NONE
  (* A push or a read is chosen only from a prefill that holds its pages:   *)
  (* one whose lease passed is refused, as one of another seed is.          *)
  <1>7. \A i \in ItemsOf(q) :
          /\ way(i) \in Ways
          /\ way(i) = "hit" <=> fill[q][i] = "ok"
          /\ way(i) \in {"push", "read"} => ps[q] = ds[q]
          /\ way(i) \in {"push", "read"} => pstate[q] = "computed"
          /\ way(i) \in {"pull_host", "pull_store"} => i \in Full[q]
    <2> SUFFICES ASSUME NEW i \in ItemsOf(q)
                 PROVE  /\ way(i) \in Ways
                        /\ way(i) = "hit" <=> fill[q][i] = "ok"
                        /\ way(i) \in {"push", "read"} => ps[q] = ds[q]
                        /\ way(i) \in {"push", "read"} => pstate[q] = "computed"
                        /\ way(i) \in {"pull_host", "pull_store"} => i \in Full[q]
      OBVIOUS
    <2>1. TailPaths = {"push", "read", "compute"}
      BY DEF TailPaths
    <2>2. path(i) \in Paths \cup {"push", "read", "compute"}
      BY <2>1 DEF path
    <2>3. i \in Unkeyed => path(i) \in {"push", "read", "compute"}
      BY <2>1, <1>4 DEF path
    <2>4. way(i) \in {"push", "read"} => fill[q][i] = "wait" /\ ~refused
      BY <1>6 DEF way, NONE
    <2>5. way(i) \in {"push", "read"} => pstate[q] = "computed"
      BY <2>4, <1>1 DEF refused
    <2> QED
      BY <1>6, <2>2, <2>3, <2>5, <1>4 DEF way, refused, Paths, Ways, NONE
  <1>8. /\ \A i \in Items : via'[q][i] = IF i \in ItemsOf(q) THEN way(i) ELSE NONE
        /\ \A i \in Items : fill'[q][i] = IF i \in ItemsOf(q) /\ fill[q][i] = "wait" /\ way(i) = "compute"
                                          THEN "miss" ELSE fill[q][i]
        /\ \A x \in Requests : x # q => via'[x] = via[x] /\ fill'[x] = fill[x] /\ phase'[x] = phase[x]
        /\ phase'[q] = "handoff"
    BY <1>3, <1>1
  <1>9. \A f \in Frames : lease'[f] = IF f \in leased THEN lease[f] \cup {q} ELSE lease[f]
    BY <1>3
  <1>10. \A f \in leased : \E i \in ItemsOf(q) : pf[q][i] = f
    BY DEF leased
  <1>22. leased # {} => pstate[q] = "computed"
    BY <1>7 DEF leased
  <1>11. \A t \in xfers : t.q # q
    BY <1>1 DEF IndInv, CopyInv, CopyOk
  <1>12. TypeInv'
    <2>1. via' \in [Requests -> [Items -> Ways]]
      <3>1. [i \in Items |-> IF i \in ItemsOf(q) THEN way(i) ELSE NONE] \in [Items -> Ways]
        BY <1>7 DEF Ways
      <3> QED
        BY <3>1, <1>3
    <2>2. fill' \in [Requests -> [Items -> Fills]]
      <3>1. [i \in Items |-> IF i \in ItemsOf(q) /\ fill[q][i] = "wait" /\ way(i) = "compute"
                             THEN "miss" ELSE fill[q][i]] \in [Items -> Fills]
        BY DEF Fills
      <3> QED
        BY <3>1, <1>3
    <2>3. lease' \in [Frames -> SUBSET Requests] /\ phase' \in [Requests -> Phases]
      BY <1>3, <1>1 DEF Phases
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3
  <1>13. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. CASE x = q
      BY <2>1, <1>5, <1>8, <1>1 DEF RouteOf
    <2>2. CASE x # q
      BY <2>2, <1>8, <1>1 DEF IndInv, RouteInv, RouteOf
    <2> QED
      BY <2>1, <2>2
  <1>14. PrefillInv'
    BY <1>1 DEF IndInv, PrefillInv, PrefillOf, Holds
  <1>15. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. CASE x # q
      <3>1. DecodeOf(x)
        BY DEF IndInv, DecodeInv
      <3> QED
        BY <2>1, <3>1, <1>8, <1>1, DecodeKept
    <2>2. CASE x = q
      <3>1. HasPages(q)'
        <4>1. PICK i \in ItemsOf(q) : TRUE
          BY <1>5, <1>4 DEF DecodeOf, HasPages
        <4> QED
          BY <4>1, <1>6, <1>8, <1>4 DEF HasPages, NONE
      <3>2. \A i \in Items : i \notin ItemsOf(q) => fill'[q][i] = NONE /\ via'[q][i] = NONE
        BY <1>8, <1>5 DEF DecodeOf
      <3>3. \A i \in ItemsOf(q) : fill'[q][i] # NONE /\ df[q][i] \in Frames
        BY <1>8, <1>6, <1>5, <1>4 DEF DecodeOf, NONE
      <3>4. \A i \in ItemsOf(q) :
              /\ FrameReplica[df[q][i]] = rd[q]
              /\ via'[q][i] = "hit" =>
                    i \in Full[q] /\ fill'[q][i] = "ok"
                    /\ fkey[df[q][i]] = ItemKey(q, i) /\ q \in pins[df[q][i]]
              /\ via'[q][i] # "hit" => owner[df[q][i]] = q
        <4> SUFFICES ASSUME NEW i \in ItemsOf(q)
                     PROVE  /\ FrameReplica[df[q][i]] = rd[q]
                            /\ via'[q][i] = "hit" =>
                                  i \in Full[q] /\ fill'[q][i] = "ok"
                                  /\ fkey[df[q][i]] = ItemKey(q, i) /\ q \in pins[df[q][i]]
                            /\ via'[q][i] # "hit" => owner[df[q][i]] = q
          OBVIOUS
        <4>1. via'[q][i] = way(i)
          BY <1>8, <1>4
        <4>2. way(i) = "hit" => via[q][i] = "hit" /\ fill'[q][i] = fill[q][i]
          BY <1>7, <1>6, <1>8, <1>4
        <4>3. way(i) # "hit" => via[q][i] # "hit"
          BY <1>7, <1>6
        <4> QED
          BY <4>1, <4>2, <4>3, <1>5, <1>1 DEF DecodeOf, Active
      <3>5. \A i \in ItemsOf(q) :
              /\ via'[q][i] \in {"push", "read"} => ps[q] = ds[q]
              /\ via'[q][i] \in {"pull_host", "pull_store"} => i \in Full[q]
              /\ via'[q][i] = "push" /\ fill'[q][i] = "wait" => pstate[q] = "computed"
        BY <1>7, <1>8, <1>4, <1>1
      <3>6. \A i \in ItemsOf(q) : \A j \in ItemsOf(q) : i # j => df[q][i] # df[q][j]
        BY <1>5, <1>1 DEF DecodeOf, Active
      <3>7. Active(q)' /\ phase'[q] = "handoff" /\ \A i : ItemKey(q, i)' = ItemKey(q, i)
        BY <1>8, <1>1 DEF Active, ItemKey
      <3>8. DA(q)'
        BY <3>1, <3>2, <3>3, <3>7, <1>1 DEF DA
      <3>9. DB(q)' /\ DC(q)'
        BY <3>1, <3>4, <3>6, <3>7, <1>1 DEF DB, DC
      <3>10. DD(q)' /\ DE(q)'
        BY <3>1, <3>5, <3>7, <1>1 DEF DD, DE
      <3> QED
        BY <2>2, <3>8, <3>9, <3>10, DecodeSplitNext
    <2> QED
      BY <2>1, <2>2
  <1>16. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t) /\ t.q # q /\ t.q \in Requests
        BY <1>11 DEF IndInv, CopyInv, CopyOk
      <3>2. \A i : ItemKey(t.q, i)' = ItemKey(t.q, i)
        BY <1>1 DEF ItemKey
      <3> QED
        BY <3>1, <3>2, <1>8, <1>1 DEF CopyOk, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      <3> SUFFICES ASSUME NEW x \in Requests, NEW i \in ItemsOf(x),
                          phase'[x] = "handoff", fill'[x][i] = "moving"
                   PROVE  \E t \in xfers : t.q = x /\ t.i = i
        BY <1>1
      <3>1. x # q
        BY <1>8, <1>6, <1>4
      <3> QED
        BY <3>1, <1>8 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, CopyInv
  <1>17. OwnInv'
    <2> SUFFICES ASSUME NEW f \in Frames, owner[f] # NONE
                 PROVE  \E i \in ItemsOf(owner[f]) :
                          \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
                          \/ HasPages(owner[f])' /\ Active(owner[f])' /\ df[owner[f]][i] = f
                             /\ via'[owner[f]][i] # "hit"
      BY <1>1 DEF OwnInv, IndInv
    <2>1. owner[f] \in Requests /\ \E i \in ItemsOf(owner[f]) :
            \/ pstate[owner[f]] = "computed" /\ i \in Unkeyed /\ pf[owner[f]][i] = f
            \/ HasPages(owner[f]) /\ Active(owner[f]) /\ df[owner[f]][i] = f /\ via[owner[f]][i] # "hit"
      BY DEF IndInv, OwnInv
    <2>2. CASE owner[f] = q
      <3>1. HasPages(q)' /\ Active(q)'
        <4>1. PICK i \in ItemsOf(q) : TRUE
          BY <1>5, <1>4 DEF DecodeOf, HasPages
        <4> QED
          BY <4>1, <1>6, <1>8, <1>4 DEF HasPages, Active, NONE
      <3>2. \A i \in ItemsOf(q) : via[q][i] # "hit" => via'[q][i] # "hit"
        BY <1>7, <1>6, <1>8, <1>4
      <3> QED
        BY <2>1, <2>2, <3>1, <3>2, <1>1
    <2>3. CASE owner[f] # q
      <3>1. HasPages(owner[f])' = HasPages(owner[f]) /\ Active(owner[f])' = Active(owner[f])
            /\ via'[owner[f]] = via[owner[f]]
        BY <2>3, <2>1, <1>8, <1>1 DEF HasPages, Active
      <3> QED
        BY <2>1, <3>1
    <2> QED
      BY <2>2, <2>3
  <1>18. LeaseInv'
    <2> SUFFICES ASSUME NEW f \in Frames, NEW x \in lease'[f]
                 PROVE  pstate[x] = "computed" /\ \E i \in ItemsOf(x) : pf[x][i] = f
      BY <1>1 DEF LeaseInv
    <2>1. CASE x \in lease[f]
      BY <2>1 DEF IndInv, LeaseInv
    <2>2. CASE x \notin lease[f]
      <3>1. x = q /\ f \in leased
        BY <2>2, <1>9
      <3> QED
        BY <3>1, <1>10, <1>22
    <2> QED
      BY <2>1, <2>2
  <1>19. MoveInv' /\ KeyInv' /\ Faithful'
    BY <1>1 DEF IndInv, MoveInv, KeyInv, Faithful, Hosted, Holds
  <1>20. Filled'
    <2> SUFFICES ASSUME NEW x \in Requests, Active(x)', NEW i \in ItemsOf(x), Delivered(x, i)'
                 PROVE  Holds(df[x][i], Want(x, i, ds[x]))
      BY <1>1 DEF Filled, Holds
    <2>1. Delivered(x, i) /\ Active(x)
      <3>1. CASE x = q
        BY <3>1, <1>8, <1>1, <1>4 DEF Delivered, Active
      <3>2. CASE x # q
        BY <3>2, <1>8 DEF Delivered, Active
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1 DEF IndInv, Filled
  <1>21. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers, t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease'[t.src], NEW j \in Ranks \ t.left
                 PROVE  content[t.dst][j] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][j])
      BY <1>1 DEF Resharded
    <2>1. t.q # q /\ t.src \in Frames
      BY <1>11 DEF IndInv, CopyInv, CopyOk, RouteInv, RouteOf
    <2>2. t.q \in lease'[t.src] => t.q \in lease[t.src]
      BY <2>1, <1>9
    <2> QED
      BY <2>2 DEF IndInv, Resharded
  <1> QED
    BY <1>12, <1>13, <1>14, <1>15, <1>16, <1>17, <1>18, <1>19, <1>20, <1>21 DEF IndInv

-----------------------------------------------------------------------------
(* Request q decodes: every item is in its decode's pages.                  *)
THEOREM StepDecode ==
  ASSUME IndInv, NEW q \in Requests, Decode(q)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ phase[q] = "handoff" /\ \A i \in ItemsOf(q) : Delivered(q, i) /\ \A t \in xfers : t.q # q
        /\ phase' = [phase EXCEPT ![q] = "decode"]
        /\ misread' = misread \cup
                      {[q |-> q, i |-> i, at |-> "decode"] :
                          i \in {j \in ItemsOf(q) : ~Holds(df[q][j], Want(q, j, ds[q]))}}
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves>>
    BY DEF Decode, device, tiers, known, env, flight
  <1>2. \A x \in Requests : x # q => phase'[x] = phase[x]
    BY <1>1
  <1>3. \A x \in Requests : Active(x)' = Active(x) /\ HasPages(x)' = HasPages(x)
    BY <1>1 DEF Active, HasPages
  <1>4. {j \in ItemsOf(q) : ~Holds(df[q][j], Want(q, j, ds[q]))} = {}
    BY <1>1 DEF IndInv, Filled, Active
  <1>5. TypeInv'
    BY <1>1 DEF Phases
  <1>6. RouteInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE RouteOf(x)'
      BY DEF RouteInv
    <2>1. RouteOf(x)
      BY DEF IndInv, RouteInv
    <2> QED
      BY <2>1, <1>1, <1>2 DEF RouteOf
  <1>7. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. CASE x # q
      BY <2>1, <2>2, <1>1, <1>2, DecodeKept
    <2>3. CASE x = q
      <3>1. DA(q) /\ DB(q) /\ DC(q) /\ DD(q) /\ DE(q)
        BY <2>1, <2>3, DecodeSplit
      <3>2. HasPages(q) /\ HasPages(q)' /\ Active(q)' /\ Active(q)
        BY <3>1, <1>1, <1>3 DEF DD, Active
      <3>3. \A i : ItemKey(q, i)' = ItemKey(q, i) /\ Delivered(q, i)' = Delivered(q, i)
        BY <1>1 DEF ItemKey, Delivered
      <3>4. DA(q)' /\ DB(q)' /\ DC(q)'
        BY <3>1, <3>2, <3>3, <1>1 DEF DA, DB, DC
      <3>5. DD(q)' /\ DE(q)'
        BY <3>1, <3>2, <3>3, <1>1 DEF DD, DE
      <3> QED
        BY <2>3, <3>4, <3>5, DecodeSplitNext
    <2> QED
      BY <2>2, <2>3
  <1>8. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      BY <1>1, <1>2 DEF IndInv, CopyInv, CopyOk, ItemKey, Lay
    <2>2. \A x \in Requests : \A i \in ItemsOf(x) :
            phase'[x] = "handoff" /\ fill'[x][i] = "moving" => \E t \in xfers' : t.q = x /\ t.i = i
      BY <1>1, <1>2 DEF IndInv, CopyInv
    <2> QED
      BY <2>1, <2>2, <1>1 DEF IndInv, CopyInv
  <1>9. OwnInv' /\ LeaseInv' /\ MoveInv' /\ KeyInv' /\ PrefillInv'
    BY <1>1, <1>3 DEF IndInv, OwnInv, LeaseInv, MoveInv, KeyInv, Hosted, Holds, PrefillInv, PrefillOf
  <1>10. Faithful'
    BY <1>1, <1>4 DEF IndInv, Faithful
  <1>11. Filled' /\ Resharded'
    BY <1>1, <1>3 DEF IndInv, Filled, Resharded, Holds, Delivered
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF IndInv

-----------------------------------------------------------------------------
(* A lease expires.                                                         *)
THEOREM StepExpire ==
  ASSUME IndInv, NEW q \in Requests, NEW g \in Frames, Expire(q, g)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ lease' = [lease EXCEPT ![g] = @ \ {q}]
        /\ UNCHANGED <<content, fkey, owner, pins, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF Expire, tiers, known, env, reqs, flight
  <1>2. \A f \in Frames : lease'[f] \subseteq lease[f]
    BY <1>1
  <1>3. TypeInv'
    BY <1>1
  <1>4. RouteInv' /\ PrefillInv' /\ DecodeInv' /\ CopyInv' /\ OwnInv'
    BY <1>1 DEF IndInv, RouteInv, RouteOf, PrefillInv, PrefillOf, DecodeInv, DecodeOf, CopyInv,
                CopyOk, OwnInv, Holds, HasPages, Active, ItemKey, Delivered, Lay
  <1>5. LeaseInv'
    BY <1>1, <1>2 DEF IndInv, LeaseInv
  <1>6. MoveInv' /\ KeyInv' /\ Faithful' /\ Filled'
    BY <1>1 DEF IndInv, MoveInv, KeyInv, Faithful, Filled, Hosted, Holds, Active, Delivered
  <1>7. Resharded'
    <2> SUFFICES ASSUME NEW t \in xfers, t.kind \in {"push", "read"},
                        t.kind = "push" \/ t.q \in lease'[t.src], NEW j \in Ranks \ t.left
                 PROVE  content[t.dst][j] = Slice(Want(t.q, t.i, ps[t.q]), Part[Lay(t.dst)][j])
      BY <1>1 DEF Resharded
    <2>1. t.src \in Frames => lease'[t.src] \subseteq lease[t.src]
      BY <1>2
    <2>2. t.kind = "read" => t.src \in Frames
      BY DEF IndInv, CopyInv, CopyOk, RouteInv, RouteOf
    <2> QED
      BY <2>1, <2>2 DEF IndInv, Resharded
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv
=============================================================================
