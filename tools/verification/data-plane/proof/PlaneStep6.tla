------------------------------ MODULE PlaneStep6 ------------------------------
(***************************************************************************)
(* The inductive step of IndInv for the tiering moves (StartMove,          *)
(* FinishMove), eviction from each tier, the directory's reports and       *)
(* Mooncake's events, and the environment's role and epoch switches.       *)
(***************************************************************************)
EXTENDS PlaneProof

USE Assumptions DEF Design, Sizes

-----------------------------------------------------------------------------
(* A step that changes none of the variables IndInv reads but the moves:  *)
(* a move added that MoveInv states of moves.                              *)
LEMMA NewMove ==
  ASSUME IndInv, NEW m0,
         m0.held, m0.k \in Keys, m0.l \in Layouts,
         m0.from = "device" => m0.src \in Frames /\ m0.l = Lay(m0.src) /\ fkey[m0.src] = m0.k,
         m0.from = "host" => m0.src \in Slots /\ m0.l = SlotLayout[m0.src] /\ hkey[m0.src] = m0.k,
         m0.from \notin {"device", "host"} => m0.src = STORE,
         m0.to = "host" =>
            /\ m0.dst \in Slots /\ SlotLayout[m0.dst] = m0.l /\ hkey[m0.dst] = NoKey
            /\ Hosted(SlotNode[m0.dst], m0.k, m0.l) = {}
            /\ \A m \in moves : m.to = "host" =>
                  m.dst # m0.dst /\ ~(SlotNode[m.dst] = SlotNode[m0.dst] /\ m.k = m0.k /\ m.l = m0.l),
         m0.to # "host" => m0.dst = STORE,
         moves' = moves \cup {m0},
         UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>,
         UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, misread>>
  PROVE  IndInv'
  <1>1. MoveInv'
    <2>1. \A m \in moves' :
            /\ m.held
            /\ m.k \in Keys
            /\ m.l \in Layouts
            /\ m.from = "device" => m.src \in Frames /\ m.l = Lay(m.src) /\ fkey'[m.src] = m.k
            /\ m.from = "host" => m.src \in Slots /\ m.l = SlotLayout[m.src] /\ hkey'[m.src] = m.k
            /\ m.from \notin {"device", "host"} => m.src = STORE
            /\ m.to = "host" =>
                  /\ m.dst \in Slots
                  /\ SlotLayout[m.dst] = m.l
                  /\ hkey'[m.dst] = NoKey
                  /\ Hosted(SlotNode[m.dst], m.k, m.l)' = {}
            /\ m.to # "host" => m.dst = STORE
      BY DEF IndInv, MoveInv, Hosted
    <2>2. \A m1, m2 \in moves' :
            m1 # m2 /\ m1.to = "host" /\ m2.to = "host" =>
                /\ m1.dst # m2.dst
                /\ ~(SlotNode[m1.dst] = SlotNode[m2.dst] /\ m1.k = m2.k /\ m1.l = m2.l)
      BY DEF IndInv, MoveInv
    <2> QED
      BY <2>1, <2>2 DEF MoveInv
  <1>2. TypeInv' /\ RouteInv' /\ PrefillInv' /\ DecodeInv' /\ CopyInv' /\ OwnInv' /\ LeaseInv'
        /\ KeyInv' /\ Faithful' /\ Filled' /\ Resharded'
    BY TypeKept, RouteKept, PrefillKept, DecodeKeptAll, CopyKept, OwnKept, LeaseKept, KeyKept, RestKept
       DEF IndInv
  <1> QED
    BY <1>1, <1>2 DEF IndInv

THEOREM StepStartMove ==
  ASSUME IndInv, StartMove
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store, dir, seen>>
        /\ UNCHANGED <<role, seed, switches, phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, misread>>
    BY DEF StartMove, device, tiers, known, env, reqs
  (* A host page a move may write: free, no copy or move holds it, and its  *)
  (* node and layout hold the key nowhere and receive it from no other move. *)
  <1>2. ASSUME NEW n \in Nodes, NEW k \in Keys, NEW l \in Layouts, NEW h \in Receiving(n, l),
               Hosted(n, k, SlotLayout[h]) = {}, ~Arriving(n, k, SlotLayout[h])
        PROVE  /\ h \in Slots /\ SlotNode[h] = n /\ SlotLayout[h] = l /\ hkey[h] = NoKey
               /\ Hosted(SlotNode[h], k, l) = {}
               /\ \A m \in moves : m.to = "host" =>
                     m.dst # h /\ ~(SlotNode[m.dst] = SlotNode[h] /\ m.k = k /\ m.l = l)
    <2>1. h \in Slots /\ SlotNode[h] = n /\ SlotLayout[h] = l /\ hkey[h] = NoKey /\ h \notin Held
      BY DEF Receiving, FreeSlots, SlotsOf
    <2>2. \A m \in moves : m.dst # h
      BY <2>1 DEF Held
    <2>3. \A m \in moves : m.to = "host" => SlotLayout[m.dst] = m.l
      BY DEF IndInv, MoveInv
    <2> QED
      BY <2>1, <2>2, <2>3, <1>2 DEF Arriving
  <1>3. PICK k \in Keys :
          \/ \E n \in Nodes, tier \in {"device", "host"} :
               \E src \in Sources(n, tier, k) :
                  LET l == IF tier = "device" THEN Lay(src) ELSE SlotLayout[src]
                  IN \/ /\ tier = "device"
                        /\ \E h \in Receiving(n, l) :
                             /\ Hosted(n, k, SlotLayout[h]) = {}
                             /\ ~Arriving(n, k, SlotLayout[h])
                             /\ moves' = moves \cup
                                           {Move(src, tier, h, "host", k, l, "StaleAddress" \notin Hazards)}
                     \/ /\ store[k][l] = AbsentPage
                        /\ moves' = moves \cup
                                      {Move(src, tier, STORE, "store", k, l, "StaleAddress" \notin Hazards)}
          \/ \E l \in Layouts, n \in Nodes :
               /\ store[k][l] # AbsentPage
               /\ \E h \in Receiving(n, l) :
                    /\ Hosted(n, k, SlotLayout[h]) = {}
                    /\ ~Arriving(n, k, SlotLayout[h])
                    /\ moves' = moves \cup {Move(STORE, "store", h, "host", k, l, TRUE)}
    BY DEF StartMove
  <1>4. CASE \E n \in Nodes, tier \in {"device", "host"} :
               \E src \in Sources(n, tier, k) :
                  LET l == IF tier = "device" THEN Lay(src) ELSE SlotLayout[src]
                  IN \/ /\ tier = "device"
                        /\ \E h \in Receiving(n, l) :
                             /\ Hosted(n, k, SlotLayout[h]) = {}
                             /\ ~Arriving(n, k, SlotLayout[h])
                             /\ moves' = moves \cup
                                           {Move(src, tier, h, "host", k, l, "StaleAddress" \notin Hazards)}
                     \/ /\ store[k][l] = AbsentPage
                        /\ moves' = moves \cup
                                      {Move(src, tier, STORE, "store", k, l, "StaleAddress" \notin Hazards)}
    <2>0. PICK n \in Nodes, tier \in {"device", "host"} :
            \E src \in Sources(n, tier, k) :
              LET l == IF tier = "device" THEN Lay(src) ELSE SlotLayout[src]
              IN \/ /\ tier = "device"
                    /\ \E h \in Receiving(n, l) :
                         /\ Hosted(n, k, SlotLayout[h]) = {}
                         /\ ~Arriving(n, k, SlotLayout[h])
                         /\ moves' = moves \cup
                                       {Move(src, tier, h, "host", k, l, "StaleAddress" \notin Hazards)}
                 \/ /\ store[k][l] = AbsentPage
                    /\ moves' = moves \cup
                                  {Move(src, tier, STORE, "store", k, l, "StaleAddress" \notin Hazards)}
      BY <1>4
    <2>1. PICK src \in Sources(n, tier, k) :
            LET l == IF tier = "device" THEN Lay(src) ELSE SlotLayout[src]
            IN \/ /\ tier = "device"
                  /\ \E h \in Receiving(n, l) :
                       /\ Hosted(n, k, SlotLayout[h]) = {}
                       /\ ~Arriving(n, k, SlotLayout[h])
                       /\ moves' = moves \cup
                                     {Move(src, tier, h, "host", k, l, "StaleAddress" \notin Hazards)}
               \/ /\ store[k][l] = AbsentPage
                  /\ moves' = moves \cup
                                {Move(src, tier, STORE, "store", k, l, "StaleAddress" \notin Hazards)}
      BY <2>0
    <2> DEFINE l == IF tier = "device" THEN Lay(src) ELSE SlotLayout[src]
    <2>2. /\ tier = "device" => src \in Frames /\ fkey[src] = k /\ l = Lay(src)
          /\ tier = "host" => src \in Slots /\ hkey[src] = k /\ l = SlotLayout[src]
          /\ l \in Layouts
      BY DEF Sources, SlotsOf, Lay
    <2>3. CASE tier = "device" /\ \E h \in Receiving(n, l) :
                                    /\ Hosted(n, k, SlotLayout[h]) = {}
                                    /\ ~Arriving(n, k, SlotLayout[h])
                                    /\ moves' = moves \cup {Move(src, tier, h, "host", k, l, TRUE)}
      <3>1. PICK h \in Receiving(n, l) :
              /\ Hosted(n, k, SlotLayout[h]) = {}
              /\ ~Arriving(n, k, SlotLayout[h])
              /\ moves' = moves \cup {Move(src, tier, h, "host", k, l, TRUE)}
        BY <2>3
      <3>2. PICK m0 : m0 = Move(src, tier, h, "host", k, l, TRUE)
        OBVIOUS
      <3>3. /\ h \in Slots /\ SlotLayout[h] = l /\ hkey[h] = NoKey /\ Hosted(SlotNode[h], k, l) = {}
            /\ \A m \in moves : m.to = "host" =>
                  m.dst # h /\ ~(SlotNode[m.dst] = SlotNode[h] /\ m.k = k /\ m.l = l)
        BY <3>1, <2>2, <1>2
      <3> QED
        BY <3>1, <3>2, <3>3, <2>2, <2>3, <1>1, NewMove DEF Move
    <2>4. CASE store[k][l] = AbsentPage /\ moves' = moves \cup {Move(src, tier, STORE, "store", k, l, TRUE)}
      <3>1. PICK m0 : m0 = Move(src, tier, STORE, "store", k, l, TRUE)
        OBVIOUS
      <3> QED
        BY <3>1, <2>2, <2>4, <1>1, NewMove DEF Move
    <2> QED
      BY <2>1, <2>3, <2>4
  <1>5. CASE \E l \in Layouts, n \in Nodes :
               /\ store[k][l] # AbsentPage
               /\ \E h \in Receiving(n, l) :
                    /\ Hosted(n, k, SlotLayout[h]) = {}
                    /\ ~Arriving(n, k, SlotLayout[h])
                    /\ moves' = moves \cup {Move(STORE, "store", h, "host", k, l, TRUE)}
    <2>0. PICK l \in Layouts, n \in Nodes : \E h \in Receiving(n, l) :
            /\ Hosted(n, k, SlotLayout[h]) = {}
            /\ ~Arriving(n, k, SlotLayout[h])
            /\ moves' = moves \cup {Move(STORE, "store", h, "host", k, l, TRUE)}
      BY <1>5
    <2>1. PICK h \in Receiving(n, l) :
            /\ Hosted(n, k, SlotLayout[h]) = {}
            /\ ~Arriving(n, k, SlotLayout[h])
            /\ moves' = moves \cup {Move(STORE, "store", h, "host", k, l, TRUE)}
      BY <2>0
    <2>2. PICK m0 : m0 = Move(STORE, "store", h, "host", k, l, TRUE)
      OBVIOUS
    <2>3. /\ h \in Slots /\ SlotLayout[h] = l /\ hkey[h] = NoKey /\ Hosted(SlotNode[h], k, l) = {}
          /\ \A m \in moves : m.to = "host" =>
                m.dst # h /\ ~(SlotNode[m.dst] = SlotNode[h] /\ m.k = k /\ m.l = l)
      BY <2>1, <1>2
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1, NewMove DEF Move
  <1> QED
    BY <1>3, <1>4, <1>5

-----------------------------------------------------------------------------
THEOREM StepFinishMove ==
  ASSUME IndInv, NEW m \in moves, FinishMove(m)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1> DEFINE c == CASE m.from = "device" -> content[m.src]
                    [] m.from = "host" -> hcontent[m.src]
                    [] OTHER -> store[m.k][m.l]
  <1>1. /\ IF c = AbsentPage
           THEN UNCHANGED <<hkey, hcontent, store>>
           ELSE IF m.to = "host"
           THEN /\ hkey' = [hkey EXCEPT ![m.dst] = m.k]
                /\ hcontent' = [hcontent EXCEPT ![m.dst] = c]
                /\ store' = store
           ELSE /\ store' = [store EXCEPT ![m.k][m.l] = c]
                /\ UNCHANGED <<hkey, hcontent>>
        /\ moves' = moves \ {m}
        /\ UNCHANGED <<content, fkey, owner, pins, lease, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, nmoves, misread>>
    BY DEF FinishMove, device, known, env, reqs
  <1>2. /\ m.held /\ m.k \in Keys /\ m.l \in Layouts
        /\ m.from = "device" => m.src \in Frames /\ m.l = Lay(m.src) /\ fkey[m.src] = m.k
        /\ m.from = "host" => m.src \in Slots /\ m.l = SlotLayout[m.src] /\ hkey[m.src] = m.k
        /\ m.to = "host" =>
              /\ m.dst \in Slots /\ SlotLayout[m.dst] = m.l /\ hkey[m.dst] = NoKey
              /\ Hosted(SlotNode[m.dst], m.k, m.l) = {}
        /\ m.to # "host" => m.dst = STORE
        /\ \A m2 \in moves : m2 # m /\ m2.to = "host" /\ m.to = "host" =>
              m2.dst # m.dst /\ ~(SlotNode[m2.dst] = SlotNode[m.dst] /\ m2.k = m.k /\ m2.l = m.l)
    BY DEF IndInv, MoveInv
  (* What the move copies is the page its key names, in its layout.         *)
  <1>3. c # AbsentPage => c = PageOf(Page(m.k.s, m.k.p), m.l)
    <2>1. m.k # NoKey
      BY <1>2, NoKeyOut
    <2>2. CASE m.from = "device"
      BY <2>1, <2>2, <1>2 DEF IndInv, KeyInv, Holds
    <2>3. CASE m.from = "host"
      BY <2>1, <2>3, <1>2 DEF IndInv, KeyInv
    <2>4. CASE m.from \notin {"device", "host"}
      BY <2>4, <1>2 DEF IndInv, KeyInv
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>4. CASE c = AbsentPage
    <2>1. UNCHANGED <<hkey, hcontent, store>>
      BY <1>4, <1>1
    <2>2. MoveInv'
      <3>1. \A m2 \in moves' : m2 \in moves
        BY <1>1
      <3> QED
        BY <3>1, <2>1, <1>1 DEF IndInv, MoveInv, Hosted, SlotsOf
    <2>3. TypeInv' /\ RouteInv' /\ PrefillInv' /\ DecodeInv' /\ CopyInv' /\ OwnInv' /\ LeaseInv'
          /\ KeyInv' /\ Faithful' /\ Filled' /\ Resharded'
      BY <2>1, <1>1, TypeKept, RouteKept, PrefillKept, DecodeKeptAll, CopyKept, OwnKept, LeaseKept,
         KeyKept, RestKept DEF IndInv
    <2> QED
      BY <2>2, <2>3 DEF IndInv
  <1>5. CASE c # AbsentPage /\ m.to = "host"
    <2>1. /\ hkey' = [hkey EXCEPT ![m.dst] = m.k]
          /\ hcontent' = [hcontent EXCEPT ![m.dst] = c]
          /\ store' = store
      BY <1>5, <1>1
    <2>2. m.dst \in Slots /\ SlotLayout[m.dst] = m.l /\ hkey[m.dst] = NoKey
          /\ Hosted(SlotNode[m.dst], m.k, m.l) = {}
      BY <1>5, <1>2
    <2>3. \A h \in Slots : h # m.dst => hkey'[h] = hkey[h] /\ hcontent'[h] = hcontent[h]
      BY <2>1
    <2>4. hkey'[m.dst] = m.k /\ hcontent'[m.dst] = PageOf(Page(m.k.s, m.k.p), SlotLayout[m.dst])
      BY <2>1, <2>2, <1>3, <1>5
    (* Every page a copy or another move reads under a key is not the page   *)
    (* written, which held no key.                                           *)
    <2>5. \A t \in xfers : t.kind = "get" /\ t.src \in Slots => t.src # m.dst
      <3> SUFFICES ASSUME NEW t \in xfers, t.kind = "get", t.src \in Slots PROVE t.src # m.dst
        OBVIOUS
      <3>1. hkey[t.src] = t.k /\ t.k # NoKey
        BY GetKeyed DEF IndInv, CopyInv, CopyOk
      <3> QED
        BY <3>1, <2>2
    <2>6. \A m2 \in moves : m2.from = "host" => m2.src # m.dst
      BY <2>2, NoKeyOut DEF IndInv, MoveInv
    <2>7. TypeInv'
      <3>1. hkey' \in [Slots -> Keys \cup {NoKey}] /\ DOMAIN hcontent' = Slots
        BY <2>1, <2>2, <1>2
      <3> QED
        BY <3>1, <2>1, <1>1 DEF TypeInv
    <2>8. CopyInv'
      <3>1. \A t \in xfers : CopyOk(t)'
        <4> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
          OBVIOUS
        <4>1. CopyOk(t)
          BY DEF IndInv, CopyInv
        <4>2. t.kind = "get" /\ t.src \in Slots => hkey'[t.src] = hkey[t.src]
          BY <2>5, <2>3
        <4> QED
          BY <4>1, <4>2, <1>1 DEF CopyOk, ItemKey, Lay
      <3> QED
        BY <3>1, <1>1 DEF IndInv, CopyInv
    <2>9. MoveInv'
      <3>1. \A m2 \in moves' :
              /\ m2.held /\ m2.k \in Keys /\ m2.l \in Layouts
              /\ m2.from = "device" => m2.src \in Frames /\ m2.l = Lay(m2.src) /\ fkey[m2.src] = m2.k
              /\ m2.from = "host" => m2.src \in Slots /\ m2.l = SlotLayout[m2.src] /\ hkey'[m2.src] = m2.k
              /\ m2.from \notin {"device", "host"} => m2.src = STORE
              /\ m2.to = "host" =>
                    /\ m2.dst \in Slots /\ SlotLayout[m2.dst] = m2.l /\ hkey'[m2.dst] = NoKey
                    /\ Hosted(SlotNode[m2.dst], m2.k, m2.l)' = {}
              /\ m2.to # "host" => m2.dst = STORE
        <4> SUFFICES ASSUME NEW m2 \in moves, m2 # m
                     PROVE  /\ m2.held /\ m2.k \in Keys /\ m2.l \in Layouts
                            /\ m2.from = "device" => m2.src \in Frames /\ m2.l = Lay(m2.src)
                                                     /\ fkey[m2.src] = m2.k
                            /\ m2.from = "host" => m2.src \in Slots /\ m2.l = SlotLayout[m2.src]
                                                   /\ hkey'[m2.src] = m2.k
                            /\ m2.from \notin {"device", "host"} => m2.src = STORE
                            /\ m2.to = "host" =>
                                  /\ m2.dst \in Slots /\ SlotLayout[m2.dst] = m2.l /\ hkey'[m2.dst] = NoKey
                                  /\ Hosted(SlotNode[m2.dst], m2.k, m2.l)' = {}
                            /\ m2.to # "host" => m2.dst = STORE
          BY <1>1
        <4>1. /\ m2.held /\ m2.k \in Keys /\ m2.l \in Layouts
              /\ m2.from = "device" => m2.src \in Frames /\ m2.l = Lay(m2.src) /\ fkey[m2.src] = m2.k
              /\ m2.from = "host" => m2.src \in Slots /\ m2.l = SlotLayout[m2.src] /\ hkey[m2.src] = m2.k
              /\ m2.from \notin {"device", "host"} => m2.src = STORE
              /\ m2.to = "host" =>
                    /\ m2.dst \in Slots /\ SlotLayout[m2.dst] = m2.l /\ hkey[m2.dst] = NoKey
                    /\ Hosted(SlotNode[m2.dst], m2.k, m2.l) = {}
              /\ m2.to # "host" => m2.dst = STORE
          BY DEF IndInv, MoveInv
        <4>2. m2.from = "host" => hkey'[m2.src] = hkey[m2.src]
          BY <4>1, <2>6, <2>3
        <4>3. m2.to = "host" =>
                /\ hkey'[m2.dst] = NoKey
                /\ Hosted(SlotNode[m2.dst], m2.k, m2.l)' = {}
          <5> SUFFICES ASSUME m2.to = "host"
                       PROVE  /\ hkey'[m2.dst] = NoKey
                              /\ Hosted(SlotNode[m2.dst], m2.k, m2.l)' = {}
            OBVIOUS
          <5>1. m2.dst # m.dst /\ ~(SlotNode[m2.dst] = SlotNode[m.dst] /\ m2.k = m.k /\ m2.l = m.l)
            BY <1>2, <1>5
          <5>2. \A h \in Slots : hkey'[h] = m2.k /\ SlotLayout[h] = m2.l /\ SlotNode[h] = SlotNode[m2.dst]
                                 => hkey[h] = m2.k
            BY <5>1, <2>3, <2>4, <2>2
          <5> QED
            BY <5>1, <5>2, <4>1, <2>3 DEF Hosted, SlotsOf
        <4> QED
          BY <4>1, <4>2, <4>3
      <3>2. \A m1, m3 \in moves' :
              m1 # m3 /\ m1.to = "host" /\ m3.to = "host" =>
                  /\ m1.dst # m3.dst
                  /\ ~(SlotNode[m1.dst] = SlotNode[m3.dst] /\ m1.k = m3.k /\ m1.l = m3.l)
        BY <1>1 DEF IndInv, MoveInv
      <3> QED
        BY <3>1, <3>2, <1>1 DEF MoveInv
    <2>10. KeyInv'
      <3>1. \A h \in Slots : hkey'[h] # NoKey =>
               hcontent'[h] = PageOf(Page(hkey'[h].s, hkey'[h].p), SlotLayout[h])
        BY <2>3, <2>4 DEF IndInv, KeyInv
      <3>2. \A h, g \in Slots :
              h # g /\ SlotNode[h] = SlotNode[g] /\ SlotLayout[h] = SlotLayout[g] /\ hkey'[h] = hkey'[g]
                => hkey'[h] = NoKey
        <4> SUFFICES ASSUME NEW h \in Slots, NEW g \in Slots, h # g, SlotNode[h] = SlotNode[g],
                            SlotLayout[h] = SlotLayout[g], hkey'[h] = hkey'[g], hkey'[h] # NoKey
                     PROVE  FALSE
          OBVIOUS
        <4>1. CASE h = m.dst
          <5>1. hkey[g] = m.k /\ g \in Hosted(SlotNode[m.dst], m.k, m.l)
            BY <4>1, <2>3, <2>4, <2>2 DEF Hosted, SlotsOf
          <5> QED
            BY <5>1, <2>2
        <4>2. CASE g = m.dst
          <5>1. hkey[h] = m.k /\ h \in Hosted(SlotNode[m.dst], m.k, m.l)
            BY <4>2, <2>3, <2>4, <2>2 DEF Hosted, SlotsOf
          <5> QED
            BY <5>1, <2>2
        <4>3. CASE h # m.dst /\ g # m.dst
          BY <4>3, <2>3 DEF IndInv, KeyInv
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>1, <3>2, <2>1, <1>1 DEF IndInv, KeyInv, Holds
    <2>11. RouteInv' /\ PrefillInv' /\ DecodeInv' /\ OwnInv' /\ LeaseInv'
           /\ Faithful' /\ Filled' /\ Resharded'
      BY <1>1, RouteKept, PrefillKept, DecodeKeptAll, OwnKept, LeaseKept, RestKept DEF IndInv
    <2> QED
      BY <2>7, <2>8, <2>9, <2>10, <2>11 DEF IndInv
  <1>6. CASE c # AbsentPage /\ m.to # "host"
    <2>1. store' = [store EXCEPT ![m.k][m.l] = c] /\ UNCHANGED <<hkey, hcontent>>
      BY <1>6, <1>1
    <2>2. \A k \in Keys, l \in Layouts : store'[k][l] # AbsentPage => store'[k][l] = PageOf(Page(k.s, k.p), l)
      BY <2>1, <1>2, <1>3, <1>6 DEF IndInv, KeyInv
    <2>3. DOMAIN store' = Keys /\ \A k \in Keys : DOMAIN store'[k] = Layouts
      BY <2>1, <1>2
    <2>4. MoveInv'
      <3>1. \A m2 \in moves' : m2 \in moves
        BY <1>1
      <3> QED
        BY <3>1, <2>1, <1>1 DEF IndInv, MoveInv, Hosted
    <2>5. TypeInv'
      BY <2>1, <2>3, <1>1 DEF IndInv, TypeInv
    <2>6. KeyInv'
      BY <2>1, <2>2, <1>1 DEF IndInv, KeyInv, Holds
    <2>7. RouteInv' /\ PrefillInv' /\ DecodeInv' /\ CopyInv' /\ OwnInv' /\ LeaseInv'
          /\ Faithful' /\ Filled' /\ Resharded'
      BY <2>1, <1>1, RouteKept, PrefillKept, DecodeKeptAll, CopyKept, OwnKept, LeaseKept, RestKept DEF IndInv
    <2> QED
      BY <2>4, <2>5, <2>6, <2>7 DEF IndInv
  <1> QED
    BY <1>4, <1>5, <1>6

-----------------------------------------------------------------------------
THEOREM StepEvictFrame ==
  ASSUME IndInv, NEW f \in Frames, EvictFrame(f)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ fkey[f] # NoKey /\ pins[f] = {} /\ lease[f] = {} /\ f \notin Held
        /\ fkey' = [fkey EXCEPT ![f] = NoKey]
        /\ UNCHANGED <<content, owner, pins, lease, hkey, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF EvictFrame, Unleased, tiers, known, env, reqs, flight
  <1>2. \A g \in Frames : g # f => fkey'[g] = fkey[g]
    BY <1>1
  <1>3. /\ \A x \in Requests : pstate[x] = "computed" => \A i \in Full[x] : pf[x][i] # f
        /\ \A x \in Requests : Active(x) =>
              \A i \in ItemsOf(x) : df[x][i] # NONE /\ via[x][i] = "hit" => df[x][i] # f
        /\ \A m \in moves : m.from = "device" => m.src # f
    <2>1. \A x \in Requests : pstate[x] = "computed" => \A i \in Full[x] : pf[x][i] # f
      BY <1>1 DEF IndInv, PrefillInv, PrefillOf, ItemsOf
    <2>2. \A x \in Requests : Active(x) =>
              \A i \in ItemsOf(x) : df[x][i] # NONE /\ via[x][i] = "hit" => df[x][i] # f
      BY <1>1 DEF IndInv, DecodeInv, DecodeOf
    <2>3. \A m \in moves : m.from = "device" => m.src # f
      BY <1>1 DEF Held, IndInv, MoveInv
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>4. TypeInv'
    BY <1>1
  <1>5. PrefillInv'
    <2> SUFFICES ASSUME NEW x \in Requests, pstate[x] = "computed", NEW i \in ItemsOf(x)
                 PROVE  PrefillOf(x, i)'
      BY <1>1 DEF PrefillInv
    <2>1. PrefillOf(x, i)
      BY DEF IndInv, PrefillInv
    <2>2. i \in Full[x] => pf[x][i] # f
      BY <1>3
    <2> QED
      BY <2>1, <2>2, <1>1, <1>2 DEF PrefillOf, Holds
  <1>6. DecodeInv'
    <2> SUFFICES ASSUME NEW x \in Requests PROVE DecodeOf(x)'
      BY DEF DecodeInv
    <2>1. DecodeOf(x)
      BY DEF IndInv, DecodeInv
    <2>2. Active(x) => \A i \in ItemsOf(x) : df[x][i] # NONE => fkey'[df[x][i]] = fkey[df[x][i]]
      <3> SUFFICES ASSUME Active(x), NEW i \in ItemsOf(x), df[x][i] # NONE
                   PROVE  fkey'[df[x][i]] = fkey[df[x][i]]
        OBVIOUS
      <3>1. df[x][i] \in Frames
        BY <2>1 DEF DecodeOf
      <3>2. via[x][i] = "hit" => df[x][i] # f
        BY <1>3
      <3>3. via[x][i] # "hit" => owner[df[x][i]] = x /\ fkey[df[x][i]] = NoKey
        BY <2>1, <3>1 DEF DecodeOf, IndInv, KeyInv, NONE
      <3> QED
        BY <3>1, <3>2, <3>3, <1>1, <1>2
    <2> QED
      BY <2>1, <2>2, <1>1, DecodeKept
  <1>7. MoveInv'
    BY <1>1, <1>2, <1>3 DEF IndInv, MoveInv, Hosted
  <1>8. KeyInv'
    <2>1. \A g \in Frames : fkey'[g] # NoKey => fkey'[g] = fkey[g]
      BY <1>1, <1>2
    <2>2. \A g \in Frames : pins'[g] # {} => fkey'[g] # NoKey
      BY <1>1, <1>2 DEF IndInv, KeyInv
    <2>3. \A g, h \in Frames :
            g # h /\ FrameReplica[g] = FrameReplica[h] /\ fkey'[g] = fkey'[h] => fkey'[g] = NoKey
      BY <2>1 DEF IndInv, KeyInv
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1 DEF IndInv, KeyInv, Holds
  <1>9. RouteInv' /\ CopyInv' /\ OwnInv' /\ LeaseInv' /\ Faithful' /\ Filled' /\ Resharded'
    BY <1>1 DEF IndInv, RouteInv, RouteOf, CopyInv, CopyOk, OwnInv, LeaseInv, Faithful, Filled, Resharded,
                Holds, Active, ReservedPages, ItemKey, Delivered, Lay
  <1> QED
    BY <1>4, <1>5, <1>6, <1>7, <1>8, <1>9 DEF IndInv

THEOREM StepEvictSlot ==
  ASSUME IndInv, NEW h \in Slots, EvictSlot(h)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ hkey[h] # NoKey /\ h \notin Held
        /\ hkey' = [hkey EXCEPT ![h] = NoKey]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hcontent, store, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF EvictSlot, device, known, env, reqs, flight
  <1>2. /\ \A g \in Slots : g # h => hkey'[g] = hkey[g]
        /\ \A t \in xfers : t.held => t.src # h
        /\ \A m \in moves : m.held => m.src # h
    BY <1>1 DEF Held
  <1>3. TypeInv'
    BY <1>1
  <1>4. CopyInv'
    <2>1. \A t \in xfers : CopyOk(t)'
      <3> SUFFICES ASSUME NEW t \in xfers PROVE CopyOk(t)'
        OBVIOUS
      <3>1. CopyOk(t)
        BY DEF IndInv, CopyInv
      <3>2. t.kind = "get" /\ t.src \in Slots => hkey'[t.src] = hkey[t.src]
        BY <3>1, <1>2 DEF CopyOk
      <3> QED
        BY <3>1, <3>2, <1>1 DEF CopyOk, ItemKey, Lay
    <2> QED
      BY <2>1, <1>1 DEF IndInv, CopyInv
  <1>5. MoveInv'
    <2>1. \A m \in moves : m.from = "host" => hkey'[m.src] = hkey[m.src]
      BY <1>2 DEF IndInv, MoveInv
    <2>2. \A m \in moves : m.to = "host" => m.dst # h
      BY <1>1 DEF Held
    <2>3. \A n, l : \A k \in Keys : Hosted(n, k, l)' \subseteq Hosted(n, k, l)
      BY <1>1, <1>2, NoKeyOut DEF Hosted, SlotsOf
    <2> QED
      BY <2>1, <2>2, <2>3, <1>1, <1>2 DEF IndInv, MoveInv
  <1>6. KeyInv'
    BY <1>1, <1>2 DEF IndInv, KeyInv, Holds
  <1>7. RouteInv' /\ PrefillInv' /\ DecodeInv' /\ OwnInv' /\ LeaseInv' /\ Faithful' /\ Filled' /\ Resharded'
    BY <1>1 DEF IndInv, RouteInv, RouteOf, PrefillInv, PrefillOf, DecodeInv, DecodeOf, OwnInv, LeaseInv,
                Faithful, Filled, Resharded, Holds, Active, ReservedPages, ItemKey, Delivered, Lay
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

THEOREM StepEvictStore ==
  ASSUME IndInv, NEW k \in Keys, NEW l \in Layouts, EvictStore(k, l)
  PROVE  IndInv'
  <1>0. TypeInv
    BY DEF IndInv
  <1> USE <1>0 DEF TypeInv
  <1>1. /\ store' = [store EXCEPT ![k][l] = AbsentPage]
        /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, dir, seen, role, seed, switches>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, nmoves, misread>>
    BY DEF EvictStore, device, known, env, reqs, flight
  <1>2. \A k2 \in Keys, l2 \in Layouts : store'[k2][l2] # AbsentPage => store'[k2][l2] = store[k2][l2]
    BY <1>1
  <1>3. DOMAIN store' = Keys /\ \A k2 \in Keys : DOMAIN store'[k2] = Layouts
    BY <1>1
  <1> QED
    BY <1>1, <1>2, <1>3 DEF IndInv, TypeInv, RouteInv, RouteOf, PrefillInv, PrefillOf, DecodeInv, DecodeOf,
                         CopyInv, CopyOk, OwnInv, LeaseInv, MoveInv, KeyInv, Faithful, Filled, Resharded,
                         Holds, Active, ReservedPages, ItemKey, Delivered, Lay, Hosted

-----------------------------------------------------------------------------
(* The directory, Mooncake's events and the environment change nothing     *)
(* IndInv reads but a role or a serving epoch's seed.                       *)
LEMMA Untouched ==
  ASSUME IndInv,
         UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store>>,
         UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, misread>>,
         seed' \in [Replicas -> Seeds]
  PROVE  IndInv'
  BY DEF IndInv, TypeInv, RouteInv, RouteOf, PrefillInv, PrefillOf, DecodeInv, DecodeOf, CopyInv, CopyOk,
         OwnInv, LeaseInv, MoveInv, KeyInv, Faithful, Filled, Resharded, Holds, Active, ReservedPages, ItemKey,
         Delivered, Lay, Hosted

THEOREM StepKnown ==
  ASSUME IndInv, \/ \E r \in Replicas : Report(r) \/ Restart(r)
                 \/ Events
  PROVE  IndInv'
  <1>1. /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, misread>>
        /\ seed' = seed
    BY DEF Report, Restart, Events, device, tiers, env, reqs, flight
  <1> QED
    BY <1>1, Untouched DEF IndInv, TypeInv

THEOREM StepEnvironment ==
  ASSUME IndInv, Environment
  PROVE  IndInv'
  <1>1. /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store>>
        /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, misread>>
        /\ seed' \in [Replicas -> Seeds]
    <2>1. CASE \E r \in Replicas, x \in Roles : RoleSwitch(r, x)
      BY <2>1 DEF RoleSwitch, device, tiers, known, reqs, flight, IndInv, TypeInv
    <2>2. CASE \E r \in Replicas, s \in Seeds : EpochSwitch(r, s)
      <3>1. PICK r \in Replicas, s \in Seeds : EpochSwitch(r, s)
        BY <2>2
      <3>2. seed' = [seed EXCEPT ![r] = s] /\ seed \in [Replicas -> Seeds]
        BY <3>1 DEF EpochSwitch, IndInv, TypeInv
      <3>3. seed' \in [Replicas -> Seeds]
        BY <3>2
      <3>4. /\ UNCHANGED <<content, fkey, owner, pins, lease, hkey, hcontent, store>>
            /\ UNCHANGED <<phase, rp, rd, ps, ds, pstate, pf, df, via, fill, xfers, moves, misread>>
        BY <3>1 DEF EpochSwitch, device, tiers, reqs, flight
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>1, <2>2 DEF Environment
  <1> QED
    BY <1>1, Untouched
=============================================================================
