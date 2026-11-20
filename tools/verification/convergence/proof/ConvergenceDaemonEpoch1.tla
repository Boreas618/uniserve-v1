---------------------- MODULE ConvergenceDaemonEpoch1 -----------------------
(***************************************************************************)
(* Part 1 of epoch-mode daemon proofs: `EpochNoGenCmds`, `EpochEnv`,       *)
(* `EpochActiveInv`, finite host/epoch helpers, and claim-safety lemmas    *)
(* (`EpochRetireClaimSafe`, `EpochCommitClaimSafe`).                       *)
(***************************************************************************)
EXTENDS ConvergenceDaemonBase

USE Assumptions DEF Design

LEMMA EpochInfoProps ==
  /\ \A l \in Launches :
        /\ Info[l].kind \in {"node", "bystander", "target", "relaunch"}
        /\ Info[l].epoch \in DOMAIN Seed
        /\ Info[l].host \in Nat
        /\ Info[l].epoch \in Nat
  /\ \A l \in DOMAIN Relaunch :
        /\ Info[l].kind = "node"
        /\ Relaunch[l] \in Launches
        /\ Info[Relaunch[l]].kind = "relaunch"
        /\ Info[Relaunch[l]].host = Info[l].host
        /\ Info[Relaunch[l]].epoch = Info[l].epoch
  BY Assumptions DEF Sizes

EpochNoGenCmds(e) ==
    \A l \in Launches : \A j \in 1..Len(e.cmds[l]) :
        e.cmds[l][j].k \notin {"prepare", "switch", "commit", "rollback"}

EpochEnv(p, e) ==
    /\ EnvInv(e)
    /\ EpochNoGenCmds(e)
    /\ \A l \in Launches :
          e.eng[l].gst = "steady" /\ e.eng[l].gen = 1 /\ e.eng[l].next = 0 /\ e.eng[l].numbered = 1
    /\ \A l \in Launches :
          Info[l].kind = "relaunch" /\ e.eng[l].life # "absent" =>
             \E i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = l

(* Invariant of an active epoch update in flight (before Settle).          *)
EpochActiveInv(p, w, e) ==
    LET u == w.d.u
    IN /\ WorldShape(w)
       /\ EpochEnv(p, e)
       /\ w.d.active = TRUE /\ w.d.ended = << >> /\ w.d.trial \in BOOLEAN
       /\ u.form = "epoch" /\ u.te = p.te
       /\ (~Ended(u.phase) => u.retire = {})
       /\ u.bystanders = p.bystanders /\ u.launches = p.launches
       /\ u.relaunchDue \subseteq DOMAIN p.nodes
       /\ u.phase \in Phases /\ u.back \in BOOLEAN
       /\ ((~Ended(u.phase) /\ u.back) => u.phase = "switching")
       /\ IsSeq(u.nodes) /\ Len(u.nodes) = Len(p.nodes)
       /\ \A i \in DOMAIN p.nodes :
             /\ {"launch", "host", "head", "epoch", "scopes", "gen"} \subseteq DOMAIN u.nodes[i]
             /\ u.nodes[i].host = p.nodes[i].host
             /\ u.nodes[i].epoch = p.nodes[i].epoch
             /\ u.nodes[i].scopes = p.nodes[i].scopes
             /\ (u.nodes[i].launch = p.nodes[i].launch
                 \/ (p.nodes[i].launch \in DOMAIN Relaunch
                     /\ u.nodes[i].launch = Relaunch[p.nodes[i].launch]))
       /\ (~u.back =>
             /\ (\A i \in DOMAIN p.nodes : u.nodes[i].launch = p.nodes[i].launch)
             /\ (\A l \in Launches : Info[l].kind = "relaunch" => e.eng[l].life = "absent"))
       /\ IsSeq(u.targets) /\ Len(u.targets) = Len(p.launches)
       /\ \A j \in DOMAIN p.launches :
             /\ {"launch", "host", "head", "epoch", "scopes", "gen", "shares"} \subseteq DOMAIN u.targets[j]
             /\ u.targets[j].launch = p.launches[j].launch
             /\ u.targets[j].host = p.launches[j].host
             /\ u.targets[j].epoch = p.te
             /\ u.targets[j].scopes = p.launches[j].scopes
       /\ (u.phase = "preparing" =>
             \A l \in Launches : Info[l].kind = "target" =>
                e.eng[l].life \in {"absent", "starting", "parked", "stopped", "exited"}
                /\ \A j \in 1..Len(e.cmds[l]) : e.cmds[l][j].k # "promote")
       /\ (u.phase = "rolled_back" =>
             \A l \in Launches : Info[l].kind = "target" =>
                e.eng[l].life \in {"absent", "stopped", "exited"})

-----------------------------------------------------------------------------
(* Finite-set and claim-safety helpers for epoch mode.                     *)

LEMMA EpochNodeLaunchProps ==
  ASSUME NEW p, PlanOk(p), p.form = "epoch",
         NEW w, NEW e, EpochActiveInv(p, w, e)
  PROVE  LET u == w.d.u
         IN /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
            /\ DOMAIN u.targets = 1..Len(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches)
            /\ DOMAIN u.bystanders = 1..Len(p.bystanders) /\ DOMAIN p.bystanders = 1..Len(p.bystanders)
            /\ \A i \in 1..Len(u.nodes) :
                  /\ u.nodes[i].launch \in Launches
                  /\ u.nodes[i].host \in Nat /\ u.nodes[i].epoch \in Nat
                  /\ u.nodes[i].epoch \in DOMAIN Seed
                  /\ u.nodes[i].epoch # p.te
            /\ \A j \in 1..Len(u.targets) :
                  u.targets[j].launch \in Launches /\ u.targets[j].host \in Nat
            /\ \A k \in 1..Len(u.bystanders) :
                  u.bystanders[k].launch \in Launches /\ u.bystanders[k].host \in Nat
                  /\ u.bystanders[k].epoch \in Nat
  <1> DEFINE u == w.d.u
  <1>1. /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
        /\ Len(u.nodes) = Len(p.nodes)
        /\ DOMAIN u.targets = 1..Len(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches)
        /\ Len(u.targets) = Len(p.launches)
        /\ DOMAIN u.bystanders = 1..Len(p.bystanders) /\ DOMAIN p.bystanders = 1..Len(p.bystanders)
        /\ Len(u.bystanders) = Len(p.bystanders)
    BY IsSeqLen DEF EpochActiveInv, PlanOk
  <1>2. \A i \in 1..Len(p.nodes) :
          /\ u.nodes[i].launch \in Launches
          /\ u.nodes[i].host \in Nat /\ u.nodes[i].epoch \in Nat
          /\ u.nodes[i].epoch \in DOMAIN Seed /\ u.nodes[i].epoch # p.te
    <2> SUFFICES ASSUME NEW i \in 1..Len(p.nodes)
                 PROVE  /\ u.nodes[i].launch \in Launches
                        /\ u.nodes[i].host \in Nat /\ u.nodes[i].epoch \in Nat
                        /\ u.nodes[i].epoch \in DOMAIN Seed /\ u.nodes[i].epoch # p.te
      OBVIOUS
    <2>1. i \in DOMAIN p.nodes /\ p.nodes[i].launch \in Launches
          /\ Info[p.nodes[i].launch].kind = "node"
          /\ p.nodes[i].host = Info[p.nodes[i].launch].host
          /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch
          /\ Info[p.nodes[i].launch].epoch # p.te
      BY <1>1 DEF PlanOk
    <2>2. u.nodes[i].host = p.nodes[i].host /\ u.nodes[i].epoch = p.nodes[i].epoch
          /\ (u.nodes[i].launch = p.nodes[i].launch
              \/ (p.nodes[i].launch \in DOMAIN Relaunch
                  /\ u.nodes[i].launch = Relaunch[p.nodes[i].launch]))
      BY <2>1 DEF EpochActiveInv
    <2> QED
      BY <2>1, <2>2, EpochInfoProps
  <1>3. \A j \in 1..Len(p.launches) :
          u.targets[j].launch \in Launches /\ u.targets[j].host \in Nat
    <2> SUFFICES ASSUME NEW j \in 1..Len(p.launches)
                 PROVE  u.targets[j].launch \in Launches /\ u.targets[j].host \in Nat
      OBVIOUS
    <2>1. j \in DOMAIN p.launches /\ p.launches[j].launch \in Launches
          /\ p.launches[j].host = Info[p.launches[j].launch].host
      BY <1>1 DEF PlanOk
    <2>2. u.targets[j].launch = p.launches[j].launch /\ u.targets[j].host = p.launches[j].host
      BY <2>1 DEF EpochActiveInv
    <2> QED
      BY <2>1, <2>2, EpochInfoProps
  <1>4. \A k \in 1..Len(p.bystanders) :
          u.bystanders[k].launch \in Launches /\ u.bystanders[k].host \in Nat
          /\ u.bystanders[k].epoch \in Nat
    <2> SUFFICES ASSUME NEW k \in 1..Len(p.bystanders)
                 PROVE  u.bystanders[k].launch \in Launches /\ u.bystanders[k].host \in Nat
                        /\ u.bystanders[k].epoch \in Nat
      OBVIOUS
    <2>1a. u.bystanders = p.bystanders
      BY DEF EpochActiveInv
    <2>1b. k \in DOMAIN p.bystanders
           /\ p.bystanders[k].launch \in Launches
           /\ p.bystanders[k].host = Info[p.bystanders[k].launch].host
           /\ p.bystanders[k].epoch = Info[p.bystanders[k].launch].epoch
      BY <1>1 DEF PlanOk
    <2> QED
      BY <2>1a, <2>1b, EpochInfoProps
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

LEMMA ScopesOnNonEmpty ==
  ASSUME NEW s, IsSeq(s), NEW h,
         \E i \in 1..Len(s) : s[i].host = h /\ s[i].scopes # {}
  PROVE  ScopesOn(s, h) # {}
  <1>1. DOMAIN s = 1..Len(s)
    BY IsSeqLen
  <1>2. PICK i \in 1..Len(s) : s[i].host = h /\ s[i].scopes # {}
    OBVIOUS
  <1>3. PICK x \in s[i].scopes : TRUE
    BY <1>2
  <1>4. x \in ScopesOn(s, h)
    BY <1>1, <1>2, <1>3 DEF ScopesOn
  <1> QED
    BY <1>4

LEMMA EpochHostsFinite ==
  ASSUME NEW u, IsSeq(u.nodes), IsSeq(u.targets),
         \A i \in 1..Len(u.nodes) : u.nodes[i].host \in Nat,
         \A j \in 1..Len(u.targets) : u.targets[j].host \in Nat
  PROVE  IsFiniteSet(Hosts(u)) /\ Hosts(u) \subseteq Nat
  <1> DEFINE FH(x) == x.host
             H1 == {FH(u.nodes[i]) : i \in 1..Len(u.nodes)}
             H2 == {FH(u.targets[j]) : j \in 1..Len(u.targets)}
  <1>0. IsSeq(u.nodes) /\ IsSeq(u.targets) /\ DOMAIN u.nodes = 1..Len(u.nodes) /\ DOMAIN u.targets = 1..Len(u.targets)
    BY IsSeqLen
  <1>1. IsFiniteSet(H1)
    <2> HIDE DEF FH
    <2> QED
      BY ONLY <1>0, FiniteRange, IsaM("blast")
  <1>2. IsFiniteSet(H2)
    <2> HIDE DEF FH
    <2> QED
      BY ONLY <1>0, FiniteRange, IsaM("blast")
  <1>3. Hosts(u) = H1 \cup H2 /\ H1 \subseteq Nat /\ H2 \subseteq Nat
    BY <1>0 DEF Hosts, FH, H1, H2
  <1> QED
    BY <1>1, <1>2, <1>3, FS_Union

LEMMA EpochPrevFinite ==
  ASSUME NEW u, IsSeq(u.nodes),
         \A i \in 1..Len(u.nodes) : u.nodes[i].epoch \in Nat
  PROVE  IsFiniteSet(PreviousEpochs(u)) /\ PreviousEpochs(u) \subseteq Nat
  <1> DEFINE FE(x) == x.epoch
  <1>0. IsSeq(u.nodes) /\ DOMAIN u.nodes = 1..Len(u.nodes)
    BY IsSeqLen
  <1>1. IsFiniteSet({FE(u.nodes[i]) : i \in 1..Len(u.nodes)})
    <2> HIDE DEF FE
    <2> QED
      BY ONLY <1>0, FiniteRange, IsaM("blast")
  <1>2. PreviousEpochs(u) = {FE(u.nodes[i]) : i \in 1..Len(u.nodes)} /\ PreviousEpochs(u) \subseteq Nat
    BY <1>0 DEF PreviousEpochs, FE
  <1> QED
    BY <1>1, <1>2

LEMMA EpochRetireClaimSafe ==
  ASSUME NEW p, PlanOk(p), p.form = "epoch",
         NEW w, NEW e, EpochActiveInv(p, w, e),
         \A l \in Launches : Info[l].kind = "target" => e.eng[l].life \notin {"serving", "draining"}
  PROVE  LET u == w.d.u
         IN \A ep \in PreviousEpochs(u) : \A h \in Hosts(u) : \A l \in Launches :
               Info[l].host = h
               /\ Info[l].epoch \in ({p.te} \cup (IF ScopesOn(NodesOf(u, ep) \o BystandersOf(u, ep), h) = {} THEN {ep} ELSE {}))
               => e.eng[l].life \notin {"serving", "draining"}
  <1> DEFINE u == w.d.u
  <1> SUFFICES ASSUME NEW ep \in PreviousEpochs(u), NEW h \in Hosts(u), NEW l \in Launches,
                      Info[l].host = h,
                      Info[l].epoch \in ({p.te} \cup (IF ScopesOn(NodesOf(u, ep) \o BystandersOf(u, ep), h) = {} THEN {ep} ELSE {}))
               PROVE  e.eng[l].life \notin {"serving", "draining"}
    OBVIOUS
  <1>0a. /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
         /\ Len(u.nodes) = Len(p.nodes)
         /\ DOMAIN u.bystanders = 1..Len(p.bystanders) /\ DOMAIN p.bystanders = 1..Len(p.bystanders)
         /\ Len(u.bystanders) = Len(p.bystanders)
         /\ \A i \in 1..Len(u.nodes) : u.nodes[i].epoch # p.te
    BY EpochNodeLaunchProps DEF EpochActiveInv
  <1>0. PreviousEpochs(u) = {p.nodes[i].epoch : i \in DOMAIN p.nodes} /\ ep # p.te
    <2>1. \A i \in DOMAIN p.nodes : u.nodes[i].epoch = p.nodes[i].epoch
      BY DEF EpochActiveInv
    <2> QED
      BY <1>0a, <2>1 DEF PreviousEpochs
  <1>1. CASE Info[l].epoch = p.te
    <2>1. Info[l].kind = "target"
      BY <1>1, EpochInfoProps DEF PlanOk
    <2> QED
      BY <2>1
  <1>2. CASE Info[l].epoch # p.te
    <2>1. Info[l].epoch = ep /\ ScopesOn(NodesOf(u, ep) \o BystandersOf(u, ep), h) = {}
      BY <1>2
    <2> DEFINE PN(x) == x.epoch = ep
               PB(x) == x.epoch = ep
    <2>2. IsSeq(u.nodes) /\ IsSeq(u.bystanders)
      BY DEF EpochActiveInv, PlanOk
    <2>3. /\ IsSeq(NodesOf(u, ep))
          /\ (\A j \in 1..Len(u.nodes) : PN(u.nodes[j]) => \E k \in 1..Len(NodesOf(u, ep)) : NodesOf(u, ep)[k] = u.nodes[j])
      <3> HIDE DEF PN
      <3>1. /\ IsSeq(Filter(u.nodes, PN))
            /\ (\A i \in 1..Len(Filter(u.nodes, PN)) : \E j \in 1..Len(u.nodes) : Filter(u.nodes, PN)[i] = u.nodes[j] /\ PN(u.nodes[j]))
            /\ (\A j \in 1..Len(u.nodes) : PN(u.nodes[j]) => \E i \in 1..Len(Filter(u.nodes, PN)) : Filter(u.nodes, PN)[i] = u.nodes[j])
        BY ONLY <2>2, FilterProp, IsaM("blast")
      <3> QED
        BY <3>1 DEF NodesOf, PN
    <2>4. /\ IsSeq(BystandersOf(u, ep))
          /\ (\A j \in 1..Len(u.bystanders) : PB(u.bystanders[j]) => \E k \in 1..Len(BystandersOf(u, ep)) : BystandersOf(u, ep)[k] = u.bystanders[j])
      <3> HIDE DEF PB
      <3>1. /\ IsSeq(Filter(u.bystanders, PB))
            /\ (\A i \in 1..Len(Filter(u.bystanders, PB)) : \E j \in 1..Len(u.bystanders) : Filter(u.bystanders, PB)[i] = u.bystanders[j] /\ PB(u.bystanders[j]))
            /\ (\A j \in 1..Len(u.bystanders) : PB(u.bystanders[j]) => \E i \in 1..Len(Filter(u.bystanders, PB)) : Filter(u.bystanders, PB)[i] = u.bystanders[j])
        BY ONLY <2>2, FilterProp, IsaM("blast")
      <3> QED
        BY <3>1 DEF BystandersOf, PB
    <2> DEFINE both == NodesOf(u, ep) \o BystandersOf(u, ep)
    <2>5. IsSeq(both) /\ Len(both) = Len(NodesOf(u, ep)) + Len(BystandersOf(u, ep))
          /\ \A idx \in 1..Len(both) :
                both[idx] = IF idx <= Len(NodesOf(u, ep))
                            THEN NodesOf(u, ep)[idx]
                            ELSE BystandersOf(u, ep)[idx - Len(NodesOf(u, ep))]
      BY <2>3, <2>4, IsSeqConcat
    <2>6. CASE Info[l].kind = "target"
      BY <1>0, <2>1, <2>6 DEF PlanOk
    <2>7. CASE Info[l].kind \in {"node", "bystander"}
      <3>1. (\E i \in DOMAIN p.nodes : p.nodes[i].launch = l)
            \/ (\E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l)
        BY <1>0, <2>1, <2>7 DEF PlanOk
      <3>2. CASE \E i \in DOMAIN p.nodes : p.nodes[i].launch = l
        <4>1. PICK i \in DOMAIN p.nodes : p.nodes[i].launch = l
          BY <3>2
        <4>2. i \in 1..Len(u.nodes) /\ u.nodes[i].epoch = ep /\ u.nodes[i].host = h /\ u.nodes[i].scopes # {}
          <5>1. p.nodes[i].epoch = Info[l].epoch /\ p.nodes[i].host = Info[l].host /\ p.nodes[i].scopes # {}
            BY <4>1 DEF PlanOk
          <5>2. u.nodes[i].epoch = p.nodes[i].epoch /\ u.nodes[i].host = p.nodes[i].host /\ u.nodes[i].scopes = p.nodes[i].scopes
            BY <4>1 DEF EpochActiveInv
          <5> QED
            BY <1>0a, <2>1, <4>1, <5>1, <5>2
        <4>3. PICK k \in 1..Len(NodesOf(u, ep)) : NodesOf(u, ep)[k] = u.nodes[i]
          BY <2>3, <4>2 DEF PN
        <4>4. k \in 1..Len(both) /\ both[k] = u.nodes[i]
          BY <2>3, <2>4, <2>5, <4>3, IsSeqLen
        <4> QED
          BY <2>1, <2>5, <4>2, <4>4, ScopesOnNonEmpty
      <3>3. CASE \E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l
        <4>1. PICK i \in DOMAIN p.bystanders : p.bystanders[i].launch = l
          BY <3>3
        <4>2. i \in 1..Len(u.bystanders) /\ u.bystanders[i].epoch = ep /\ u.bystanders[i].host = h /\ u.bystanders[i].scopes # {}
          <5>1. p.bystanders[i].epoch = Info[l].epoch /\ p.bystanders[i].host = Info[l].host /\ p.bystanders[i].scopes # {}
            BY <4>1 DEF PlanOk
          <5>2. u.bystanders = p.bystanders
            BY DEF EpochActiveInv
          <5> QED
            BY <1>0a, <2>1, <4>1, <5>1, <5>2
        <4>3. PICK k \in 1..Len(BystandersOf(u, ep)) : BystandersOf(u, ep)[k] = u.bystanders[i]
          BY <2>4, <4>2 DEF PB
        <4>4. (Len(NodesOf(u, ep)) + k) \in 1..Len(both) /\ both[Len(NodesOf(u, ep)) + k] = u.bystanders[i]
          BY <2>3, <2>4, <2>5, <4>3, IsSeqLen
        <4> QED
          BY <2>1, <2>5, <4>2, <4>4, ScopesOnNonEmpty
      <3> QED
        BY <3>1, <3>2, <3>3
    <2>8. CASE Info[l].kind = "relaunch"
      <3>1. CASE e.eng[l].life = "absent"
        BY <3>1
      <3>2. CASE e.eng[l].life # "absent"
        <4>1. PICK i \in DOMAIN p.nodes : p.nodes[i].launch \in DOMAIN Relaunch /\ Relaunch[p.nodes[i].launch] = l
          BY <2>8, <3>2 DEF EpochActiveInv, EpochEnv
        <4>2. i \in 1..Len(u.nodes) /\ u.nodes[i].epoch = ep /\ u.nodes[i].host = h /\ u.nodes[i].scopes # {}
          <5>1. Info[p.nodes[i].launch].host = Info[l].host /\ Info[p.nodes[i].launch].epoch = Info[l].epoch
            BY <4>1, EpochInfoProps
          <5>2. p.nodes[i].host = Info[p.nodes[i].launch].host /\ p.nodes[i].epoch = Info[p.nodes[i].launch].epoch /\ p.nodes[i].scopes # {}
            BY <4>1 DEF PlanOk
          <5>3. u.nodes[i].host = p.nodes[i].host /\ u.nodes[i].epoch = p.nodes[i].epoch /\ u.nodes[i].scopes = p.nodes[i].scopes
            BY <4>1 DEF EpochActiveInv
          <5> QED
            BY <1>0a, <2>1, <4>1, <5>1, <5>2, <5>3
        <4>3. PICK k \in 1..Len(NodesOf(u, ep)) : NodesOf(u, ep)[k] = u.nodes[i]
          BY <2>3, <4>2 DEF PN
        <4>4. k \in 1..Len(both) /\ both[k] = u.nodes[i]
          BY <2>3, <2>4, <2>5, <4>3, IsSeqLen
        <4> QED
          BY <2>1, <2>5, <4>2, <4>4, ScopesOnNonEmpty
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>6, <2>7, <2>8, EpochInfoProps
  <1> QED
    BY <1>1, <1>2

LEMMA EpochCommitClaimSafe ==
  ASSUME NEW p, PlanOk(p), p.form = "epoch",
         NEW w, NEW e, EpochActiveInv(p, w, e), ~w.d.u.back,
         \A i \in 1..Len(w.d.u.nodes) : e.eng[w.d.u.nodes[i].launch].life \in {"absent", "stopped", "exited"}
  PROVE  LET u == w.d.u
             retired == {ep \in PreviousEpochs(u) : BystandersOf(u, ep) = << >>}
             shared == PreviousEpochs(u) \ retired
         IN /\ \A h \in Hosts(u) : \A l \in Launches :
                  Info[l].host = h /\ Info[l].epoch \in (retired \cup (IF ScopesOn(u.targets, h) = {} THEN {u.te} ELSE {}))
                  => e.eng[l].life \notin {"serving", "draining"}
            /\ \A ep \in shared : \A h \in Hosts(u) : \A l \in Launches :
                  Info[l].host = h /\ ScopesOn(BystandersOf(u, ep), h) = {} /\ Info[l].epoch = ep
                  => e.eng[l].life \notin {"serving", "draining"}
  <1> DEFINE u == w.d.u
             retired == {ep \in PreviousEpochs(u) : BystandersOf(u, ep) = << >>}
             shared == PreviousEpochs(u) \ retired
  <1>0a. /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes) /\ Len(u.nodes) = Len(p.nodes)
         /\ DOMAIN u.targets = 1..Len(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches) /\ Len(u.targets) = Len(p.launches)
         /\ DOMAIN u.bystanders = 1..Len(p.bystanders) /\ DOMAIN p.bystanders = 1..Len(p.bystanders) /\ Len(u.bystanders) = Len(p.bystanders)
         /\ \A i \in 1..Len(u.nodes) : u.nodes[i].epoch # p.te
    <2>1. /\ DOMAIN u.nodes = 1..Len(p.nodes) /\ DOMAIN p.nodes = 1..Len(p.nodes)
          /\ DOMAIN u.targets = 1..Len(p.launches) /\ DOMAIN p.launches = 1..Len(p.launches)
          /\ DOMAIN u.bystanders = 1..Len(p.bystanders) /\ DOMAIN p.bystanders = 1..Len(p.bystanders)
          /\ \A i \in 1..Len(u.nodes) : u.nodes[i].epoch # p.te
      BY EpochNodeLaunchProps
    <2>2. Len(u.nodes) = Len(p.nodes) /\ Len(u.targets) = Len(p.launches) /\ u.bystanders = p.bystanders
      BY DEF EpochActiveInv
    <2> QED
      BY <2>1, <2>2
  <1>0. /\ PreviousEpochs(u) = {p.nodes[i].epoch : i \in DOMAIN p.nodes}
        /\ p.te \notin PreviousEpochs(u)
        /\ (\A i \in 1..Len(p.nodes) : u.nodes[i].launch = p.nodes[i].launch)
        /\ (\A l \in Launches : Info[l].kind = "relaunch" => e.eng[l].life = "absent")
        /\ u.te = p.te /\ u.bystanders = p.bystanders /\ IsSeq(u.targets) /\ IsSeq(u.bystanders)
    <2>1. /\ (\A i \in DOMAIN p.nodes : u.nodes[i].epoch = p.nodes[i].epoch /\ u.nodes[i].launch = p.nodes[i].launch)
          /\ (\A l \in Launches : Info[l].kind = "relaunch" => e.eng[l].life = "absent")
          /\ u.te = p.te /\ u.bystanders = p.bystanders /\ IsSeq(u.targets)
      BY DEF EpochActiveInv
    <2>2. IsSeq(p.bystanders)
      BY DEF PlanOk
    <2>3. PreviousEpochs(u) = {p.nodes[i].epoch : i \in DOMAIN p.nodes} /\ p.te \notin PreviousEpochs(u)
      BY <1>0a, <2>1 DEF PreviousEpochs
    <2> QED
      BY <1>0a, <2>1, <2>2, <2>3
  <1>1. ASSUME NEW h \in Hosts(u), NEW l \in Launches, Info[l].host = h,
               Info[l].epoch \in (retired \cup (IF ScopesOn(u.targets, h) = {} THEN {u.te} ELSE {}))
        PROVE  e.eng[l].life \notin {"serving", "draining"}
    <2>1. CASE Info[l].epoch = p.te
      <3>1. Info[l].epoch \notin PreviousEpochs(u)
        BY <1>0, <2>1
      <3>2. ScopesOn(u.targets, h) = {}
        BY <1>0, <1>1, <2>1, <3>1
      <3>3. Info[l].kind = "target"
        BY <2>1, EpochInfoProps DEF PlanOk
      <3>4. PICK j \in DOMAIN p.launches : p.launches[j].launch = l
        BY <3>3 DEF PlanOk
      <3>5. j \in 1..Len(u.targets) /\ u.targets[j].host = h /\ u.targets[j].scopes # {}
        <4>1. p.launches[j].host = Info[l].host /\ p.launches[j].scopes # {}
          BY <3>4 DEF PlanOk
        <4>2. u.targets[j].host = p.launches[j].host /\ u.targets[j].scopes = p.launches[j].scopes
          BY <3>4 DEF EpochActiveInv
        <4> QED
          BY <1>0a, <1>1, <3>4, <4>1, <4>2
      <3> QED
        BY <1>0, <3>2, <3>5, ScopesOnNonEmpty
    <2>2. CASE Info[l].epoch # p.te
      <3> DEFINE ep == Info[l].epoch
      <3>1. ep \in retired /\ ep \in PreviousEpochs(u) /\ BystandersOf(u, ep) = << >>
        BY <1>0, <1>1, <2>2
      <3>2. CASE Info[l].kind = "target"
        <4>1. PICK j \in DOMAIN p.launches : p.launches[j].launch = l
          BY <3>2 DEF PlanOk
        <4>2. Info[l].epoch = p.te
          BY <4>1 DEF PlanOk
        <4> QED
          BY <2>2, <4>2
      <3>3. CASE Info[l].kind = "relaunch"
        <4>1. e.eng[l].life = "absent"
          BY <1>0, <3>3
        <4> QED
          BY <4>1
      <3>4. CASE Info[l].kind \in {"node", "bystander"}
        <4>1. (\E i \in DOMAIN p.nodes : p.nodes[i].launch = l)
              \/ (\E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l)
          BY <1>0, <3>1, <3>4 DEF PlanOk
        <4>2. CASE \E i \in DOMAIN p.nodes : p.nodes[i].launch = l
          <5>1. PICK i \in 1..Len(p.nodes) : p.nodes[i].launch = l
            BY <1>0a, <4>2
          <5>2. i \in 1..Len(u.nodes) /\ u.nodes[i].launch = l
            BY <1>0a, <1>0, <5>1
          <5> QED
            BY <5>2
        <4>3. CASE \E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l
          <5>1. PICK i \in 1..Len(p.bystanders) : p.bystanders[i].launch = l
            BY <1>0a, <4>3
          <5> DEFINE PB(x) == x.epoch = ep
          <5>2. IsSeq(u.bystanders) /\ i \in 1..Len(u.bystanders) /\ u.bystanders[i].epoch = ep
            <6>1. p.bystanders[i].epoch = Info[l].epoch
              BY <1>0a, <5>1 DEF PlanOk
            <6> QED
              BY <1>0a, <1>0, <5>1, <6>1
          <5>3. \E k \in 1..Len(BystandersOf(u, ep)) : BystandersOf(u, ep)[k] = u.bystanders[i]
            <6> HIDE DEF PB
            <6>1. /\ IsSeq(Filter(u.bystanders, PB))
                  /\ (\A idx \in 1..Len(Filter(u.bystanders, PB)) : \E j \in 1..Len(u.bystanders) : Filter(u.bystanders, PB)[idx] = u.bystanders[j] /\ PB(u.bystanders[j]))
                  /\ (\A j \in 1..Len(u.bystanders) : PB(u.bystanders[j]) => \E idx \in 1..Len(Filter(u.bystanders, PB)) : Filter(u.bystanders, PB)[idx] = u.bystanders[j])
              BY ONLY <5>2, FilterProp, IsaM("blast")
            <6>2. PB(u.bystanders[i])
              BY <5>2 DEF PB
            <6> QED
              BY <5>2, <6>1, <6>2 DEF BystandersOf, PB
          <5> QED
            BY <3>1, <5>3, IsSeqEmpty
        <4> QED
          BY <4>1, <4>2, <4>3
      <3> QED
        BY <3>2, <3>3, <3>4, EpochInfoProps
    <2> QED
      BY <2>1, <2>2
  <1>2. ASSUME NEW ep \in shared, NEW h \in Hosts(u), NEW l \in Launches,
               Info[l].host = h, ScopesOn(BystandersOf(u, ep), h) = {}, Info[l].epoch = ep
        PROVE  e.eng[l].life \notin {"serving", "draining"}
    <2>1. ep \in PreviousEpochs(u) /\ ep # p.te
      BY <1>0
    <2>2. CASE Info[l].kind = "target"
      <3>1. PICK j \in DOMAIN p.launches : p.launches[j].launch = l
        BY <2>2 DEF PlanOk
      <3>2. Info[l].epoch = p.te
        BY <3>1 DEF PlanOk
      <3> QED
        BY <1>2, <2>1, <3>2
    <2>3. CASE Info[l].kind = "relaunch"
      <3>1. e.eng[l].life = "absent"
        BY <1>0, <2>3
      <3> QED
        BY <3>1
    <2>4. CASE Info[l].kind \in {"node", "bystander"}
      <3>1. (\E i \in DOMAIN p.nodes : p.nodes[i].launch = l)
            \/ (\E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l)
        BY <1>0, <1>2, <2>1, <2>4 DEF PlanOk
      <3>2. CASE \E i \in DOMAIN p.nodes : p.nodes[i].launch = l
        <4>1. PICK i \in 1..Len(p.nodes) : p.nodes[i].launch = l
          BY <1>0a, <3>2
        <4>2. i \in 1..Len(u.nodes) /\ u.nodes[i].launch = l
          BY <1>0a, <1>0, <4>1
        <4> QED
          BY <4>2
      <3>3. CASE \E i \in DOMAIN p.bystanders : p.bystanders[i].launch = l
        <4>1. PICK i \in 1..Len(p.bystanders) : p.bystanders[i].launch = l
          BY <1>0a, <3>3
        <4> DEFINE PB(x) == x.epoch = ep
        <4>2. IsSeq(u.bystanders) /\ i \in 1..Len(u.bystanders) /\ u.bystanders[i].epoch = ep
              /\ u.bystanders[i].host = h /\ u.bystanders[i].scopes # {}
          <5>1. p.bystanders[i].epoch = Info[l].epoch /\ p.bystanders[i].host = Info[l].host /\ p.bystanders[i].scopes # {}
            BY <1>0a, <4>1 DEF PlanOk
          <5> QED
            BY <1>0a, <1>0, <1>2, <4>1, <5>1
        <4>3. IsSeq(BystandersOf(u, ep)) /\ \E k \in 1..Len(BystandersOf(u, ep)) : BystandersOf(u, ep)[k] = u.bystanders[i]
          <5> HIDE DEF PB
          <5>1. /\ IsSeq(Filter(u.bystanders, PB))
                /\ (\A idx \in 1..Len(Filter(u.bystanders, PB)) : \E j \in 1..Len(u.bystanders) : Filter(u.bystanders, PB)[idx] = u.bystanders[j] /\ PB(u.bystanders[j]))
                /\ (\A j \in 1..Len(u.bystanders) : PB(u.bystanders[j]) => \E idx \in 1..Len(Filter(u.bystanders, PB)) : Filter(u.bystanders, PB)[idx] = u.bystanders[j])
            BY ONLY <4>2, FilterProp, IsaM("blast")
          <5>2. PB(u.bystanders[i])
            BY <4>2 DEF PB
          <5> QED
            BY <4>2, <5>1, <5>2 DEF BystandersOf, PB
        <4> QED
          BY <1>2, <4>2, <4>3, ScopesOnNonEmpty
      <3> QED
        BY <3>1, <3>2, <3>3
    <2> QED
      BY <2>2, <2>3, <2>4, EpochInfoProps
  <1> QED
    BY <1>1, <1>2
=============================================================================
