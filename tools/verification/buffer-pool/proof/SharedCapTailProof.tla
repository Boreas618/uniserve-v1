-------------------------- MODULE SharedCapTailProof -------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `SharedCapTail` under `Design`          *)
(* (`Hazards = {}`):                                                       *)
(*     Spec => []Safety                                                    *)
(* proving `ActiveWriterCapExact` and `TailReclaimSafe` for arbitrary      *)
(* finite `Sessions`, `Epoch`, `MaxUnits >= 2`, and `MaxOwners >= 1`.      *)
(***************************************************************************)
EXTENDS SharedCapTail, TLAPS, NaturalsInduction

Design == Hazards = {}

Sizes ==
    /\ IsFiniteSet(Sessions)
    /\ Successor \in Sessions
    /\ Epoch \in [Sessions -> Nat]
    /\ MaxUnits \in Nat /\ MaxUnits >= 2
    /\ MaxOwners \in Nat /\ MaxOwners >= 1

ASSUME CapTailAssumptions == Design /\ Sizes

IndInv == TypeOK /\ Safety

LEMMA Min2Props ==
  ASSUME NEW a \in Nat, NEW b \in Nat
  PROVE  /\ Min2(a, b) \in Nat
         /\ Min2(a, b) <= a
         /\ Min2(a, b) <= b
  BY DEF Min2

LEMMA Max2Props ==
  ASSUME NEW a \in Nat, NEW b \in Nat
  PROVE  /\ Max2(a, b) \in Nat
         /\ a <= Max2(a, b)
         /\ b <= Max2(a, b)
  BY DEF Max2

LEMMA NatSubsetMin ==
  ASSUME NEW S, S # {}, S \subseteq Nat
  PROVE  \E m \in S : \A x \in S : m <= x
  <1> DEFINE P(n) == (\E k \in S : k <= n) => (\E m \in S : \A x \in S : m <= x)
  <1>1. P(0)
    <2> SUFFICES ASSUME \E k \in S : k <= 0 PROVE \E m \in S : \A x \in S : m <= x BY DEF P
    <2>1. PICK k \in S : k <= 0 OBVIOUS
    <2>2. k = 0 /\ \A x \in S : 0 <= x BY <2>1, S \subseteq Nat
    <2> QED BY <2>1, <2>2
  <1>2. \A n \in Nat : P(n) => P(n + 1)
    <2> SUFFICES ASSUME NEW n \in Nat, P(n), \E k \in S : k <= n + 1
                 PROVE  \E m \in S : \A x \in S : m <= x
      BY DEF P
    <2>1. CASE \E j \in S : j <= n
      BY <2>1, P(n) DEF P
    <2>2. CASE ~(\E j \in S : j <= n)
      <3>1. PICK k \in S : k <= n + 1 OBVIOUS
      <3>2. k \in Nat /\ ~(k <= n) BY <3>1, <2>2, S \subseteq Nat
      <3>3. k = n + 1 BY <3>1, <3>2
      <3>4. \A x \in S : k <= x BY <2>2, <3>3, S \subseteq Nat
      <3> QED BY <3>1, <3>4
    <2> QED BY <2>1, <2>2
  <1>3. HIDE DEF P
  <1>4. \A n \in Nat : P(n) BY <1>1, <1>2, NatInduction, Isa
  <1>5. PICK k \in S : TRUE BY S # {}
  <1>6. k \in Nat /\ k <= k BY <1>5, S \subseteq Nat
  <1> QED BY <1>4, <1>5, <1>6 DEF P

LEMMA ActivePeerCapProps ==
  ASSUME TypeOK, NEW s \in open
  PROVE  /\ ActivePeerCap(s) \in 0..MaxUnits
         /\ \A p \in open : TrueActiveWriter(s, p) => ActivePeerCap(s) <= mapped[p]
  <1> DEFINE peers == {p \in open : ImplActiveWriter(s, p)}
             caps  == {MaxUnits} \cup {mapped[p] : p \in peers}
  <1>1. caps # {} /\ caps \subseteq 0..MaxUnits /\ caps \subseteq Nat
    <2>1. MaxUnits \in 0..MaxUnits /\ MaxUnits \in Nat BY CapTailAssumptions DEF Sizes
    <2>2. \A p \in peers : mapped[p] \in 0..MaxUnits /\ mapped[p] \in Nat
      BY TypeOK, CapTailAssumptions DEF TypeOK, Sizes
    <2> QED BY <2>1, <2>2
  <1>2. \E m \in caps : \A x \in caps : m <= x
    BY <1>1, NatSubsetMin
  <1>3. ActivePeerCap(s) \in caps /\ \A x \in caps : ActivePeerCap(s) <= x
    BY <1>2 DEF ActivePeerCap
  <1>4. ActivePeerCap(s) \in 0..MaxUnits BY <1>1, <1>3
  <1>5. \A p \in open : TrueActiveWriter(s, p) => ActivePeerCap(s) <= mapped[p]
    <2> SUFFICES ASSUME NEW p \in open, TrueActiveWriter(s, p) PROVE ActivePeerCap(s) <= mapped[p] OBVIOUS
    <2>0. ~On("AdmittingIdlePeerUncapped") BY CapTailAssumptions DEF Design, On
    <2>1. ImplActiveWriter(s, p) BY <2>0, TrueActiveWriter(s, p) DEF TrueActiveWriter, ImplActiveWriter, Passive
    <2>2. mapped[p] \in caps BY <2>1
    <2> QED BY <1>3, <2>2
  <1> QED BY <1>4, <1>5

LEMMA InitInv == Init => IndInv
  BY CapTailAssumptions DEF Init, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes

LEMMA ResizeStep ==
  ASSUME IndInv, NEW s \in Sessions, NEW target \in 1..MaxUnits, Resize(s, target)
  PROVE  IndInv'
  <1>1. s \in open /\ target \in 1..MaxUnits /\ target \in Nat /\ MaxUnits \in Nat
    BY CapTailAssumptions, Resize(s, target) DEF Resize, Sizes
  <1>2. ~On("UncappedSharedResizePastPeerMapped")
    BY CapTailAssumptions DEF Design, On
  <1>3. ActivePeerCap(s) \in 0..MaxUnits
        /\ \A p \in open : TrueActiveWriter(s, p) => ActivePeerCap(s) <= mapped[p]
    BY IndInv, <1>1, ActivePeerCapProps DEF IndInv
  <1> DEFINE eff == Min2(target, ActivePeerCap(s))
  <1>4. ledgerSize' = eff
    BY <1>2, Resize(s, target) DEF Resize
  <1>5. eff \in 0..MaxUnits /\ eff <= ActivePeerCap(s)
    <2>1. eff \in Nat /\ eff <= target /\ eff <= ActivePeerCap(s)
      BY <1>1, <1>3, Min2Props
    <2> QED BY <1>1, <2>1
  <1>6. ~\E p \in open : TrueActiveWriter(s, p) /\ eff > mapped[p]
    <2> SUFFICES ASSUME NEW p \in open, TrueActiveWriter(s, p) PROVE ~(eff > mapped[p]) OBVIOUS
    <2>1. ActivePeerCap(s) \in Nat /\ ActivePeerCap(s) <= mapped[p] /\ mapped[p] \in Nat
      BY <1>3, IndInv, CapTailAssumptions DEF IndInv, TypeOK, Sizes
    <2>2. eff \in Nat /\ eff <= ActivePeerCap(s) BY <1>5
    <2> QED BY <2>1, <2>2
  <1>7. ~badCapResize'
    BY <1>2, <1>6, IndInv, Resize(s, target) DEF IndInv, Safety, ActiveWriterCapExact, Resize
  <1> QED BY <1>4, <1>5, <1>7, IndInv, Resize(s, target)
    DEF IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Resize

LEMMA CompactRoTailStep ==
  ASSUME IndInv, CompactRoTail
  PROVE  IndInv'
  <1>1. roRunReach \in 0..MaxUnits /\ roReach \in 0..MaxUnits /\ roRunReach <= roReach
    BY IndInv, CapTailAssumptions DEF IndInv, TypeOK, Safety, TailReclaimSafe, Sizes
  <1>2. roRunReach > 0 /\ roRunReach' = roRunReach - 1
    BY CompactRoTail DEF CompactRoTail
  <1>3. roRunReach' \in 0..MaxUnits /\ roRunReach' <= roReach
    BY <1>1, <1>2, CapTailAssumptions DEF Sizes
  <1> QED BY <1>3, IndInv, CompactRoTail
    DEF IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, CompactRoTail

LEMMA TailReclaimRoStep ==
  ASSUME IndInv, NEW t \in 0..MaxUnits, TailReclaimRo(t)
  PROVE  IndInv'
  <1>1. ~On("ReclaimBelowReach") BY CapTailAssumptions DEF Design, On
  <1>2. roRunReach \in 0..MaxUnits /\ roReach \in 0..MaxUnits /\ roRunReach <= roReach /\ t \in 0..MaxUnits
    BY IndInv, CapTailAssumptions DEF IndInv, TypeOK, Safety, TailReclaimSafe, Sizes
  <1>3. SafeReclaimBound(roRunReach, roReach) = roRunReach
    BY <1>1, <1>2 DEF SafeReclaimBound, Min2
  <1>4. roReach' = Max2(t, roRunReach) /\ roReach' < roReach
    BY <1>3, TailReclaimRo(t) DEF TailReclaimRo
  <1>5. roReach' \in 0..MaxUnits /\ roRunReach <= roReach'
    <2>1. Max2(t, roRunReach) \in Nat /\ roRunReach <= Max2(t, roRunReach)
      BY <1>2, Max2Props
    <2> QED BY <1>2, <1>4, <2>1, CapTailAssumptions DEF Sizes
  <1>6. ~badTailBelow'
    BY <1>2, <1>3, <1>4, <1>5, IndInv, TailReclaimRo(t), CapTailAssumptions
      DEF IndInv, Safety, TailReclaimSafe, TailReclaimRo, Sizes
  <1> QED BY <1>5, <1>6, IndInv, TailReclaimRo(t)
    DEF IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, TailReclaimRo

LEMMA TailReclaimRwStep ==
  ASSUME IndInv, NEW t \in 0..MaxUnits, TailReclaimRw(t)
  PROVE  IndInv'
  <1>1. ~On("ReclaimBelowReach") /\ ~On("ReclaimRwBeforeRoUnpinned") /\ ~On("DeadlockedWriteArenaBound")
    BY CapTailAssumptions DEF Design, On
  <1>2. rwRunReach \in 0..MaxUnits /\ rwReach \in 0..MaxUnits /\ rwRunReach <= rwReach /\ t \in 0..MaxUnits
    BY IndInv, CapTailAssumptions DEF IndInv, TypeOK, Safety, TailReclaimSafe, Sizes
  <1>3. ~RoHasReleasable /\ (rwRunReach = 0 \/ t > rwRunReach)
    BY <1>1, TailReclaimRw(t) DEF TailReclaimRw
  <1>4. SafeReclaimBound(rwRunReach, rwReach) = rwRunReach
    BY <1>1, <1>2 DEF SafeReclaimBound, Min2
  <1>5. rwReach' = Max2(t, rwRunReach) /\ rwReach' < rwReach
    BY <1>1, <1>4, TailReclaimRw(t) DEF TailReclaimRw
  <1>6. rwReach' \in 0..MaxUnits /\ rwRunReach <= rwReach'
    <2>1. Max2(t, rwRunReach) \in Nat /\ rwRunReach <= Max2(t, rwRunReach)
      BY <1>2, Max2Props
    <2> QED BY <1>2, <1>5, <2>1, CapTailAssumptions DEF Sizes
  <1>7. ~badTailBelow' /\ ~badTailOrder' /\ ~badRwStarve'
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, IndInv, TailReclaimRw(t), CapTailAssumptions
      DEF IndInv, Safety, TailReclaimSafe, TailReclaimRw, Sizes
  <1> QED BY <1>6, <1>7, IndInv, TailReclaimRw(t)
    DEF IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, TailReclaimRw

LEMMA NextInv == IndInv /\ [Next]_vars => IndInv'
  <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv' OBVIOUS
  <1>1. CASE UNCHANGED vars
    BY <1>1, IndInv DEF IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, vars
  <1>2. CASE \E s \in Sessions, u \in 1..MaxUnits : GrowMapped(s, u)
    BY <1>2, IndInv, CapTailAssumptions
      DEF GrowMapped, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>3. CASE \E s \in Sessions, u \in 1..MaxUnits : Resize(s, u)
    BY <1>3, IndInv, ResizeStep
  <1>4. CASE \E s \in Sessions : LendOwner(s)
    BY <1>4, IndInv, CapTailAssumptions
      DEF LendOwner, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>5. CASE \E s \in Sessions : ReturnLent(s)
    BY <1>5, IndInv, CapTailAssumptions
      DEF ReturnLent, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>6. CASE \E s \in Sessions : AttachOwner(s)
    BY <1>6, IndInv, CapTailAssumptions
      DEF AttachOwner, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>7. CASE \E s \in Sessions : CloseSession(s)
    BY <1>7, IndInv, CapTailAssumptions
      DEF CloseSession, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>8. CASE CompactRoTail
    BY <1>8, IndInv, CompactRoTailStep
  <1>9. CASE \E t \in 0..MaxUnits : TailReclaimRo(t)
    BY <1>9, IndInv, TailReclaimRoStep
  <1>10. CASE \E t \in 0..MaxUnits : TailReclaimRw(t)
    BY <1>10, IndInv, TailReclaimRwStep
  <1>11. CASE \E s \in Sessions : CloseAdmission(s)
    BY <1>11, IndInv, CapTailAssumptions
      DEF CloseAdmission, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1>12. CASE \E s \in Sessions : DetachOwner(s)
    BY <1>12, IndInv, CapTailAssumptions
      DEF DetachOwner, IndInv, TypeOK, Safety, ActiveWriterCapExact, TailReclaimSafe, Sizes
  <1> QED BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11, <1>12 DEF Next

THEOREM SpecSafety == Spec => []Safety
  <1>1. Spec => []IndInv BY InitInv, NextInv, PTL DEF Spec
  <1>2. IndInv => Safety BY DEF IndInv
  <1> QED BY <1>1, <1>2, PTL
=============================================================================
