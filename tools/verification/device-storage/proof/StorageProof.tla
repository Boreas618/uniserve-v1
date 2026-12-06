---------------------------- MODULE StorageProof ----------------------------
(***************************************************************************)
(* The proof base for DeviceStorage: assumptions Design and WellFormed,    *)
(* guard equivalences, quota arithmetic helpers, frame lemmas, initiation  *)
(* (Init => IndInv), and safety from IndInv (IndInv => TypeOK /\ Safety).  *)
(***************************************************************************)
EXTENDS StorageArith

ASSUME Assumptions == Design /\ WellFormed

-----------------------------------------------------------------------------
(* Under Design, every hazard is off and the guarded views match the       *)
(* design predicates of StorageSafety.                                     *)
LEMMA DesignOff ==
  /\ ~EarlyEnd /\ ~ShrinkingLimit /\ ~UnadmittedReplace /\ ~StaleAccess
  /\ ~ForeignRead /\ ~KeptChildReservation /\ ~UnheldEpoch /\ ~BlindPromote
  /\ ~NoAdmission /\ ~UnfencedWriter /\ ~PriorityBlind /\ ~TrialVisible /\ ~BusyHandover
  /\ ~StatedAdmission /\ ~ForeignMerge /\ ~UnclaimedSession /\ ~EarlyPublish /\ ~DiscardedReuse /\ ~NoDeviceAdmission
  /\ ~NoBatchAdmission /\ ~BatchStatedAdmission /\ ~NoBatchDeviceAdmission /\ ~PartialBatchGrant
  /\ ~LostOutside /\ ~NoOutsideLimitAdmission
  BY Assumptions DEF Design, H, EarlyEnd, ShrinkingLimit, UnadmittedReplace, StaleAccess,
                     ForeignRead, KeptChildReservation, UnheldEpoch, BlindPromote,
                     NoAdmission, UnfencedWriter, PriorityBlind, TrialVisible, BusyHandover,
                     StatedAdmission, ForeignMerge, UnclaimedSession, EarlyPublish, DiscardedReuse, NoDeviceAdmission,
                     NoBatchAdmission, BatchStatedAdmission, NoBatchDeviceAdmission, PartialBatchGrant,
                     LostOutside, NoOutsideLimitAdmission

LEMMA HeldIffHolds == \A p \in Procs : Held(p) <=> Holds(p)
  BY DesignOff DEF Held, Holds

LEMMA AdmittedIff == \A p \in Procs : Admitted(p) <=> Connected(p) /\ Current(p)
  BY DesignOff DEF Admitted

LEMMA TensorAdmittedIff == \A p \in Procs : TensorAdmitted(p) <=> Connected(p) /\ Holds(p)
  BY DesignOff, HeldIffHolds DEF TensorAdmitted

LEMMA SeesIffReads ==
  \A p \in Procs : \A t : Sees(p, t) <=> Reads(p, t)
  <1> SUFFICES ASSUME NEW p \in Procs, NEW t PROVE Sees(p, t) <=> Reads(p, t)
    OBVIOUS
  <1>1. (t.pub = <<Dep(p), proc[p].e>>) => t.pub[1] = Dep(p)
    OBVIOUS
  <1> QED
    BY <1>1, DesignOff DEF Sees, Reads

LEMMA OverrunIff == \A u0, u1, l1 : Overrun(u0, u1, l1) <=> u1 > l1
  BY DesignOff DEF Overrun

-----------------------------------------------------------------------------
(* Basic typing facts on constants and sentinel records.                    *)
LEMMA ProcOfTypes ==
  \A p \in Procs : Dep(p) \in Deployments /\ Scope(p) \in Scopes /\ ProcOf[p].gen \in Nat
  BY Assumptions DEF WellFormed, Dep, Scope

LEMMA RetainerType ==
  ASSUME ProcInv, NEW p \in Procs, proc[p].st # "idle"
  PROVE  /\ proc[p].e \in Epochs
         /\ Retainer(p) \in Deployments \X Scopes \X Epochs
         /\ Retainer(p)[1] = Dep(p) /\ Retainer(p)[2] = Scope(p) /\ Retainer(p)[3] = proc[p].e
  BY ProcOfTypes DEF ProcInv, Retainer

LEMMA NoTensorType == NoTensor \in TenRec
  BY DEF NoTensor, TenRec

LEMMA NoStorageType == NoStorage \in StoRec
  BY DEF NoStorage, StoRec

LEMMA NoTaskType == NoTask \in TaskRec
  BY DEF NoTask, TaskRec

LEMMA NoSessionType == NoSession \in SessRec
  BY DEF NoSession, SessRec

-----------------------------------------------------------------------------
(* Quota finiteness, typing, equality and monotonicity.                     *)
(* The worker items' sums run over scopes, epochs and a set of items.       *)
LEMMA ProductFinite ==
  ASSUME NEW I \in SUBSET Items
  PROVE  IsFiniteSet(Scopes \X Epochs \X I)
  <1> DEFINE Op(x) == <<x[1][1], x[1][2], x[2]>>
             Dom == (Scopes \X Epochs) \X I
  <1>1. IsFiniteSet(Dom)
    <2>1. IsFiniteSet(Scopes \X Epochs) /\ IsFiniteSet(I)
      BY Assumptions, FS_Product, FS_Subset DEF WellFormed
    <2> QED
      BY <2>1, FS_Product DEF Dom
  <1>2. IsFiniteSet({Op(x) : x \in Dom})
    <2> HIDE DEF Op
    <2> QED
      BY <1>1, FS_Image, Isa
  <1>3. {Op(x) : x \in Dom} = Scopes \X Epochs \X I
    <2>1. \A y : y \in {Op(x) : x \in Dom} <=> y \in Scopes \X Epochs \X I
      <3> SUFFICES ASSUME NEW y PROVE y \in {Op(x) : x \in Dom} <=> y \in Scopes \X Epochs \X I
        OBVIOUS
      <3>1. y \in {Op(x) : x \in Dom} => y \in Scopes \X Epochs \X I
        BY DEF Op, Dom
      <3>2. ASSUME y \in Scopes \X Epochs \X I PROVE y \in {Op(x) : x \in Dom}
        <4>1. << <<y[1], y[2]>>, y[3] >> \in Dom /\ y = Op(<< <<y[1], y[2]>>, y[3] >>)
          BY <3>2 DEF Op, Dom
        <4> QED
          BY <4>1
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, SetExtensionality
  <1> QED
    BY <1>2, <1>3

LEMMA QuotaFiniteness ==
  /\ IsFiniteSet(Scopes \X Epochs \X InsideItems)
  /\ IsFiniteSet(Scopes \X Epochs \X OutsideItems)
  /\ IsFiniteSet(Scopes \X Epochs \X Items)
  /\ \A d \in Deployments, g \in Gpus : IsFiniteSet(StoragesOf(d, g))
  <1>1. IsFiniteSet(Scopes \X Epochs \X InsideItems)
        /\ IsFiniteSet(Scopes \X Epochs \X OutsideItems)
        /\ IsFiniteSet(Scopes \X Epochs \X Items)
    <2>1. InsideItems \in SUBSET Items /\ OutsideItems \in SUBSET Items /\ Items \in SUBSET Items
      BY Assumptions DEF WellFormed, InsideItems
    <2> QED
      BY <2>1, ProductFinite
  <1>2. \A d \in Deployments, g \in Gpus : IsFiniteSet(StoragesOf(d, g))
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE IsFiniteSet(StoragesOf(d, g))
      OBVIOUS
    <2>1. StoragesOf(d, g) \in SUBSET Storages
      BY DEF StoragesOf
    <2> QED
      BY <2>1, Assumptions, FS_Subset DEF WellFormed
  <1> QED
    BY <1>1, <1>2

LEMMA QuotaFinitenessP ==
  \A d \in Deployments, g \in Gpus : IsFiniteSet(StoragesOf(d, g)')
  <1> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus PROVE IsFiniteSet(StoragesOf(d, g)')
    OBVIOUS
  <1>1. StoragesOf(d, g)' \in SUBSET Storages
    BY DEF StoragesOf
  <1> QED
    BY <1>1, Assumptions, FS_Subset DEF WellFormed

LEMMA WorkerResSetProps ==
  ASSUME NEW d \in Deployments, NEW s \in Scopes, NEW e \in Epochs, NEW x \in Slots,
         NEW res1 \in [Procs -> [Slots -> Nat]],
         NEW lost1 \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]
  PROVE  LET P == {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e}
             S == {res1[q][x] : q \in P} \cup {lost1[<<d, s, e>>][x]}
         IN  /\ IsFiniteSet(S) /\ S \in SUBSET Nat /\ S # {}
             /\ WorkerRes(d, s, e, x, res1, lost1) \in Nat
  <1> DEFINE P == {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e}
             A == {res1[q][x] : q \in P}
             S == A \cup {lost1[<<d, s, e>>][x]}
  <1>1. IsFiniteSet(P)
    BY Assumptions, FS_Subset DEF WellFormed
  <1>2. IsFiniteSet(A)
    <2> DEFINE Op(q) == res1[q][x]
    <2>1. A = {Op(q) : q \in P}
      OBVIOUS
    <2>2. HIDE DEF Op
    <2> QED
      BY <1>1, <2>1, FS_Image, Isa
  <1>3. IsFiniteSet(S)
    BY <1>2, FS_AddElement
  <1>4. S \in SUBSET Nat /\ S # {}
    OBVIOUS
  <1>5. Max(S) \in Nat
    BY <1>3, <1>4, MaxProps
  <1> QED
    BY <1>3, <1>4, <1>5 DEF WorkerRes

LEMMA WorkerResSetPropsP ==
  ASSUME NEW d \in Deployments, NEW s \in Scopes, NEW e \in Epochs, NEW x \in Slots,
         ResType', LostType'
  PROVE  LET P == {y \in Procs : Connected(y)' /\ Dep(y) = d /\ Scope(y) = s /\ proc'[y].e = e}
             S == {res'[q][x] : q \in P} \cup {lost'[<<d, s, e>>][x]}
         IN  /\ IsFiniteSet(S) /\ S \in SUBSET Nat /\ S # {}
             /\ WorkerRes(d, s, e, x, res, lost)' \in Nat
  <1> DEFINE P == {y \in Procs : Connected(y)' /\ Dep(y) = d /\ Scope(y) = s /\ proc'[y].e = e}
             A == {res'[q][x] : q \in P}
             S == A \cup {lost'[<<d, s, e>>][x]}
  <1>1. IsFiniteSet(P)
    BY Assumptions, FS_Subset DEF WellFormed
  <1>2. IsFiniteSet(A)
    <2> DEFINE Op(q) == res'[q][x]
    <2>1. A = {Op(q) : q \in P}
      OBVIOUS
    <2>2. HIDE DEF Op
    <2> QED
      BY <1>1, <2>1, FS_Image, Isa
  <1>3. IsFiniteSet(S)
    BY <1>2, FS_AddElement
  <1>4. S \in SUBSET Nat /\ S # {}
    BY DEF ResType, LostType
  <1>5. Max(S) \in Nat
    BY <1>3, <1>4, MaxProps
  <1> QED
    BY <1>3, <1>4, <1>5 DEF WorkerRes

LEMMA UsageOfNat ==
  ASSUME StoType, NEW d \in Deployments, NEW g \in Gpus,
         NEW res1 \in [Procs -> [Slots -> Nat]],
         NEW lost1 \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]],
         NEW tsres \in [Slots -> Nat]
  PROVE  /\ SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size]) \in Nat
         /\ SumOf(Scopes \X Epochs \X InsideItems,
                  [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)]) \in Nat
         /\ SumOf(Items, [i \in Items |-> tsres[<<g, i>>]]) \in Nat
         /\ UsageOf(d, g, res1, lost1, tsres) \in Nat
  <1>1. SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size]) \in Nat
    <2>1. \A s \in StoragesOf(d, g) : [s0 \in Storages |-> sto[s0].size][s] \in Nat
      BY DEF StoType, StoRec, StoragesOf
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfNat
  <1>2. SumOf(Scopes \X Epochs \X InsideItems,
              [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)]) \in Nat
    <2>1. \A y \in Scopes \X Epochs \X InsideItems :
            [z \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, z[1], z[2], <<g, z[3]>>, res1, lost1)][y] \in Nat
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X InsideItems
                   PROVE  WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1) \in Nat
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ <<g, y[3]>> \in Slots
        BY DEF Slots, InsideItems
      <3> QED
        BY <3>1, WorkerResSetProps
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfNat
  <1>3. SumOf(Items, [i \in Items |-> tsres[<<g, i>>]]) \in Nat
    <2>1. \A i \in Items : [j \in Items |-> tsres[<<g, j>>]][i] \in Nat
      BY DEF Slots
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1> QED
    BY <1>1, <1>2, <1>3 DEF UsageOf

LEMMA UsageNat ==
  ASSUME TypeInv, NEW d \in Deployments, NEW g \in Gpus
  PROVE  Usage(d, g) \in Nat
  BY UsageOfNat DEF TypeInv, ResType, LostType, TsType, TsRec, Usage

LEMMA UsageNatP ==
  ASSUME TypeInv', NEW d \in Deployments, NEW g \in Gpus
  PROVE  /\ SumOf(StoragesOf(d, g)', [s \in Storages |-> sto'[s].size]) \in Nat
         /\ SumOf(Scopes \X Epochs \X InsideItems,
                  [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']) \in Nat
         /\ SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) \in Nat
         /\ Usage(d, g)' \in Nat
  <1>1. SumOf(StoragesOf(d, g)', [s \in Storages |-> sto'[s].size]) \in Nat
    <2>1. \A s \in StoragesOf(d, g)' : [s0 \in Storages |-> sto'[s0].size][s] \in Nat
      BY DEF TypeInv, StoType, StoRec, StoragesOf
    <2> QED
      BY <2>1, QuotaFinitenessP, SumOfNat
  <1>2. SumOf(Scopes \X Epochs \X InsideItems,
              [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']) \in Nat
    <2>1. \A y \in Scopes \X Epochs \X InsideItems :
            [z \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, z[1], z[2], <<g, z[3]>>, res, lost)'][y] \in Nat
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X InsideItems
                   PROVE  WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)' \in Nat
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ <<g, y[3]>> \in Slots
        BY DEF Slots, InsideItems
      <3> QED
        BY <3>1, WorkerResSetPropsP DEF TypeInv
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfNat
  <1>3. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) \in Nat
    <2>1. \A i \in Items : [j \in Items |-> ts'.res[<<g, j>>]][i] \in Nat
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1> QED
    BY <1>1, <1>2, <1>3 DEF Usage, UsageOf

(* A worker items' sum over any set of items is a number.                  *)
LEMMA WorkerSumNat ==
  ASSUME NEW d \in Deployments, NEW g \in Gpus, NEW I \in SUBSET Items,
         NEW res1 \in [Procs -> [Slots -> Nat]],
         NEW lost1 \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]
  PROVE  SumOf(Scopes \X Epochs \X I,
               [y \in Scopes \X Epochs \X I |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1)]) \in Nat
  <1>1. \A y \in Scopes \X Epochs \X I :
          [z \in Scopes \X Epochs \X I |-> WorkerRes(d, z[1], z[2], <<g, z[3]>>, res1, lost1)][y] \in Nat
    <2> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X I
                 PROVE  WorkerRes(d, y[1], y[2], <<g, y[3]>>, res1, lost1) \in Nat
      OBVIOUS
    <2>1. y[1] \in Scopes /\ y[2] \in Epochs /\ <<g, y[3]>> \in Slots
      BY DEF Slots
    <2> QED
      BY <2>1, WorkerResSetProps
  <1> QED
    BY <1>1, ProductFinite, SumOfNat

LEMMA WorkerSumNatP ==
  ASSUME ResType', LostType', NEW d \in Deployments, NEW g \in Gpus, NEW I \in SUBSET Items
  PROVE  SumOf(Scopes \X Epochs \X I,
               [y \in Scopes \X Epochs \X I |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']) \in Nat
  <1>1. \A y \in Scopes \X Epochs \X I :
          [z \in Scopes \X Epochs \X I |-> WorkerRes(d, z[1], z[2], <<g, z[3]>>, res, lost)'][y] \in Nat
    <2> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X I
                 PROVE  WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)' \in Nat
      OBVIOUS
    <2>1. y[1] \in Scopes /\ y[2] \in Epochs /\ <<g, y[3]>> \in Slots
      BY DEF Slots
    <2> QED
      BY <2>1, WorkerResSetPropsP
  <1> QED
    BY <1>1, ProductFinite, SumOfNat

(* A deployment's share of a GPU is a number.                               *)
LEMMA ShareNat ==
  ASSUME StoType, NEW d \in Deployments, NEW g \in Gpus,
         NEW res1 \in [Procs -> [Slots -> Nat]],
         NEW lost1 \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]]
  PROVE  DeviceShare(d, g, res1, lost1) \in Nat
  <1>1. \A s \in StoragesOf(d, g) : [s0 \in Storages |-> sto[s0].size][s] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>2. SumOf(StoragesOf(d, g), [s \in Storages |-> sto[s].size]) \in Nat
    BY <1>1, QuotaFiniteness, SumOfNat
  <1>3. Items \in SUBSET Items
    OBVIOUS
  <1> QED
    BY <1>2, <1>3, WorkerSumNat DEF DeviceShare

LEMMA ShareNatP ==
  ASSUME TypeInv', NEW d \in Deployments, NEW g \in Gpus
  PROVE  DeviceShare(d, g, res, lost)' \in Nat
  <1>1. \A s \in StoragesOf(d, g)' : [s0 \in Storages |-> sto'[s0].size][s] \in Nat
    BY DEF TypeInv, StoType, StoRec, StoragesOf
  <1>2. SumOf(StoragesOf(d, g)', [s \in Storages |-> sto'[s].size]) \in Nat
    BY <1>1, QuotaFinitenessP, SumOfNat
  <1>3. SumOf(Scopes \X Epochs \X Items,
              [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']) \in Nat
    <2>1. Items \in SUBSET Items
      OBVIOUS
    <2> QED
      BY <2>1, WorkerSumNatP DEF TypeInv
  <1> QED
    BY <1>2, <1>3 DEF DeviceShare

LEMMA StatedSubsetNat ==
  ASSUME NEW d \in Deployments, NEW g \in Gpus,
         NEW lims \in [Deployments \X Gpus \X Epochs -> Nat]
  PROVE  Stated(d, g, lims) \in SUBSET Nat
  BY DEF Stated

LEMMA LimitNat ==
  ASSUME LimitsType, NEW d \in Deployments, NEW g \in Gpus, HasLimit(d, g)
  PROVE  Limit(d, g) \in Nat
  <1>1. Stated(d, g, limits) \in SUBSET Nat /\ Stated(d, g, limits) # {}
    BY StatedSubsetNat DEF LimitsType, HasLimit
  <1> QED
    BY <1>1, MinProps DEF Limit

LEMMA LimitNatP ==
  ASSUME LimitsType', NEW d \in Deployments, NEW g \in Gpus, HasLimit(d, g)'
  PROVE  Limit(d, g)' \in Nat
  <1>1. Stated(d, g, limits') \in SUBSET Nat /\ Stated(d, g, limits') # {}
    BY StatedSubsetNat DEF LimitsType, HasLimit
  <1> QED
    BY <1>1, MinProps DEF Limit

(* Usage equality when all three summands agree; the deployment's share of *)
(* the GPU agrees too.                                                      *)
LEMMA UsageEq ==
  ASSUME TypeInv, TypeInv', NEW d \in Deployments, NEW g \in Gpus,
         StoragesOf(d, g)' = StoragesOf(d, g),
         \A s \in StoragesOf(d, g) : sto'[s].size = sto[s].size,
         \A s \in Scopes, e \in Epochs, i \in Items :
            WorkerRes(d, s, e, <<g, i>>, res, lost)' = WorkerRes(d, s, e, <<g, i>>, res, lost),
         \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
  PROVE  Usage(d, g)' = Usage(d, g) /\ DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost)
         /\ OutsideUsage(d, g)' = OutsideUsage(d, g)
  <1> DEFINE fSto == [s \in Storages |-> sto[s].size]
             fStoP == [s \in Storages |-> sto'[s].size]
             fW == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fWP == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
             fTs == [i \in Items |-> ts.res[<<g, i>>]]
             fTsP == [i \in Items |-> ts'.res[<<g, i>>]]
             fA == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fAP == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
             fO == [y \in Scopes \X Epochs \X OutsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fOP == [y \in Scopes \X Epochs \X OutsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
  <1>1. SumOf(StoragesOf(d, g)', fStoP) = SumOf(StoragesOf(d, g), fSto)
    <2>1. \A s \in StoragesOf(d, g) : fStoP[s] \in Nat /\ fStoP[s] = fSto[s]
      BY DEF TypeInv, StoType, StoRec, StoragesOf
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfEq
  <1>2. SumOf(Scopes \X Epochs \X InsideItems, fWP) = SumOf(Scopes \X Epochs \X InsideItems, fW)
    <2>1. \A y \in Scopes \X Epochs \X InsideItems : fWP[y] \in Nat /\ fWP[y] = fW[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X InsideItems PROVE fWP[y] \in Nat /\ fWP[y] = fW[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY DEF Slots, InsideItems
      <3>2. fWP[y] \in Nat
        BY <3>1, WorkerResSetPropsP DEF TypeInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfEq
  <1>3. SumOf(Items, fTsP) = SumOf(Items, fTs)
    <2>1. \A i \in Items : fTsP[i] \in Nat /\ fTsP[i] = fTs[i]
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfEq DEF WellFormed
  <1>4. SumOf(Scopes \X Epochs \X Items, fAP) = SumOf(Scopes \X Epochs \X Items, fA)
    <2>1. \A y \in Scopes \X Epochs \X Items : fAP[y] \in Nat /\ fAP[y] = fA[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X Items PROVE fAP[y] \in Nat /\ fAP[y] = fA[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY DEF Slots
      <3>2. fAP[y] \in Nat
        BY <3>1, WorkerResSetPropsP DEF TypeInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfEq
  <1>5. SumOf(Scopes \X Epochs \X OutsideItems, fOP) = SumOf(Scopes \X Epochs \X OutsideItems, fO)
    <2>1. \A y \in Scopes \X Epochs \X OutsideItems : fOP[y] \in Nat /\ fOP[y] = fO[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X OutsideItems PROVE fOP[y] \in Nat /\ fOP[y] = fO[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY Assumptions DEF WellFormed, Slots
      <3>2. fOP[y] \in Nat
        BY <3>1, WorkerResSetPropsP DEF TypeInv
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfEq
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5 DEF Usage, UsageOf, DeviceShare, OutsideUsage, OutsideUsageOf

(* Usage monotonicity across a step; the deployment's share of the GPU     *)
(* does not grow either.                                                    *)
LEMMA UsageLe ==
  ASSUME TypeInv, TypeInv', NEW d \in Deployments, NEW g \in Gpus,
         StoragesOf(d, g)' \subseteq StoragesOf(d, g),
         \A s \in StoragesOf(d, g)' : sto'[s].size <= sto[s].size,
         \A s \in Scopes, e \in Epochs, i \in Items :
            WorkerRes(d, s, e, <<g, i>>, res, lost)' <= WorkerRes(d, s, e, <<g, i>>, res, lost),
         \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
  PROVE  Usage(d, g)' <= Usage(d, g) /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost)
         /\ OutsideUsage(d, g)' <= OutsideUsage(d, g)
  <1> DEFINE fSto == [s \in Storages |-> sto[s].size]
             fStoP == [s \in Storages |-> sto'[s].size]
             fW == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fWP == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
             fTs == [i \in Items |-> ts.res[<<g, i>>]]
             fTsP == [i \in Items |-> ts'.res[<<g, i>>]]
             fA == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fAP == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
             fO == [y \in Scopes \X Epochs \X OutsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fOP == [y \in Scopes \X Epochs \X OutsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
  <1>1. SumOf(StoragesOf(d, g)', fStoP) <= SumOf(StoragesOf(d, g), fSto)
    <2>1. IsFiniteSet(StoragesOf(d, g)) /\ IsFiniteSet(StoragesOf(d, g)')
      BY QuotaFiniteness, QuotaFinitenessP
    <2>2. \A s \in StoragesOf(d, g)' : fStoP[s] \in Nat /\ fSto[s] \in Nat /\ fStoP[s] <= fSto[s]
      BY DEF TypeInv, StoType, StoRec, StoragesOf
    <2>3. SumOf(StoragesOf(d, g)', fStoP) <= SumOf(StoragesOf(d, g)', fSto)
      BY <2>1, <2>2, SumOfLe
    <2>4. \A s \in StoragesOf(d, g) : fSto[s] \in Nat
      BY DEF TypeInv, StoType, StoRec, StoragesOf
    <2>5. SumOf(StoragesOf(d, g)', fSto) <= SumOf(StoragesOf(d, g), fSto)
      BY <2>1, <2>4, SumOfSubset
    <2>6. SumOf(StoragesOf(d, g)', fStoP) \in Nat /\ SumOf(StoragesOf(d, g)', fSto) \in Nat
          /\ SumOf(StoragesOf(d, g), fSto) \in Nat
      BY <2>1, <2>2, <2>4, SumOfNat
    <2> QED
      BY <2>3, <2>5, <2>6
  <1>2. SumOf(Scopes \X Epochs \X InsideItems, fWP) <= SumOf(Scopes \X Epochs \X InsideItems, fW)
    <2>1. \A y \in Scopes \X Epochs \X InsideItems : fWP[y] \in Nat /\ fW[y] \in Nat /\ fWP[y] <= fW[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X InsideItems
                   PROVE  fWP[y] \in Nat /\ fW[y] \in Nat /\ fWP[y] <= fW[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY DEF Slots, InsideItems
      <3>2. fW[y] \in Nat /\ fWP[y] \in Nat
        BY <3>1, WorkerResSetProps, WorkerResSetPropsP DEF TypeInv, ResType, LostType
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfLe
  <1>3. SumOf(Items, fTsP) <= SumOf(Items, fTs)
    <2>1. \A i \in Items : fTsP[i] \in Nat /\ fTs[i] \in Nat /\ fTsP[i] <= fTs[i]
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfLe DEF WellFormed
  <1>4. /\ SumOf(StoragesOf(d, g)', fStoP) \in Nat /\ SumOf(StoragesOf(d, g), fSto) \in Nat
        /\ SumOf(Scopes \X Epochs \X InsideItems, fWP) \in Nat /\ SumOf(Scopes \X Epochs \X InsideItems, fW) \in Nat
        /\ SumOf(Items, fTsP) \in Nat /\ SumOf(Items, fTs) \in Nat
    BY UsageOfNat, UsageNatP DEF TypeInv, ResType, LostType, TsType, TsRec
  <1>5. /\ SumOf(Scopes \X Epochs \X Items, fAP) <= SumOf(Scopes \X Epochs \X Items, fA)
        /\ SumOf(Scopes \X Epochs \X Items, fAP) \in Nat /\ SumOf(Scopes \X Epochs \X Items, fA) \in Nat
    <2>1. \A y \in Scopes \X Epochs \X Items : fAP[y] \in Nat /\ fA[y] \in Nat /\ fAP[y] <= fA[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X Items
                   PROVE  fAP[y] \in Nat /\ fA[y] \in Nat /\ fAP[y] <= fA[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY DEF Slots
      <3>2. fA[y] \in Nat /\ fAP[y] \in Nat
        BY <3>1, WorkerResSetProps, WorkerResSetPropsP DEF TypeInv, ResType, LostType
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfLe, SumOfNat
  <1>6. SumOf(Scopes \X Epochs \X OutsideItems, fOP) <= SumOf(Scopes \X Epochs \X OutsideItems, fO)
    <2>1. \A y \in Scopes \X Epochs \X OutsideItems : fOP[y] \in Nat /\ fO[y] \in Nat /\ fOP[y] <= fO[y]
      <3> SUFFICES ASSUME NEW y \in Scopes \X Epochs \X OutsideItems
                   PROVE  fOP[y] \in Nat /\ fO[y] \in Nat /\ fOP[y] <= fO[y]
        OBVIOUS
      <3>1. y[1] \in Scopes /\ y[2] \in Epochs /\ y[3] \in Items /\ <<g, y[3]>> \in Slots
        BY Assumptions DEF WellFormed, Slots
      <3>2. fO[y] \in Nat /\ fOP[y] \in Nat
        BY <3>1, WorkerResSetProps, WorkerResSetPropsP DEF TypeInv, ResType, LostType
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, QuotaFiniteness, SumOfLe
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Usage, UsageOf, DeviceShare, OutsideUsage, OutsideUsageOf

LEMMA QuotaMonotone ==
  ASSUME TypeInv, TypeInv', QuotaBound,
         \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' <= Usage(d, g)
            /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
  PROVE  QuotaBound'
  <1> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus, HasLimit(d, g)'
               PROVE  Usage(d, g)' <= Limit(d, g)'
    BY DEF QuotaBound, Fits
  <1>1. Stated(d, g, limits) \in SUBSET Nat /\ Stated(d, g, limits') # {}
    BY StatedSubsetNat DEF TypeInv, LimitsType, HasLimit
  <1>2. Stated(d, g, limits) # {} /\ Limit(d, g) \in Nat /\ Limit(d, g)' \in Nat
        /\ Limit(d, g) <= Limit(d, g)'
    BY <1>1, MinSubset DEF Limit
  <1>3. Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat /\ Usage(d, g) <= Limit(d, g)
    BY <1>2, UsageNat, UsageNatP DEF QuotaBound, Fits, HasLimit
  <1> QED
    BY <1>2, <1>3

(* If proc and res are unchanged and lost does not grow, WorkerRes does not *)
(* grow.                                                                    *)
LEMMA WorkerResDrop ==
  ASSUME TypeInv, TypeInv', UNCHANGED <<proc, res>>,
         \A k \in Deployments \X Scopes \X Epochs, x \in Slots : lost'[k][x] <= lost[k][x]
  PROVE  \A d \in Deployments, s \in Scopes, e \in Epochs, x \in Slots :
            WorkerRes(d, s, e, x, res, lost)' <= WorkerRes(d, s, e, x, res, lost)
  <1> SUFFICES ASSUME NEW d \in Deployments, NEW s \in Scopes, NEW e \in Epochs, NEW x \in Slots
               PROVE  WorkerRes(d, s, e, x, res, lost)' <= WorkerRes(d, s, e, x, res, lost)
    OBVIOUS
  <1> DEFINE P == {y \in Procs : Connected(y) /\ Dep(y) = d /\ Scope(y) = s /\ proc[y].e = e}
             S0 == {res[q][x] : q \in P} \cup {lost[<<d, s, e>>][x]}
             S1 == {res'[q][x] : q \in P} \cup {lost'[<<d, s, e>>][x]}
  <1>1. {y \in Procs : Connected(y)' /\ Dep(y) = d /\ Scope(y) = s /\ proc'[y].e = e} = P
    BY DEF Connected
  <1>2. IsFiniteSet(S0) /\ S0 \in SUBSET Nat /\ IsFiniteSet(S1) /\ S1 \in SUBSET Nat
    BY <1>1, WorkerResSetProps, WorkerResSetPropsP DEF TypeInv, ResType, LostType
  <1>3. \A v \in S1 : \E w \in S0 : v <= w
    <2> SUFFICES ASSUME NEW v \in S1 PROVE \E w \in S0 : v <= w
      OBVIOUS
    <2>1. CASE v \in {res'[q][x] : q \in P}
      <3>1. PICK q \in P : v = res'[q][x]
        BY <2>1
      <3>2. q \in Procs /\ v = res[q][x] /\ v \in Nat /\ v \in S0
        BY <3>1 DEF TypeInv, ResType
      <3> QED
        BY <3>2
    <2>2. CASE v = lost'[<<d, s, e>>][x]
      <3>1. lost'[<<d, s, e>>][x] <= lost[<<d, s, e>>][x] /\ lost[<<d, s, e>>][x] \in S0
        OBVIOUS
      <3> QED
        BY <2>2, <3>1
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2, <1>3, MaxLe DEF WorkerRes

(* Shared lemma for Settle when every surviving tensor keeps its identity   *)
(* and storage and only holds retainers of its publisher's deployment.      *)
LEMMA SettleSameDep ==
  ASSUME TenType, StoType, TensorInv, UNCHANGED proc,
         ten' = [id \in Ids |-> ten'[id]],
         \A id \in Ids :
            \/ ten'[id] = NoTensor
            \/ \E ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
                  /\ ten[id].on /\ ret1 # {}
                  /\ \A r \in ret1 : r[1] = ten[id].pub[1]
                  /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1],
         sto' = [s \in Storages |->
                   IF sto[s].on /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s)
                   THEN sto[s] ELSE NoStorage]
  PROVE  /\ TenType'
         /\ StoType'
         /\ TensorInv'
         /\ \A d \in Deployments, g \in Gpus :
               /\ StoragesOf(d, g)' \subseteq StoragesOf(d, g)
               /\ \A s \in StoragesOf(d, g)' : sto'[s].size = sto[s].size
  <1>0. \A s \in Storages : sto'[s] = sto[s] \/ sto'[s] = NoStorage
    OBVIOUS
  <1>1. TenType'
    <2> SUFFICES ASSUME NEW id \in Ids PROVE ten'[id] \in TenRec
      BY DEF TenType
    <2>1. CASE ten'[id] = NoTensor
      BY <2>1, NoTensorType
    <2>2. CASE ten'[id] # NoTensor
      <3>1. PICK ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
              ten'[id] = [ten[id] EXCEPT !.ret = ret1]
        BY <2>2
      <3>2. ten[id] \in TenRec
        BY DEF TenType
      <3> QED
        BY <3>1, <3>2 DEF TenRec
    <2> QED
      BY <2>1, <2>2
  <1>2. StoType'
    BY <1>0, NoStorageType DEF StoType
  (* Each live tensor keeps every field but its retainers. *)
  <1>3. ASSUME NEW id \in Ids, ten'[id].on
        PROVE  /\ ten[id].on
               /\ ten'[id].pub = ten[id].pub /\ ten'[id].sto = ten[id].sto
               /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off /\ ten'[id].len = ten[id].len
               /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
               /\ ten'[id].wrote = ten[id].wrote
               /\ ten'[id].ret # {} /\ \A r \in ten'[id].ret : r[1] = ten[id].pub[1]
               /\ sto'[ten[id].sto] = sto[ten[id].sto]
    <2>1. ten'[id] # NoTensor
      BY <1>3 DEF NoTensor
    <2>2. PICK ret1 \in SUBSET (Deployments \X Scopes \X Epochs) :
            /\ ten[id].on /\ ret1 # {}
            /\ \A r \in ret1 : r[1] = ten[id].pub[1]
            /\ ten'[id] = [ten[id] EXCEPT !.ret = ret1]
      BY <2>1
    <2>3. ten[id] \in TenRec
      BY DEF TenType
    <2>4. /\ ten'[id].ret = ret1 /\ ten'[id].pub = ten[id].pub /\ ten'[id].sto = ten[id].sto
          /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off /\ ten'[id].len = ten[id].len
          /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
          /\ ten'[id].wrote = ten[id].wrote
      BY <2>2, <2>3 DEF TenRec
    <2>5. ten[id].sto \in Storages /\ sto[ten[id].sto].on
      BY <2>2 DEF TensorInv
    <2>6. sto'[ten[id].sto] = sto[ten[id].sto]
      BY <2>4, <2>5, <1>3
    <2> QED
      BY <2>2, <2>4, <2>6
  <1>4. TensorInv'
    <2>1. ASSUME NEW id \in Ids, ten'[id].on
          PROVE  /\ ten'[id].ret # {}
                 /\ ten'[id].pub[1] \in Deployments
                 /\ \A r \in ten'[id].ret : r[1] = ten'[id].pub[1]
                 /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
                 /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
                 /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
                 /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
                 /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
                 /\ ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
                 /\ \A q \in ten'[id].standby : proc'[q].st # "idle"
                 /\ \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
      <3>1. ten[id].on /\ ten'[id].pub = ten[id].pub /\ ten'[id].sto = ten[id].sto
            /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off /\ ten'[id].len = ten[id].len
            /\ ten'[id].writer = ten[id].writer /\ ten'[id].standby = ten[id].standby
            /\ ten'[id].wrote = ten[id].wrote
            /\ ten'[id].ret # {} /\ \A r \in ten'[id].ret : r[1] = ten[id].pub[1]
            /\ sto'[ten[id].sto] = sto[ten[id].sto]
        BY <2>1, <1>3
      <3>2. \A other \in Ids : ten'[other].on => ten[other].on /\ ten'[other].sto = ten[other].sto
        BY <1>3
      <3> QED
        BY <3>1, <3>2 DEF TensorInv
    <2>2. ASSUME NEW s \in Storages, sto'[s].on
          PROVE  /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
                 /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      <3>1. sto'[s] = sto[s] /\ sto[s].on
            /\ (sto[s].st # "retained" \/ \E id \in Ids : ten'[id].on /\ ten'[id].sto = s)
        BY <2>2 DEF NoStorage
      <3> QED
        BY <3>1 DEF TensorInv
    <2> QED
      BY <2>1, <2>2 DEF TensorInv
  <1>5. \A d \in Deployments, g \in Gpus :
          /\ StoragesOf(d, g)' \subseteq StoragesOf(d, g)
          /\ \A s \in StoragesOf(d, g)' : sto'[s].size = sto[s].size
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus, NEW s \in StoragesOf(d, g)'
                 PROVE  s \in StoragesOf(d, g) /\ sto'[s].size = sto[s].size
      OBVIOUS
    <2>1. s \in Storages /\ sto'[s].on
      BY DEF StoragesOf
    <2>2. sto'[s] = sto[s]
      BY <2>1 DEF NoStorage
    <2> QED
      BY <2>1, <2>2 DEF StoragesOf
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5

-----------------------------------------------------------------------------
(* Frame lemmas: each clause of IndInv is kept when its variables are.      *)
LEMMA TypeKept ==
  ASSUME TypeInv,
         UNCHANGED <<dep, hconn, proc, shot, ten, sto, limits, res, lost, wonly, sess, ts, task, rs>>
  PROVE  TypeInv'
  BY DEF TypeInv, DepType, HconnType, ProcType, ShotType, TenType, StoType,
         LimitsType, ResType, LostType, WonlyType, SessType, TsType, TaskType, RsType

LEMMA ProcKept ==
  ASSUME ProcInv, UNCHANGED <<proc, shot>>
  PROVE  ProcInv'
  BY DEF ProcInv

LEMMA TensorKept ==
  ASSUME TensorInv, UNCHANGED <<ten, sto, proc>>
  PROVE  TensorInv'
  BY DEF TensorInv

LEMMA TaskKept ==
  ASSUME TaskInv, UNCHANGED <<ts, task>>
  PROVE  TaskInv'
  BY DEF TaskInv

LEMMA ReservedKept ==
  ASSUME ReservedLive, UNCHANGED <<ts, res, proc>>
  PROVE  ReservedLive'
  BY DEF ReservedLive, Connected

LEMMA QuotaKept ==
  ASSUME QuotaBound, UNCHANGED <<sto, proc, res, lost, ts, limits>>
  PROVE  QuotaBound'
  BY DEF QuotaBound, Fits, HasLimit, Stated, Limit, Usage, UsageOf, StoragesOf, WorkerRes, Connected

(* The layout clauses of TensorInv across a step that keeps the storages,    *)
(* which tensors exist, and where and how each lies.                        *)
LEMMA LayoutKept ==
  ASSUME TensorInv, UNCHANGED sto,
         \A id \in Ids : /\ ten'[id].on = ten[id].on
                         /\ ten[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].pub = ten[id].pub
                                          /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off
                                          /\ ten'[id].len = ten[id].len
  PROVE  /\ \A id \in Ids : ten'[id].on =>
              /\ ten'[id].pub[1] \in Deployments
              /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
              /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
              /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
              /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
              /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
         /\ \A s \in Storages : sto'[s].on =>
              /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
              /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
  BY DEF TensorInv

(* `ten` once process p is out (`Out(p)`): every tensor keeps every field   *)
(* but its writer, standbys and past writers, and IndInv's tensor clauses   *)
(* hold of it while the storages are unchanged and no other process dies.  *)
LEMMA OutInv ==
  ASSUME TypeInv, TensorInv, NEW p \in Procs, ten' = Out(p), UNCHANGED sto,
         \A q \in Procs : proc[q].st # "idle" => proc'[q].st # "idle",
         \A q \in Procs \ {p} : proc'[q].alive = proc[q].alive
  PROVE  /\ TenType' /\ TensorInv'
         /\ \A id \in Ids : /\ ten'[id].on = ten[id].on
                            /\ ten'[id].on => /\ ten'[id].sto = ten[id].sto /\ ten'[id].ret = ten[id].ret
                                              /\ ten'[id].pub = ten[id].pub /\ ten'[id].acc = ten[id].acc
                                              /\ ten'[id].writer \in {ten[id].writer, None}
                                              /\ ten'[id].standby \subseteq ten[id].standby
                                              /\ ten'[id].wrote \subseteq ten[id].wrote
  <1>1. \A id \in Ids :
          /\ ten[id] \in TenRec
          /\ ten'[id] = IF ~ten[id].on THEN NoTensor
                        ELSE [ten[id] EXCEPT !.writer = IF @ = p THEN None ELSE @, !.standby = @ \ {p},
                                             !.wrote = @ \ {p}]
    BY DEF Out, Exists, TypeInv, TenType
  <1>2. \A id \in Ids : ten'[id].on =>
          /\ ten[id].on
          /\ ten'[id].sto = ten[id].sto /\ ten'[id].ret = ten[id].ret /\ ten'[id].pub = ten[id].pub
          /\ ten'[id].acc = ten[id].acc /\ ten'[id].off = ten[id].off /\ ten'[id].len = ten[id].len
          /\ ten'[id].writer = IF ten[id].writer = p THEN None ELSE ten[id].writer
          /\ ten'[id].standby = ten[id].standby \ {p}
          /\ ten'[id].wrote = ten[id].wrote \ {p}
    BY <1>1 DEF TenRec, NoTensor
  <1>3. TenType'
    <2>1. ten' = [id \in Ids |-> ten'[id]]
      BY DEF Out
    <2>2. \A id \in Ids : ten'[id] \in TenRec
      BY <1>1, NoTensorType DEF TenRec
    <2> QED
      BY <2>1, <2>2 DEF TenType
  <1>4. TensorInv'
    <2>3. \A id \in Ids : ten'[id].on = ten[id].on
      BY <1>1 DEF TenRec, NoTensor
    <2>1. ASSUME NEW id \in Ids, ten'[id].on
          PROVE  /\ ten'[id].ret # {}
                 /\ ten'[id].pub[1] \in Deployments
                 /\ \A r0 \in ten'[id].ret : r0[1] = ten'[id].pub[1]
                 /\ ten'[id].sto \in Storages /\ sto'[ten'[id].sto].on
                 /\ sto'[ten'[id].sto].st = "retained" /\ sto'[ten'[id].sto].loc = id[2]
                 /\ sto'[ten'[id].sto].dep = ten'[id].pub[1]
                 /\ ten'[id].off + ten'[id].len <= sto'[ten'[id].sto].size
                 /\ ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
                 /\ ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
                 /\ \A q \in ten'[id].standby : proc'[q].st # "idle"
                 /\ \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
      <3>0. ten[id].on /\ ten[id] \in TenRec
        BY <1>1, <1>2, <2>1
      <3>1. /\ ten[id].ret # {}
            /\ ten[id].pub[1] \in Deployments
            /\ \A r0 \in ten[id].ret : r0[1] = ten[id].pub[1]
            /\ ten[id].sto \in Storages /\ sto[ten[id].sto].on
            /\ sto[ten[id].sto].st = "retained" /\ sto[ten[id].sto].loc = id[2]
            /\ sto[ten[id].sto].dep = ten[id].pub[1]
            /\ ten[id].off + ten[id].len <= sto[ten[id].sto].size
            /\ ten[id].acc = "x" => \A other \in Ids : (ten[other].on /\ other # id) => ten[other].sto # ten[id].sto
            /\ ten[id].writer # None => proc[ten[id].writer].st # "idle"
            /\ \A q \in ten[id].standby : proc[q].st # "idle"
            /\ \A q \in ten[id].wrote : proc[q].st # "idle" /\ (proc[q].alive => ten[id].writer = q)
        BY <3>0 DEF TensorInv
      <3>2. /\ ten[id].writer \in Procs \cup {None} /\ ten[id].standby \subseteq Procs
            /\ ten[id].wrote \subseteq Procs
        BY <3>0 DEF TenRec
      <3>3. \A q \in ten'[id].wrote : proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
        <4> SUFFICES ASSUME NEW q \in ten'[id].wrote
                     PROVE  proc'[q].st # "idle" /\ (proc'[q].alive => ten'[id].writer = q)
          OBVIOUS
        <4>1. q \in ten[id].wrote /\ q # p /\ q \in Procs
          BY <1>2, <2>1, <3>2
        <4>2. proc[q].st # "idle" /\ (proc[q].alive => ten[id].writer = q)
          BY <3>1, <4>1
        <4>3. proc'[q].st # "idle" /\ proc'[q].alive = proc[q].alive
          BY <4>1, <4>2
        <4>4. ten[id].writer = q => ten'[id].writer = q
          BY <1>2, <2>1, <4>1
        <4> QED
          BY <4>2, <4>3, <4>4
      <3>4. ten'[id].writer # None => proc'[ten'[id].writer].st # "idle"
        BY <1>2, <2>1, <3>1, <3>2
      <3>5. \A q \in ten'[id].standby : proc'[q].st # "idle"
        BY <1>2, <2>1, <3>1, <3>2
      <3>6. ten'[id].acc = "x" => \A other \in Ids : (ten'[other].on /\ other # id) => ten'[other].sto # ten'[id].sto
        BY <1>2, <2>1, <2>3, <3>1
      <3> QED
        BY <1>2, <2>1, <3>1, <3>3, <3>4, <3>5, <3>6
    <2>4. ASSUME NEW s \in Storages, sto'[s].on
          PROVE  /\ sto'[s].dep \in Deployments /\ sto'[s].loc \in Locs /\ sto'[s].st # "none"
                 /\ sto'[s].st = "retained" => \E id \in Ids : ten'[id].on /\ ten'[id].sto = s
      <3>1. /\ sto[s].dep \in Deployments /\ sto[s].loc \in Locs /\ sto[s].st # "none"
            /\ sto[s].st = "retained" => \E id \in Ids : ten[id].on /\ ten[id].sto = s
        BY <2>4 DEF TensorInv
      <3>2. \A id \in Ids : ten[id].on => (ten'[id].on /\ ten'[id].sto = ten[id].sto)
        BY <1>2, <2>3
      <3> QED
        BY <2>4, <3>1, <3>2
    <2> QED
      BY <2>1, <2>4 DEF TensorInv
  <1>5. \A id \in Ids : ten'[id].on = ten[id].on
    BY <1>1 DEF TenRec, NoTensor
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5


(* The derivations' invariant across a step that keeps the tasks and the   *)
(* storages.                                                                *)
LEMMA DeriveKept ==
  ASSUME DeriveInv, UNCHANGED <<task, sto>>
  PROVE  DeriveInv'
  BY DEF DeriveInv

(* The derivations' invariant across a step that keeps every copying        *)
(* derivation's task fields and in-use state, starts none, keeps every      *)
(* storage held for a derivation and holds no new one for a derivation.     *)
LEMMA DeriveFrame ==
  ASSUME DeriveInv,
         \A t \in Tasks : task[t].dst = "copying" =>
            /\ task'[t].dst = "copying" /\ task'[t].dsto = task[t].dsto /\ task'[t].dkey = task[t].dkey
            /\ task'[t].owner = task[t].owner /\ task'[t].st # "free",
         \A t \in Tasks : task[t].dst # "copying" => task'[t].dst # "copying",
         \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s],
         \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
  PROVE  DeriveInv'
  <1>1. \A t \in Tasks : task'[t].dst = "copying" =>
          /\ task'[t].dsto \in Storages /\ sto'[task'[t].dsto].on
          /\ sto'[task'[t].dsto].holder = "derive" /\ sto'[task'[t].dsto].st = "allocating"
          /\ task'[t].owner \in Procs /\ sto'[task'[t].dsto].dep = Dep(task'[t].owner)
          /\ task'[t].dkey \in Keys
          /\ task'[t].st # "free"
    <2> SUFFICES ASSUME NEW t \in Tasks, task'[t].dst = "copying"
                 PROVE  /\ task'[t].dsto \in Storages /\ sto'[task'[t].dsto].on
                        /\ sto'[task'[t].dsto].holder = "derive" /\ sto'[task'[t].dsto].st = "allocating"
                        /\ task'[t].owner \in Procs /\ sto'[task'[t].dsto].dep = Dep(task'[t].owner)
                        /\ task'[t].dkey \in Keys
                        /\ task'[t].st # "free"
      OBVIOUS
    <2>1. task[t].dst = "copying"
      OBVIOUS
    <2>2. /\ task[t].dsto \in Storages /\ sto[task[t].dsto].on
          /\ sto[task[t].dsto].holder = "derive" /\ sto[task[t].dsto].st = "allocating"
          /\ task[t].owner \in Procs /\ sto[task[t].dsto].dep = Dep(task[t].owner)
          /\ task[t].dkey \in Keys
      BY <2>1 DEF DeriveInv
    <2>3. sto'[task[t].dsto] = sto[task[t].dsto]
      BY <2>2
    <2> QED
      BY <2>1, <2>2, <2>3
  <1>2. \A t, u \in Tasks : (task'[t].dst = "copying" /\ task'[u].dst = "copying" /\ task'[t].dsto = task'[u].dsto)
                          => t = u
    BY DEF DeriveInv
  <1>3. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => sto'[s].st = "allocating"
    BY DEF DeriveInv
  <1> QED
    BY <1>1, <1>2, <1>3 DEF DeriveInv

(* A step whose tasks change only in fields other than their derivation's,  *)
(* none of them back to free, and that keeps the storages.                  *)
LEMMA DeriveTaskFields ==
  ASSUME DeriveInv, UNCHANGED sto,
         \A t \in Tasks : /\ task'[t].dst = task[t].dst /\ task'[t].dsto = task[t].dsto
                         /\ task'[t].dkey = task[t].dkey /\ task'[t].owner = task[t].owner
                         /\ (task[t].st # "free" => task'[t].st # "free")
  PROVE  DeriveInv'
  <1>1. \A t \in Tasks : task[t].dst = "copying" => task[t].st # "free"
    BY DEF DeriveInv
  <1> QED
    BY <1>1, DeriveFrame

(* A step that keeps the tasks and only frees, adds or changes storages     *)
(* other than those held for derivations, holding none for one.            *)
LEMMA DeriveStorages ==
  ASSUME DeriveInv, UNCHANGED task,
         \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s],
         \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
  PROVE  DeriveInv'
  BY DeriveFrame DEF DeriveInv

(* `Settle` keeps every storage held for a derivation: none is retained.    *)
LEMMA DeriveSettle ==
  ASSUME DeriveInv, NEW tens, Settle(tens), UNCHANGED task
  PROVE  DeriveInv'
  <1>1. \A s \in Storages : (sto[s].on /\ sto[s].holder = "derive") => sto'[s] = sto[s]
    BY DEF DeriveInv, Settle
  <1>2. \A s \in Storages : (sto'[s].on /\ sto'[s].holder = "derive") => (sto[s].on /\ sto[s].holder = "derive")
    BY DEF Settle, NoStorage
  <1> QED
    BY <1>1, <1>2, DeriveStorages

LEMMA SessKept ==
  ASSUME SessType, UNCHANGED sess
  PROVE  SessType'
  BY DEF SessType

LEMMA DepKept ==
  ASSUME DepInv, UNCHANGED dep
  PROVE  DepInv'
  BY DEF DepInv

-----------------------------------------------------------------------------
(* The quotas across a step that changes the storages alone: each quota's   *)
(* usage changes by the bytes of the storages it adds and removes.          *)
LEMMA UsageStorages ==
  ASSUME TypeInv, TypeInv', UNCHANGED <<proc, res, lost, ts>>,
         NEW d \in Deployments, NEW g \in Gpus
  PROVE  LET f == [s \in Storages |-> sto[s].size]
             fP == [s \in Storages |-> sto'[s].size]
         IN  /\ SumOf(StoragesOf(d, g), f) \in Nat
             /\ SumOf(StoragesOf(d, g)', fP) \in Nat
             /\ Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat
             /\ Usage(d, g)' + SumOf(StoragesOf(d, g), f) = Usage(d, g) + SumOf(StoragesOf(d, g)', fP)
             /\ DeviceShare(d, g, res, lost) \in Nat /\ DeviceShare(d, g, res, lost)' \in Nat
             /\ DeviceShare(d, g, res, lost)' + SumOf(StoragesOf(d, g), f)
                  = DeviceShare(d, g, res, lost) + SumOf(StoragesOf(d, g)', fP)
  <1> DEFINE f == [s \in Storages |-> sto[s].size]
             fP == [s \in Storages |-> sto'[s].size]
             fW == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
             fWP == [y \in Scopes \X Epochs \X InsideItems |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
             fTs == [i \in Items |-> ts.res[<<g, i>>]]
             fTsP == [i \in Items |-> ts'.res[<<g, i>>]]
  <1>1. fWP = fW /\ fTsP = fTs
    BY DEF WorkerRes, Connected
  <1>2. /\ SumOf(StoragesOf(d, g), f) \in Nat /\ SumOf(StoragesOf(d, g)', fP) \in Nat
        /\ SumOf(Scopes \X Epochs \X InsideItems, fW) \in Nat /\ SumOf(Items, fTs) \in Nat
    BY UsageOfNat, UsageNatP DEF TypeInv, ResType, LostType, TsType, TsRec
  <1>3. Usage(d, g) = SumOf(StoragesOf(d, g), f) + SumOf(Scopes \X Epochs \X InsideItems, fW) + SumOf(Items, fTs)
    BY DEF Usage, UsageOf
  <1>4. Usage(d, g)' = SumOf(StoragesOf(d, g)', fP) + SumOf(Scopes \X Epochs \X InsideItems, fWP) + SumOf(Items, fTsP)
    BY DEF Usage, UsageOf
  <1>5. DeviceShare(d, g, res, lost)' + SumOf(StoragesOf(d, g), f)
          = DeviceShare(d, g, res, lost) + SumOf(StoragesOf(d, g)', fP)
    <2> DEFINE fA == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)]
               fAP == [y \in Scopes \X Epochs \X Items |-> WorkerRes(d, y[1], y[2], <<g, y[3]>>, res, lost)']
    <2>1. fAP = fA
      BY DEF WorkerRes, Connected
    <2>2. SumOf(Scopes \X Epochs \X Items, fA) \in Nat
      BY WorkerSumNat DEF TypeInv, ResType, LostType
    <2>3. DeviceShare(d, g, res, lost) = SumOf(StoragesOf(d, g), f) + SumOf(Scopes \X Epochs \X Items, fA)
          /\ DeviceShare(d, g, res, lost)' = SumOf(StoragesOf(d, g)', fP) + SumOf(Scopes \X Epochs \X Items, fAP)
      BY DEF DeviceShare
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3
  <1>6. DeviceShare(d, g, res, lost) \in Nat /\ DeviceShare(d, g, res, lost)' \in Nat
    BY ShareNat, ShareNatP DEF TypeInv, ResType, LostType
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6

(* The storages of a quota once a step adds storage s to them.               *)
LEMMA StoSumAdd ==
  ASSUME StoType, StoType', NEW d \in Deployments, NEW g \in Gpus, NEW s \in Storages,
         s \notin StoragesOf(d, g), StoragesOf(d, g)' = StoragesOf(d, g) \cup {s},
         \A t \in StoragesOf(d, g) : sto'[t].size = sto[t].size
  PROVE  SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size])
           = sto'[s].size + SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size])
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
  <1>1. IsFiniteSet(S)
    BY QuotaFiniteness
  <1>2. \A t \in S \cup {s} : fP[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>3. SumOf(S \cup {s}, fP) = fP[s] + SumOf(S, fP)
    BY <1>1, <1>2, SumOfAdd
  <1>4. \A t \in S : fP[t] \in Nat /\ fP[t] = f[t]
    BY <1>2 DEF StoragesOf
  <1>5. SumOf(S, fP) = SumOf(S, f)
    BY <1>1, <1>4, SumOfEq
  <1> QED
    BY <1>3, <1>5

(* The storages of a quota once a step resizes storage s of them.            *)
LEMMA StoSumResize ==
  ASSUME StoType, StoType', NEW d \in Deployments, NEW g \in Gpus, NEW s \in StoragesOf(d, g),
         StoragesOf(d, g)' = StoragesOf(d, g),
         \A t \in StoragesOf(d, g) \ {s} : sto'[t].size = sto[t].size
  PROVE  SumOf(StoragesOf(d, g)', [t \in Storages |-> sto'[t].size]) + sto[s].size
           = SumOf(StoragesOf(d, g), [t \in Storages |-> sto[t].size]) + sto'[s].size
  <1> DEFINE f == [t \in Storages |-> sto[t].size]
             fP == [t \in Storages |-> sto'[t].size]
             S == StoragesOf(d, g)
  <1>1. IsFiniteSet(S) /\ IsFiniteSet(S \ {s})
    <2>1. IsFiniteSet(S)
      BY QuotaFiniteness
    <2>2. (S \ {s}) \subseteq S
      OBVIOUS
    <2> QED
      BY <2>1, <2>2, FS_Subset
  <1>2. \A t \in S : fP[t] \in Nat /\ f[t] \in Nat
    BY DEF StoType, StoRec, StoragesOf
  <1>0. s \in S
    OBVIOUS
  <1>3. SumOf(S, fP) = fP[s] + SumOf(S \ {s}, fP) /\ SumOf(S, f) = f[s] + SumOf(S \ {s}, f)
    <2>1. \A x \in S : fP[x] \in Nat
      BY <1>2
    <2>2. \A x \in S : f[x] \in Nat
      BY <1>2
    <2>3. SumOf(S, fP) = fP[s] + SumOf(S \ {s}, fP)
      <3> HIDE DEF fP, S
      <3> QED
        BY <1>0, <1>1, <2>1, SumOfRemove
    <2>4. SumOf(S, f) = f[s] + SumOf(S \ {s}, f)
      <3> HIDE DEF f, S
      <3> QED
        BY <1>0, <1>1, <2>2, SumOfRemove
    <2> QED
      BY <2>3, <2>4
  <1>4. SumOf(S \ {s}, fP) = SumOf(S \ {s}, f) /\ SumOf(S \ {s}, f) \in Nat
    <2>1. \A x \in S \ {s} : fP[x] \in Nat /\ fP[x] = f[x]
      BY <1>2 DEF StoragesOf
    <2>2. \A x \in S \ {s} : f[x] \in Nat
      BY <1>2
    <2> HIDE DEF f, fP, S
    <2> QED
      BY <1>1, <2>1, <2>2, SumOfEq, SumOfNat
  <1>5. f[s] = sto[s].size /\ fP[s] = sto'[s].size /\ f[s] \in Nat /\ fP[s] \in Nat
    BY <1>2 DEF StoragesOf
  <1>6. SumOf(StoragesOf(d, g)', fP) = SumOf(S, fP) /\ SumOf(S \ {s}, fP) \in Nat
    BY <1>4
  <1> QED
    BY <1>3, <1>4, <1>5, <1>6

(* A quota that admits what a step adds to its storages holds its usage     *)
(* after the step.                                                          *)
LEMMA FitsAdmitted ==
  ASSUME TypeInv, TypeInv', QuotaBound, UNCHANGED <<proc, res, lost, ts, limits>>,
         NEW d \in Deployments, NEW g \in Gpus, NEW add \in Nat, NEW freed \in Nat,
         Usage(d, g)' + freed <= Usage(d, g) + add,
         HasLimit(d, g) => Usage(d, g) + add <= Limit(d, g) + freed
  PROVE  Fits(d, g)'
  <1> SUFFICES ASSUME HasLimit(d, g)' PROVE Usage(d, g)' <= Limit(d, g)'
    BY DEF Fits
  <1>1. HasLimit(d, g) /\ Limit(d, g)' = Limit(d, g) /\ Limit(d, g) \in Nat
    BY LimitNat DEF HasLimit, Limit, Stated, TypeInv
  <1>2. Usage(d, g) \in Nat /\ Usage(d, g)' \in Nat
    BY UsageNat, UsageNatP
  <1> QED
    BY <1>1, <1>2

-----------------------------------------------------------------------------
(* The rooms. What the server counts on a GPU is every deployment's share   *)
(* and the Transfer Server's reservations: a step keeps a calibrated room's *)
(* bound when no share and no Transfer Server reservation on the GPU grows, *)
(* and a step that grows one is admitted against the room.                 *)
LEMMA DeviceOfNat ==
  ASSUME StoType, NEW g \in Gpus,
         NEW res1 \in [Procs -> [Slots -> Nat]],
         NEW lost1 \in [Deployments \X Scopes \X Epochs -> [Slots -> Nat]],
         NEW tsres \in [Slots -> Nat]
  PROVE  /\ SumOf(Deployments, [d \in Deployments |-> DeviceShare(d, g, res1, lost1)]) \in Nat
         /\ SumOf(Items, [i \in Items |-> tsres[<<g, i>>]]) \in Nat
         /\ DeviceUsageOf(g, res1, lost1, tsres) \in Nat
  <1>1. SumOf(Deployments, [d \in Deployments |-> DeviceShare(d, g, res1, lost1)]) \in Nat
    <2>1. \A d \in Deployments : [d0 \in Deployments |-> DeviceShare(d0, g, res1, lost1)][d] \in Nat
      BY ShareNat
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1>2. SumOf(Items, [i \in Items |-> tsres[<<g, i>>]]) \in Nat
    <2>1. \A i \in Items : [j \in Items |-> tsres[<<g, j>>]][i] \in Nat
      BY DEF Slots
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1> QED
    BY <1>1, <1>2 DEF DeviceUsageOf

LEMMA DeviceNat ==
  ASSUME TypeInv, NEW g \in Gpus
  PROVE  DeviceUsage(g) \in Nat
  BY DeviceOfNat DEF TypeInv, ResType, LostType, TsType, TsRec, DeviceUsage

LEMMA DeviceNatP ==
  ASSUME TypeInv', NEW g \in Gpus
  PROVE  /\ SumOf(Deployments, [d \in Deployments |-> DeviceShare(d, g, res, lost)']) \in Nat
         /\ SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) \in Nat
         /\ DeviceUsage(g)' \in Nat
  <1>1. SumOf(Deployments, [d \in Deployments |-> DeviceShare(d, g, res, lost)']) \in Nat
    <2>1. \A d \in Deployments : [d0 \in Deployments |-> DeviceShare(d0, g, res, lost)'][d] \in Nat
      BY ShareNatP
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1>2. SumOf(Items, [i \in Items |-> ts'.res[<<g, i>>]]) \in Nat
    <2>1. \A i \in Items : [j \in Items |-> ts'.res[<<g, j>>]][i] \in Nat
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfNat DEF WellFormed
  <1> QED
    BY <1>1, <1>2 DEF DeviceUsage, DeviceUsageOf

LEMMA DeviceKept ==
  ASSUME DeviceInv, UNCHANGED <<sto, proc, res, lost, ts, room>>
  PROVE  DeviceInv'
  BY DEF DeviceInv, RoomType, DeviceBound, DeviceFits, DeviceUsage, DeviceUsageOf, DeviceShare,
         StoragesOf, WorkerRes, Connected

LEMMA OutsideKept ==
  ASSUME OutsideInv, UNCHANGED <<proc, res, lost, outsideLimits>>
  PROVE  OutsideInv'
  BY DEF OutsideInv, OutsideLimitsType, OutsideBound, OutsideFits, OutsideUsage, OutsideUsageOf,
         NoLostOutside, WorkerRes, Connected

LEMMA OutsideNat ==
  ASSUME TypeInv, NEW d \in Deployments, NEW g \in Gpus
  PROVE  OutsideUsage(d, g) \in Nat
  <1>1. OutsideItems \in SUBSET Items
    BY Assumptions DEF WellFormed
  <1> QED
    BY <1>1, WorkerSumNat DEF TypeInv, ResType, LostType, OutsideUsage, OutsideUsageOf

LEMMA OutsideNatP ==
  ASSUME TypeInv', NEW d \in Deployments, NEW g \in Gpus
  PROVE  OutsideUsage(d, g)' \in Nat
  <1>1. OutsideItems \in SUBSET Items
    BY Assumptions DEF WellFormed
  <1> QED
    BY <1>1, WorkerSumNatP DEF TypeInv, OutsideUsage, OutsideUsageOf

LEMMA OutsideMonotone ==
  ASSUME TypeInv, TypeInv', OutsideInv, UNCHANGED outsideLimits, NoLostOutside',
         \A d \in Deployments, g \in Gpus : OutsideUsage(d, g)' <= OutsideUsage(d, g)
  PROVE  OutsideInv'
  <1>1. OutsideLimitsType'
    BY DEF OutsideInv, OutsideLimitsType
  <1>2. OutsideBound'
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus, outsideLimits'[<<d, g>>] > 0
                 PROVE  OutsideUsage(d, g)' <= outsideLimits'[<<d, g>>]
      BY DEF OutsideBound, OutsideFits
    <2>1. OutsideUsage(d, g) <= outsideLimits[<<d, g>>] /\ outsideLimits[<<d, g>>] \in Nat
      BY DEF OutsideInv, OutsideLimitsType, OutsideBound, OutsideFits
    <2>2. OutsideUsage(d, g) \in Nat /\ OutsideUsage(d, g)' \in Nat
      BY OutsideNat, OutsideNatP
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>1, <1>2 DEF OutsideInv

LEMMA OutsideSame ==
  ASSUME TypeInv, TypeInv', OutsideInv, UNCHANGED <<lost, outsideLimits>>,
         \A d \in Deployments, g \in Gpus : OutsideUsage(d, g)' = OutsideUsage(d, g)
  PROVE  OutsideInv'
  <1>1. NoLostOutside'
    BY DEF OutsideInv, NoLostOutside
  <1>2. \A d \in Deployments, g \in Gpus : OutsideUsage(d, g)' <= OutsideUsage(d, g)
    <2> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                 PROVE  OutsideUsage(d, g)' <= OutsideUsage(d, g)
      OBVIOUS
    <2>1. OutsideUsage(d, g) \in Nat
      BY OutsideNat
    <2> QED
      BY <2>1
  <1> QED
    BY <1>1, <1>2, OutsideMonotone

(* A step that keeps the rooms keeps their bounds when every calibrated     *)
(* room holds what the server counts on its GPU after the step.            *)
LEMMA DeviceEach ==
  ASSUME DeviceInv, UNCHANGED room,
         \A g \in Gpus : room[g].on => DeviceUsage(g)' <= room[g].bytes
  PROVE  DeviceInv'
  BY DEF DeviceInv, RoomType, DeviceBound, DeviceFits

(* What the server counts on g does not grow when no deployment's share of *)
(* g and no Transfer Server reservation on g grows.                        *)
LEMMA DeviceLe ==
  ASSUME TypeInv, TypeInv', NEW g \in Gpus,
         \A d \in Deployments : DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost),
         \A i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
  PROVE  DeviceUsage(g)' <= DeviceUsage(g)
  <1> DEFINE f == [d \in Deployments |-> DeviceShare(d, g, res, lost)]
             fP == [d \in Deployments |-> DeviceShare(d, g, res, lost)']
             t == [i \in Items |-> ts.res[<<g, i>>]]
             tP == [i \in Items |-> ts'.res[<<g, i>>]]
  <1>1. SumOf(Deployments, fP) <= SumOf(Deployments, f)
    <2>1. \A d \in Deployments : fP[d] \in Nat /\ f[d] \in Nat /\ fP[d] <= f[d]
      BY ShareNat, ShareNatP DEF TypeInv, ResType, LostType
    <2> QED
      BY <2>1, Assumptions, SumOfLe DEF WellFormed
  <1>2. SumOf(Items, tP) <= SumOf(Items, t)
    <2>1. \A i \in Items : tP[i] \in Nat /\ t[i] \in Nat /\ tP[i] <= t[i]
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfLe DEF WellFormed
  <1>3. /\ SumOf(Deployments, f) \in Nat /\ SumOf(Items, t) \in Nat
        /\ SumOf(Deployments, fP) \in Nat /\ SumOf(Items, tP) \in Nat
    BY DeviceOfNat, DeviceNatP DEF TypeInv, ResType, LostType, TsType, TsRec
  <1> QED
    BY <1>1, <1>2, <1>3 DEF DeviceUsage, DeviceUsageOf

LEMMA DeviceEq ==
  ASSUME TypeInv, TypeInv', NEW g \in Gpus,
         \A d \in Deployments : DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost),
         \A i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
  PROVE  DeviceUsage(g)' = DeviceUsage(g)
  <1> DEFINE f == [d \in Deployments |-> DeviceShare(d, g, res, lost)]
             fP == [d \in Deployments |-> DeviceShare(d, g, res, lost)']
             t == [i \in Items |-> ts.res[<<g, i>>]]
             tP == [i \in Items |-> ts'.res[<<g, i>>]]
  <1>1. SumOf(Deployments, fP) = SumOf(Deployments, f)
    <2>1. \A d \in Deployments : fP[d] \in Nat /\ fP[d] = f[d]
      BY ShareNatP
    <2> QED
      BY <2>1, Assumptions, SumOfEq DEF WellFormed
  <1>2. SumOf(Items, tP) = SumOf(Items, t)
    <2>1. \A i \in Items : tP[i] \in Nat /\ tP[i] = t[i]
      BY DEF TypeInv, TsType, TsRec, Slots
    <2> QED
      BY <2>1, Assumptions, SumOfEq DEF WellFormed
  <1> QED
    BY <1>1, <1>2 DEF DeviceUsage, DeviceUsageOf

LEMMA DeviceMonotone ==
  ASSUME TypeInv, TypeInv', DeviceInv, UNCHANGED room,
         \A d \in Deployments, g \in Gpus : DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost),
         \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
  PROVE  DeviceInv'
  <1> SUFFICES ASSUME NEW g \in Gpus, room[g].on PROVE DeviceUsage(g)' <= room[g].bytes
    BY DeviceEach
  <1>2. DeviceUsage(g)' <= DeviceUsage(g)
    BY DeviceLe
  <1>3. DeviceUsage(g) <= room[g].bytes /\ room[g].bytes \in Nat
    BY DEF DeviceInv, DeviceBound, DeviceFits, RoomType
  <1> QED
    BY <1>2, <1>3, DeviceNat, DeviceNatP

LEMMA DeviceSame ==
  ASSUME TypeInv, TypeInv', DeviceInv, UNCHANGED room,
         \A d \in Deployments, g \in Gpus : DeviceShare(d, g, res, lost)' = DeviceShare(d, g, res, lost),
         \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] = ts.res[<<g, i>>]
  PROVE  DeviceInv'
  <1> SUFFICES ASSUME NEW g \in Gpus, room[g].on PROVE DeviceUsage(g)' <= room[g].bytes
    BY DeviceEach
  <1>2. DeviceUsage(g)' = DeviceUsage(g)
    BY DeviceEq
  <1> QED
    BY <1>2 DEF DeviceInv, DeviceBound, DeviceFits

(* The quotas and the rooms across a step under which no quota's usage, no  *)
(* deployment's share of a GPU and no Transfer Server reservation grows,    *)
(* and no limit is lowered.                                                 *)
LEMMA BoundsMonotone ==
  ASSUME TypeInv, TypeInv', QuotaBound, DeviceInv, UNCHANGED room,
         \A d \in Deployments, g \in Gpus :
            /\ Usage(d, g)' <= Usage(d, g)
            /\ Stated(d, g, limits') \subseteq Stated(d, g, limits)
            /\ DeviceShare(d, g, res, lost)' <= DeviceShare(d, g, res, lost),
         \A g \in Gpus, i \in Items : ts'.res[<<g, i>>] <= ts.res[<<g, i>>]
  PROVE  QuotaBound' /\ DeviceInv'
  <1>1. QuotaBound'
    BY QuotaMonotone
  <1>2. DeviceInv'
    BY DeviceMonotone
  <1> QED
    BY <1>1, <1>2

-----------------------------------------------------------------------------
(* Initiation: Init implies IndInv.                                         *)
THEOREM InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1> USE Assumptions DEF Init, WellFormed, Design
  <1>1. TypeInv
    <2>1. DepType /\ HconnType /\ ProcType /\ ShotType
      BY DEF DepType, DepRec, HconnType, ProcType, ProcRec, ShotType
    <2>2. TenType /\ StoType
      BY NoTensorType, NoStorageType DEF TenType, StoType
    <2>3. LimitsType /\ ResType /\ LostType /\ WonlyType /\ SessType
      BY NoSessionType DEF LimitsType, ResType, LostType, WonlyType, SessType
    <2>4. TsType /\ TaskType /\ RsType
      BY NoTaskType DEF TsType, TsRec, TaskType, RsType, RsRec
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4 DEF TypeInv
  <1>2. ProcInv
    BY DEF ProcInv
  <1>3. TensorInv
    BY DEF TensorInv, NoTensor, NoStorage
  <1>4. TaskInv
    BY DEF TaskInv, NoTask
  <1>5. ReservedLive
    BY DEF ReservedLive
  <1>6. QuotaBound
    BY DEF QuotaBound, Fits, HasLimit, Stated
  <1>7. DeriveInv
    BY DEF DeriveInv, NoTask, NoStorage
  <1>8. DepInv
    BY DEF DepInv
  <1>9. DeviceInv
    BY DEF DeviceInv, RoomType, DeviceBound, DeviceFits
  <1>10. OutsideInv
    <2>1. OutsideLimitsType
      BY DEF OutsideLimitsType
    <2>2. OutsideBound
      <3> SUFFICES ASSUME NEW d \in Deployments, NEW g \in Gpus
                   PROVE  OutsideFits(d, g)
        BY DEF OutsideBound
      <3>1. outsideLimits[<<d, g>>] = 0
        OBVIOUS
      <3> QED
        BY <3>1 DEF OutsideFits
    <2>3. NoLostOutside
      BY DEF NoLostOutside, Slots
    <2> QED
      BY <2>1, <2>2, <2>3 DEF OutsideInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv, CoreInv

-----------------------------------------------------------------------------
(* Safety from IndInv: TypeOK and the invariants of S1 to S4 and S8 to S10 *)
(* (QuotaBound, OneWriter, ReservedLive, TaskEnd, Layout, DeriveHidden,     *)
(* DeviceBound).                                                            *)
THEOREM InvSafe == IndInv => TypeOK /\ Safety
  <1> SUFFICES ASSUME IndInv PROVE TypeOK /\ Safety
    OBVIOUS
  <1>1. TypeOK
    <2>1. rs.st \in {"none", "pending", "agreed"}
      BY DEF IndInv, CoreInv, TypeInv, RsType, RsRec
    <2>2. ts.st \in {"down", "up"}
      BY DEF IndInv, CoreInv, TypeInv, TsType, TsRec
    <2>3. \A p \in Procs : proc[p].st \in {"idle", "launched", "connected", "closed", "gone"}
      BY DEF IndInv, CoreInv, TypeInv, ProcType, ProcRec
    <2>4. \A p \in Procs : shot[p] \in {"none", "killing", "done", "failed"}
      BY DEF IndInv, CoreInv, TypeInv, ShotType
    <2>5. \A s \in Storages : sto[s].st \in {"none", "allocating", "allocated", "retained"}
      BY DEF IndInv, CoreInv, TypeInv, StoType, StoRec
    <2>6. \A t \in Tasks : task[t].st \in {"free", "run", "lost", "done", "orphan"}
      BY DEF IndInv, CoreInv, TypeInv, TaskType, TaskRec
    <2>7. \A t \in Tasks : task[t].dst \in {"none", "copying", "published", "failed"}
      BY DEF IndInv, CoreInv, TypeInv, TaskType, TaskRec
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7 DEF TypeOK
  <1>2. QuotaBound /\ ReservedLive /\ DeviceBound /\ OutsideBound /\ NoLostOutside
    BY DEF IndInv, CoreInv, DeviceInv, OutsideInv
  <1>3. TaskEnd
    BY DEF IndInv, CoreInv, TaskInv, TaskEnd
  <1>4. OneWriter
    <2> SUFFICES ASSUME NEW id \in Ids, Exists(id)
                 PROVE  Cardinality({q \in ten[id].wrote : proc[q].alive}) <= 1
      BY DEF OneWriter
    <2>1. \A q1, q2 \in {q \in ten[id].wrote : proc[q].alive} : q1 = q2
      BY DEF IndInv, CoreInv, TensorInv, Exists
    <2> QED
      BY <2>1, AtMostOne
  <1>5. Layout
    BY DEF IndInv, CoreInv, TensorInv, Layout, WithinStorage, OwnStorage, ExclusiveAlone, StorageHeld, Exists
  (* A tensor lies in a retained storage; a derivation's storage is still   *)
  (* allocating.                                                            *)
  <1>6. DeriveHidden
    BY DEF IndInv, CoreInv, TensorInv, DeriveInv, DeriveHidden, Exists
  <1>7. PublishedReadable
    BY DEF IndInv, DepInv, PublishedReadable, Private
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Safety
=============================================================================
