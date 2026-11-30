--------------------------- MODULE StorePacingProps ---------------------------
(***************************************************************************)
(* Properties and reachability witnesses of `StorePacing`:                 *)
(*                                                                         *)
(*   SP1 `BudgetBounded`: in-flight host-tier store bytes never exceed     *)
(*       `Max(BlockBytes, CopyBudget)` (allowing a single block to make    *)
(*       progress when `BlockBytes > CopyBudget`).                         *)
(*   SP2 `InFlightExact`: `inFlightBytes` equals                           *)
(*       `Cardinality(inFlightKeys) * BlockBytes`, and `inFlightKeys`      *)
(*       partitions cleanly across active store waves and copies with zero *)
(*       byte drift or duplicate submission.                               *)
(*   SP3 `NoEvictWhileStoring`: every in-flight store key still holds its  *)
(*       device copy (`dev`), and no queued `Evict` intersects `storing`.  *)
(*   SP4 `CarrierAndWaveBounded`: `batchesInFlight <= QueueDepth` and      *)
(*       every `Store` request in `sq` has `1 <= |keys| <= MaxWave`.       *)
(*   SP5 `Progress`: under `FairSpec`, every offered block completes its   *)
(*       store (`k \notin storing`) and every reclaimed block (including   *)
(*       one deferred in `behindStores`) is evicted from `dev`.            *)
(***************************************************************************)
EXTENDS StorePacing

AllReqs ==
    [t : {"store"}, keys : SUBSET Keys]
    \cup [t : {"finish"}, keys : SUBSET Keys, ok : BOOLEAN]
    \cup [t : {"evict"}, keys : SUBSET Keys]

TypeOK ==
    /\ dev \subseteq Keys
    /\ host \subseteq Keys
    /\ offered \subseteq Keys
    /\ failed \subseteq Keys
    /\ retried \in BOOLEAN
    /\ reclaimed \subseteq Keys
    /\ pendingQ \in Seq(Keys)
    /\ storing \subseteq Keys
    /\ inFlightKeys \subseteq Keys
    /\ inFlightBytes \in Nat
    /\ behindStores \subseteq Keys
    /\ sq \in Seq(AllReqs)
    /\ uncarried \subseteq SUBSET Keys
    /\ carried \subseteq SUBSET Keys
    /\ pendingCarrier \in BOOLEAN
    /\ batchesInFlight \in Nat

\* SP1: in-flight host store bytes obey the copy_budget cap.
BudgetBounded == inFlightBytes <= BudgetCap

\* SP2: tracked in-flight store bytes match the exact cardinality of in-flight keys,
\* which are disjoint from `pendingQ` and form `storing \ Elems(pendingQ)`.
InFlightExact ==
    /\ inFlightBytes = Cardinality(inFlightKeys) * BlockBytes
    /\ inFlightKeys \cap Elems(pendingQ) = {}
    /\ storing = inFlightKeys \cup Elems(pendingQ)

\* SP3: no block is evicted from device memory while a host-tier store is queued
\* or in flight for it (`behind_stores` ordering).
NoEvictWhileStoring ==
    /\ storing \subseteq dev
    /\ \A i \in 1..Len(sq) : sq[i].t = "evict" => sq[i].keys \cap storing = {}

\* SP4: carrier/real batches respect QueueDepth and Store waves respect MaxWave.
CarrierAndWaveBounded ==
    /\ batchesInFlight <= QueueDepth
    /\ \A i \in 1..Len(sq) :
          sq[i].t = "store" =>
             Cardinality(sq[i].keys) >= 1 /\ Cardinality(sq[i].keys) <= MaxWave

Safety == BudgetBounded /\ InFlightExact /\ NoEvictWhileStoring /\ CarrierAndWaveBounded

\* SP5: liveness under FairSpec (checked by `LIVE=1 tlc.sh`).
Progress ==
    /\ \A k \in Keys : (k \in offered) ~> (k \notin storing)
    /\ \A k \in Keys : (k \in reclaimed) ~> (k \notin dev)

-----------------------------------------------------------------------------
(* Reachability witnesses (each violated by TLC under the design).         *)

NoMultiWave == ~(inFlightBytes > 0 /\ pendingQ # <<>>)
NoBehindStore == behindStores = {}
NoCoalescedCarrier == ~(pendingCarrier /\ Cardinality(uncarried) >= 2)
NoReoffer == ~retried
NoAllStored == host # Keys

=============================================================================
