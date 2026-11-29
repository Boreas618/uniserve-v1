------------------------- MODULE ResourceOwnership -------------------------
(* Formal model of EvoServe's unified backend resource ownership spine
   (`artifacts/ownership/code-quality/OWNERSHIP-ARCHITECTURE.md`):

   1. Owned-at-Birth VMM Handles & Transactional Multi-Step Transitions
      (`OwnedAllocationHandle`, `ReservedAddress`, `MappedChunk`,
      `SegmentedMapping`, `VirtualPool`): driver allocation/mapping state
      stays synchronized with host tracking and quota across arbitrary
      mid-transition driver failures and rollbacks.
   2. Backing-Coupled `Lender::keeping(Arc<Backing>)`, Non-Destructive
      `Communicator::try_destroy(self) -> Result<(), (Self, Error)>`, and
      `Pending<T>` drop-parking (`reclaim::park`): live leases and in-flight
      GPU work keep backing memory alive (NoBackingUAF, InFlightLeased), and
      once the owner drops and all leases drain the backing is always freed
      (NoPermanentLeak).

   Each defect class is switched on by name in `Hazards`. *)

EXTENDS FiniteSets, Integers

CONSTANTS
    Chunks,     \* finite set of VMM chunk addresses
    Leases,     \* finite set of lease identities
    Hazards     \* subset of named defect switches (empty for the design)

VARIABLES
    (* --- VMM Transactional State --- *)
    drvAlloc,       \* count of live CUmemGenericAllocationHandles at CUDA driver
    drvMapped,      \* subset of Chunks currently mapped at CUDA driver
    hostMapped,     \* subset of Chunks host tracking believes are mapped
    hostQuota,      \* quota units currently charged on host
    tx,             \* "idle" | "alloc_done" | "map_done" | "unmap_done"
    txChunk,        \* chunk currently undergoing a multi-step transition
    doubleUnmap,    \* TRUE if cuMemUnmap was ever called on an unmapped chunk

    (* --- Lender::keeping / try_destroy / Pending<T> State --- *)
    ownerAlive,     \* TRUE while the owning handle (Communicator/GraphPool/Scratch) lives
    backingAlive,   \* TRUE while backing memory (Arc<Team>/Allocator) remains mapped
    backingLeaked,  \* TRUE if ManuallyDrop permanently suppressed backing drop
    leases,         \* subset of Leases currently live (held by callers or reclaim::park)
    inFlight,       \* subset of Leases referenced by in-flight GPU work
    droppedEarly,   \* TRUE if a Pending<T> dropped a lease while its GPU work was in flight
    everRolledBack, \* witness flag: a partial map rolled back cleanly
    everParkedDrain \* witness flag: owner dropped while leased, then backing freed after drain

vars == <<
    drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
    ownerAlive, backingAlive, backingLeaked, leases, inFlight, droppedEarly,
    everRolledBack, everParkedDrain
>>

H(name) == name \in Hazards

(* ========================================================================= *)
(* Initial State                                                             *)
(* ========================================================================= *)

Init ==
    /\ drvAlloc = 0
    /\ drvMapped = {}
    /\ hostMapped = {}
    /\ hostQuota = 0
    /\ tx = "idle"
    /\ txChunk = CHOOSE c \in Chunks : TRUE
    /\ doubleUnmap = FALSE
    /\ ownerAlive = TRUE
    /\ backingAlive = TRUE
    /\ backingLeaked = FALSE
    /\ leases = {}
    /\ inFlight = {}
    /\ droppedEarly = FALSE
    /\ everRolledBack = FALSE
    /\ everParkedDrain = FALSE

(* ========================================================================= *)
(* Part 1: VMM Transactional Map / Rollback / Release (MappedChunk, Pool)    *)
(* ========================================================================= *)

(* Step 1a: Begin mapping an unmapped chunk: cuMemCreate succeeds -> OwnedAllocationHandle. *)
VmmBeginAlloc(c) ==
    /\ tx = "idle"
    /\ c \in Chunks \ hostMapped
    /\ c \notin drvMapped
    /\ drvAlloc' = drvAlloc + 1
    /\ hostQuota' = hostQuota + 1
    /\ tx' = "alloc_done"
    /\ txChunk' = c
    /\ UNCHANGED <<drvMapped, hostMapped, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* Step 1b: cuMemMap fails -> OwnedAllocationHandle drops (cuMemRelease) and quota restores.
   Hazard BareHandleLeak omits OwnedAllocationHandle drop, leaking CUmemGenericAllocationHandle. *)
VmmAllocFailRollback ==
    /\ tx = "alloc_done"
    /\ IF H("BareHandleLeak")
       THEN UNCHANGED drvAlloc
       ELSE drvAlloc' = drvAlloc - 1
    /\ hostQuota' = hostQuota - 1
    /\ tx' = "idle"
    /\ everRolledBack' = TRUE
    /\ UNCHANGED <<drvMapped, hostMapped, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everParkedDrain>>

(* Step 1c: cuMemMap succeeds -> MappedChunk guard holds mapped VA + handle. *)
VmmMapOk ==
    /\ tx = "alloc_done"
    /\ drvMapped' = drvMapped \cup {txChunk}
    /\ tx' = "map_done"
    /\ UNCHANGED <<drvAlloc, hostMapped, hostQuota, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* Step 1d: grant/remap succeeds -> MappedChunk::commit records hostMapped atomically. *)
VmmMapCommit ==
    /\ tx = "map_done"
    /\ hostMapped' = hostMapped \cup {txChunk}
    /\ tx' = "idle"
    /\ UNCHANGED <<drvAlloc, drvMapped, hostQuota, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* Step 1e: grant/remap fails after cuMemMap -> MappedChunk drops (unmap + release + quota).
   Hazard PartialMapNoRollback omits the RAII rollback, leaking the driver mapping & handle. *)
VmmMapFailRollback ==
    /\ tx = "map_done"
    /\ IF H("PartialMapNoRollback")
       THEN /\ UNCHANGED <<drvAlloc, drvMapped>>
            /\ hostQuota' = hostQuota - 1
       ELSE /\ drvMapped' = drvMapped \ {txChunk}
            /\ drvAlloc' = drvAlloc - 1
            /\ hostQuota' = hostQuota - 1
    /\ tx' = "idle"
    /\ everRolledBack' = TRUE
    /\ UNCHANGED <<hostMapped, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everParkedDrain>>

(* Step 1f: Release / suspend a host-tracked chunk: cuMemUnmap may fail BEFORE mutation, or
   succeed and move to unmap_done.
   Hazard MutateBeforeDriver removes c from hostMapped even when cuMemUnmap fails. *)
VmmUnmapFail(c) ==
    /\ tx = "idle"
    /\ c \in hostMapped
    /\ IF H("MutateBeforeDriver")
       THEN /\ hostMapped' = hostMapped \ {c}
            /\ hostQuota' = hostQuota - 1
       ELSE UNCHANGED <<hostMapped, hostQuota>>
    /\ UNCHANGED <<drvAlloc, drvMapped, tx, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

VmmUnmapOk(c) ==
    /\ tx = "idle"
    /\ c \in hostMapped
    /\ IF c \in drvMapped
       THEN /\ drvMapped' = drvMapped \ {c}
            /\ UNCHANGED doubleUnmap
       ELSE /\ doubleUnmap' = TRUE
            /\ UNCHANGED drvMapped
    /\ tx' = "unmap_done"
    /\ txChunk' = c
    /\ UNCHANGED <<drvAlloc, hostMapped, hostQuota,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* Step 1g: cuMemRelease succeeds after cuMemUnmap -> host tracking & quota update. *)
VmmReleaseOk ==
    /\ tx = "unmap_done"
    /\ drvAlloc' = IF drvAlloc > 0 THEN drvAlloc - 1 ELSE 0
    /\ hostMapped' = hostMapped \ {txChunk}
    /\ hostQuota' = IF hostQuota > 0 THEN hostQuota - 1 ELSE 0
    /\ tx' = "idle"
    /\ UNCHANGED <<drvMapped, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* Step 1h: cuMemRelease fails after cuMemUnmap ALREADY succeeded:
   Design updates hostMapped & hostQuota immediately because cuMemUnmap already unmapped it
   (and OwnedAllocationHandle/driver already released or cannot be double-unmapped).
   Hazard DropAfterUnmapError propagates `?` before updating hostMapped, inviting double-unmap. *)
VmmReleaseFailAfterUnmap ==
    /\ tx = "unmap_done"
    /\ IF H("DropAfterUnmapError")
       THEN /\ drvAlloc' = IF drvAlloc > 0 THEN drvAlloc - 1 ELSE 0
            /\ UNCHANGED <<hostMapped, hostQuota>>
       ELSE /\ drvAlloc' = IF drvAlloc > 0 THEN drvAlloc - 1 ELSE 0
            /\ hostMapped' = hostMapped \ {txChunk}
            /\ hostQuota' = IF hostQuota > 0 THEN hostQuota - 1 ELSE 0
    /\ tx' = "idle"
    /\ UNCHANGED <<drvMapped, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, inFlight,
                   droppedEarly, everRolledBack, everParkedDrain>>

(* ========================================================================= *)
(* Part 2: Lender::keeping, try_destroy, and Pending<T> Drop-Parking         *)
(* ========================================================================= *)

(* Mint a Lease from the live owner and launch GPU work holding it (`Pending<T>`). *)
GrantAndLaunch(l) ==
    /\ ownerAlive
    /\ l \in Leases \ leases
    /\ leases' = leases \cup {l}
    /\ inFlight' = inFlight \cup {l}
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, droppedEarly,
                   everRolledBack, everParkedDrain>>

(* GPU passes work for lease l (observed by caller or `reclaim::park`). *)
GpuPass(l) ==
    /\ l \in inFlight
    /\ inFlight' = inFlight \ {l}
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   ownerAlive, backingAlive, backingLeaked, leases, droppedEarly,
                   everRolledBack, everParkedDrain>>

(* Drop a Pending<T> before GPU passes l:
   Design parks l behind its CUDA Point (`reclaim::park`), so l remains in `leases` until
   GpuPass(l). Hazard EarlyLeaseDrop drops l immediately while GPU work is still in flight. *)
DropPendingEarly(l) ==
    /\ l \in inFlight
    /\ IF H("EarlyLeaseDrop")
       THEN /\ leases' = leases \ {l}
            /\ droppedEarly' = TRUE
            /\ backingAlive' = IF ~ownerAlive /\ (leases \ {l}) = {} /\ ~backingLeaked
                               THEN FALSE ELSE backingAlive
            /\ UNCHANGED everParkedDrain
       ELSE UNCHANGED <<leases, droppedEarly, backingAlive, everParkedDrain>>
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   ownerAlive, backingLeaked, inFlight, everRolledBack>>

(* Lease l returns once its GPU work passed. If owner already dropped and l was the last lease,
   Lender::keeping drops the backing cleanly (unless ManuallyDropLeak permanently suppressed it). *)
ReturnLease(l) ==
    /\ l \in leases \ inFlight
    /\ leases' = leases \ {l}
    /\ IF ~ownerAlive /\ (leases \ {l}) = {} /\ ~backingLeaked
       THEN /\ backingAlive' = FALSE
            /\ everParkedDrain' = TRUE
       ELSE /\ UNCHANGED <<backingAlive, everParkedDrain>>
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   ownerAlive, backingLeaked, inFlight, droppedEarly, everRolledBack>>

(* Non-destructive Communicator::try_destroy(self) -> Result<(), (Self, Error)>:
   Succeeds only when `leases = {}` (idle); otherwise returns `(self, Err)` leaving ownerAlive
   and backingAlive intact. Hazard DestructiveDestroy consumes self and frees backing anyway. *)
TryDestroy ==
    /\ ownerAlive
    /\ IF leases = {}
       THEN /\ ownerAlive' = FALSE
            /\ backingAlive' = FALSE
       ELSE IF H("DestructiveDestroy")
            THEN /\ ownerAlive' = FALSE
                 /\ backingAlive' = FALSE
            ELSE UNCHANGED <<ownerAlive, backingAlive>>
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   backingLeaked, leases, inFlight, droppedEarly,
                   everRolledBack, everParkedDrain>>

(* Owner handle drops (e.g. error unwind, GraphPool/Scratch retirement, SymmetricHeap drop):
   - Design (`Lender::keeping`): backing stays alive iff `leases # {}` (last Lease drops it).
   - Hazard `DetachedLender`: backing drops immediately even while `leases # {}` (UAF!).
   - Hazard `ManuallyDropLeak`: if `leases # {}`, permanently leaks backing even after drain. *)
OwnerDrop ==
    /\ ownerAlive
    /\ ownerAlive' = FALSE
    /\ IF leases = {}
       THEN /\ backingAlive' = FALSE
            /\ UNCHANGED backingLeaked
       ELSE IF H("DetachedLender")
            THEN /\ backingAlive' = FALSE
                 /\ UNCHANGED backingLeaked
            ELSE IF H("ManuallyDropLeak")
                 THEN /\ UNCHANGED backingAlive
                      /\ backingLeaked' = TRUE
                 ELSE UNCHANGED <<backingAlive, backingLeaked>>
    /\ UNCHANGED <<drvAlloc, drvMapped, hostMapped, hostQuota, tx, txChunk, doubleUnmap,
                   leases, inFlight, droppedEarly, everRolledBack, everParkedDrain>>

(* ========================================================================= *)
(* Next-State Relation & Specification                                       *)
(* ========================================================================= *)

Next ==
    \/ \E c \in Chunks : VmmBeginAlloc(c) \/ VmmUnmapFail(c) \/ VmmUnmapOk(c)
    \/ VmmAllocFailRollback \/ VmmMapOk \/ VmmMapCommit \/ VmmMapFailRollback
    \/ VmmReleaseOk \/ VmmReleaseFailAfterUnmap
    \/ \E l \in Leases : GrantAndLaunch(l) \/ GpuPass(l) \/ DropPendingEarly(l) \/ ReturnLease(l)
    \/ TryDestroy \/ OwnerDrop

Spec == Init /\ [][Next]_vars

(* ========================================================================= *)
(* Safety Invariants                                                         *)
(* ========================================================================= *)

TypeOK ==
    /\ drvAlloc \in 0..(Cardinality(Chunks) + 1)
    /\ drvMapped \subseteq Chunks
    /\ hostMapped \subseteq Chunks
    /\ hostQuota \in 0..(Cardinality(Chunks) + 1)
    /\ tx \in {"idle", "alloc_done", "map_done", "unmap_done"}
    /\ txChunk \in Chunks
    /\ doubleUnmap \in BOOLEAN
    /\ ownerAlive \in BOOLEAN
    /\ backingAlive \in BOOLEAN
    /\ backingLeaked \in BOOLEAN
    /\ leases \subseteq Leases
    /\ inFlight \subseteq Leases
    /\ droppedEarly \in BOOLEAN
    /\ everRolledBack \in BOOLEAN
    /\ everParkedDrain \in BOOLEAN

(* VMM transactional invariants (checked at quiescent transaction boundaries). *)
DriverHostStateSync ==
    tx = "idle" => (hostMapped = drvMapped /\ hostQuota = Cardinality(drvMapped))

NoHandleLeak ==
    tx = "idle" => drvAlloc = Cardinality(drvMapped)

NoDoubleUnmap ==
    ~doubleUnmap

(* Lender::keeping + try_destroy + Pending<T> invariants. *)
NoBackingUAF ==
    (leases # {} \/ inFlight # {}) => backingAlive

NoPermanentLeak ==
    (~ownerAlive /\ leases = {}) => ~backingAlive

InFlightLeased ==
    inFlight \subseteq leases /\ ~droppedEarly

(* Non-vacuity witnesses (each asserted false so TLC produces a reaching trace). *)
NoRollbackWitness == ~everRolledBack
NoParkedDrainWitness == ~everParkedDrain

=============================================================================
