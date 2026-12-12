--------------------------- MODULE ContextWitness ---------------------------
(***************************************************************************)
(* Behaviours the design must reach, each stated as never happening so     *)
(* that TLC reports a behaviour reaching it. A witness that holds would    *)
(* mean the model cannot do what the design says, and its checks are       *)
(* vacuous there.                                                          *)
(***************************************************************************)
EXTENDS Contexts

NoHit == "hit" \notin seen                    \* a request maps another's shared positions
NoSnapshotHit == "snapshotHit" \notin seen    \* ... and starts an overwritten value from a snapshot
NoSnapshotReleased == "snapshotReleased" \notin seen    \* ... and a commit releases the snapshot a request held
NoRejected == "rejected" \notin seen          \* a step's draft is rejected
NoDone == "done" \notin seen                  \* a request reaches its length
NoWindow == "window" \notin seen              \* a window drops positions
NoDeduplicated == "deduplicated" \notin seen  \* a filled block maps one published under its key
NoReclaimed == "reclaimed" \notin seen        \* a shared block nobody holds is reclaimed
NoReplaced == "replaced" \notin seen          \* the declaration changes
NoReplacedAdmitted == "replacedAdmitted" \notin seen \* a request that generated under the old declaration is admitted under the new one
NoMovedCommit == "movedCommit" \notin seen    \* a request moved with positions commits a step after it
NoFaultCommit == "faultCommit" \notin seen    \* a request that kept its positions over a lost step commits after it
NoFaultSpared == "faultSpared" \notin seen    \* a fault of one group leaves a request of another group with its steps in flight
NoOverlapped == "overlapped" \notin seen      \* a step is given while another is in flight
NoBehind == "behind" \notin seen              \* a step runs from progress behind the bound its reservation assumed
NoLandedBehind == "landedBehind" \notin seen  \* a step lands while the one behind it already ran
NoDiscarded == "discarded" \notin seen        \* a waiting or running request ends before its record does
NoWithdrawn == "withdrawn" \notin seen        \* the newest step is withdrawn before it runs
NoShort == "short" \notin seen                \* the pool cannot place a reservation
NoLearned == "learned" \notin seen            \* the pool states a shared block the layer did not know
NoReused == "reused" \notin seen              \* a request arrives in the slot of a forgotten one
NoStored == "stored" \notin seen              \* the pool copies a shared block to the host tier
NoDemoted == "demoted" \notin seen            \* a shared block nobody holds is evicted to the tier
NoLoaded == "loaded" \notin seen              \* a block of the tier is loaded into a group
NoTierHit == "tierHit" \notin seen            \* a request maps a block loaded from the tier
NoTierLearned == "tierLearned" \notin seen    \* the pool states its tier holds a block another scheduler stored
NoImported == "imported" \notin seen          \* a decode host imports positions a prefill host computed
NoImportCommit == "importCommit" \notin seen  \* an imported step commits, publishing what it filled
NoImportLost == "importLost" \notin seen      \* an imported step is lost to a fault
NoSkipped == "skipped" \notin seen            \* a request that skips reading the prefix cache starts at 0 where it would hit
\* A step of a request with an overwritten context ran past a block boundary
\* its kept positions do not reach (its drafts there were rejected): its
\* commit, enabled now, crosses no boundary and takes no snapshot.
NoDraftBoundary ==
    ~\E r \in Requests :
        /\ phase[r] = "running" /\ steps[r] # <<>> /\ Head(steps[r]).fwd
        /\ Overwritten # {}
        /\ (Head(steps[r]).top \div B) * B > Head(steps[r]).base
        /\ (Head(steps[r]).m \div B) * B <= Head(steps[r]).base
NoTail == "tailed" \notin seen                \* a request keeps its partial last block as a tail
NoTailHit == "tailHit" \notin seen            \* a request continues from a tail it clones
NoUnwritten == "unwritten" \notin seen        \* a request of `NoWrite` reaches its length holding a block it filled as its own
NoRolledBack == "rolledBack" \notin seen      \* Replace restores an earlier computation identity (A -> B -> A)
NoRollbackHit == "rollbackHit" \notin seen    \* a request re-hits a cached block after restoring an earlier computation identity
NoPaused == publishing                        \* publication is paused (SetPublishing(FALSE))
NoPausedCommit == "pausedCommit" \notin seen  \* a commit fills a block while publication is paused without publishing it
NoBackfilled == "backfilled" \notin seen      \* a commit after publication resumed publishes a block a paused commit kept

=============================================================================
