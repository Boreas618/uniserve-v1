----------------------------- MODULE MemberExec -----------------------------
(***************************************************************************)
(* Multi-node member-daemon in-place `exec`, commit, and rollback          *)
(* coordination (`backends/daemon/src/supervision/service/mod.rs`,             *)
(* `backends/daemon/src/node/{handoff,serve}.rs`).                         *)
(*                                                                         *)
(* When a submission names another executable or sysroot on a multi-node   *)
(* deployment, the leader `fexecve`s first into the target image while     *)
(* keeping its previous executable descriptor (`leaderPrev`), then asks    *)
(* every connected member to `fexecve` in place (`ToMember::MemberExec`)   *)
(* before starting standbys or new-epoch workers (`apply`). Each member    *)
(* preserves its live Storage Server, GPU claims, supervised engines, and  *)
(* leader TCP link across `fexecve`, keeping its own open previous         *)
(* executable descriptor (`memberPrev`) until the leader either commits    *)
(* (`MemberExecCommit`) or rolls back (`MemberExecRollback`).              *)
(*                                                                         *)
(* On any partial member failure, member disconnect, or post-exec          *)
(* convergence failure (including after a chained `exec_to_converge`),     *)
(* every upgraded connected member rolls back to its held `memberPrev`     *)
(* before the leader rolls itself back to `leaderPrev`, so every settled   *)
(* cluster has a uniform `(image, sysroot)` across leader and members      *)
(* without ever restarting supervised engines or leaking backup fds.       *)
(*                                                                         *)
(* Hazards (negative witnesses):                                           *)
(*   - `SkipMemberRollback`: leader rolls itself back without rolling      *)
(*     upgraded members back -> violates `UniformClusterWhenIdle` and      *)
(*     `NoOrphanBackupWhenIdle`.                                           *)
(*   - `DropBackupEarly`: member drops `memberPrev` immediately on exec    *)
(*     -> violates `UpgradedMemberHoldsBackup` and                         *)
(*     `UniformClusterWhenIdle` on subsequent rollback.                    *)
(***************************************************************************)
EXTENDS FiniteSets

CONSTANTS
    Members,    \* set of member node identifiers (e.g. {1, 2})
    Versions,   \* set of (image, sysroot) identities (e.g. {"v1", "v2"})
    InitVer,    \* initial uniform version \in Versions
    Hazards     \* subset of {"SkipMemberRollback", "DropBackupEarly"}

None == "none"

VARIABLES
    leaderVer,          \* current version running on leader
    leaderPrev,         \* held previous backup version on leader, or None
    leaderPhase,        \* "idle" | "upgrading_members" | "applying" | "rolling_back_members"
    targetVer,          \* target version of current submission, or None
    chainedExec,        \* TRUE if a chained `exec_to_converge` ran during "applying"
    memberVer,          \* [Members -> Versions]
    memberPrev,         \* [Members -> Versions \cup {None}]
    memberState,        \* [Members -> "idle"|"exec_sent"|"exec_ok"|"exec_failed"|"rb_sent"|"rb_done"|"disconnected"]
    memberEnginesAlive, \* [Members -> BOOLEAN]
    memberLostInExec    \* BOOLEAN: TRUE if a member disconnected while `exec_sent`

vars == <<
    leaderVer, leaderPrev, leaderPhase, targetVer, chainedExec,
    memberVer, memberPrev, memberState, memberEnginesAlive, memberLostInExec
>>

Connected == { m \in Members : memberState[m] # "disconnected" }

MemberExecTypeOK ==
    /\ leaderVer \in Versions
    /\ leaderPrev \in Versions \cup {None}
    /\ leaderPhase \in {"idle", "upgrading_members", "applying", "rolling_back_members"}
    /\ targetVer \in Versions \cup {None}
    /\ chainedExec \in BOOLEAN
    /\ memberVer \in [Members -> Versions]
    /\ memberPrev \in [Members -> Versions \cup {None}]
    /\ memberState \in [Members -> {
            "idle", "exec_sent", "exec_ok", "exec_failed",
            "rb_sent", "rb_done", "disconnected"
       }]
    /\ memberEnginesAlive \in [Members -> BOOLEAN]
    /\ memberLostInExec \in BOOLEAN

Init ==
    /\ leaderVer = InitVer
    /\ leaderPrev = None
    /\ leaderPhase = "idle"
    /\ targetVer = None
    /\ chainedExec = FALSE
    /\ memberVer = [m \in Members |-> InitVer]
    /\ memberPrev = [m \in Members |-> None]
    /\ memberState = [m \in Members |-> "idle"]
    /\ memberEnginesAlive = [m \in Members |-> TRUE]
    /\ memberLostInExec = FALSE

\* Operator submits a new image/sysroot `v # leaderVer` on the leader (`hand_submission` -> `apply_submitted`).
SubmitUpgrade(v) ==
    /\ leaderPhase = "idle"
    /\ v \in Versions
    /\ v # leaderVer
    /\ leaderPrev' = leaderVer
    /\ leaderVer' = v
    /\ targetVer' = v
    /\ chainedExec' = FALSE
    /\ memberLostInExec' = FALSE
    /\ IF Connected = {} THEN
            /\ leaderPhase' = "applying"
            /\ memberState' = memberState
       ELSE
            /\ leaderPhase' = "upgrading_members"
            /\ memberState' = [m \in Members |->
                    IF memberState[m] = "disconnected" THEN "disconnected" ELSE "exec_sent"]
    /\ UNCHANGED <<memberVer, memberPrev, memberEnginesAlive>>

\* Connected member accepts `MemberExec(targetVer)` and `fexecve`s in place, preserving its engines
\* and holding its previous image descriptor (`memberPrev[m]`).
MemberAcceptExec(m) ==
    /\ leaderPhase = "upgrading_members"
    /\ m \in Members
    /\ memberState[m] = "exec_sent"
    /\ memberVer' = [memberVer EXCEPT ![m] = targetVer]
    /\ memberPrev' = [memberPrev EXCEPT ![m] =
            IF "DropBackupEarly" \in Hazards THEN None ELSE memberVer[m]]
    /\ memberState' = [memberState EXCEPT ![m] = "exec_ok"]
    /\ UNCHANGED <<leaderVer, leaderPrev, leaderPhase, targetVer, chainedExec,
                   memberEnginesAlive, memberLostInExec>>

\* Connected member refuses `MemberExec(targetVer)` (missing image, digest mismatch, or new image
\* refused handoff and bounced back to previous image): stays on `memberVer[m]`, engines untouched.
MemberRefuseExec(m) ==
    /\ leaderPhase = "upgrading_members"
    /\ m \in Members
    /\ memberState[m] = "exec_sent"
    /\ memberState' = [memberState EXCEPT ![m] = "exec_failed"]
    /\ UNCHANGED <<leaderVer, leaderPrev, leaderPhase, targetVer, chainedExec,
                   memberVer, memberPrev, memberEnginesAlive, memberLostInExec>>

\* A member disconnects: `LeaderService::lose_members` immediately resolves its pending exec/rollback wait.
MemberDisconnect(m) ==
    /\ m \in Members
    /\ memberState[m] # "disconnected"
    /\ memberLostInExec' = (memberLostInExec \/ memberState[m] = "exec_sent")
    /\ memberState' = [memberState EXCEPT ![m] = "disconnected"]
    /\ memberPrev' = [memberPrev EXCEPT ![m] = None]
    /\ memberEnginesAlive' = [memberEnginesAlive EXCEPT ![m] = FALSE]
    /\ UNCHANGED <<leaderVer, leaderPrev, leaderPhase, targetVer, chainedExec, memberVer>>

\* All members finished replying (or disconnected) for the `upgrading_members` round.
LeaderMembersResolved ==
    /\ leaderPhase = "upgrading_members"
    /\ \A m \in Members : memberState[m] # "exec_sent"
    /\ LET anyFailed == memberLostInExec \/ (\E m \in Members : memberState[m] = "exec_failed")
           upgraded  == { m \in Connected : memberState[m] = "exec_ok" }
       IN IF ~anyFailed THEN
            \* Every connected member succeeded: proceed to `apply`.
            /\ leaderPhase' = "applying"
            /\ memberState' = [m \in Members |->
                    IF memberState[m] = "disconnected" THEN "disconnected" ELSE "idle"]
            /\ UNCHANGED <<leaderVer, leaderPrev, targetVer, chainedExec,
                           memberVer, memberPrev, memberEnginesAlive, memberLostInExec>>
          ELSE IF upgraded # {} /\ "SkipMemberRollback" \notin Hazards THEN
            \* Partial failure: roll back every already-upgraded member before rolling leader back.
            /\ leaderPhase' = "rolling_back_members"
            /\ memberState' = [m \in Members |->
                    IF m \in upgraded THEN "rb_sent"
                    ELSE IF memberState[m] = "disconnected" THEN "disconnected"
                    ELSE "idle"]
            /\ UNCHANGED <<leaderVer, leaderPrev, targetVer, chainedExec,
                           memberVer, memberPrev, memberEnginesAlive, memberLostInExec>>
          ELSE
            \* No member upgraded (or hazard skips member rollback): roll leader straight back.
            /\ leaderVer' = leaderPrev
            /\ leaderPrev' = None
            /\ leaderPhase' = "idle"
            /\ targetVer' = None
            /\ chainedExec' = FALSE
            /\ memberLostInExec' = FALSE
            /\ memberState' = [m \in Members |->
                    IF memberState[m] = "disconnected" THEN "disconnected" ELSE "idle"]
            /\ UNCHANGED <<memberVer, memberPrev, memberEnginesAlive>>

\* During `apply`, a daemon-option change (e.g. `storage_config`) triggers a chained `exec_to_converge`
\* on the leader while preserving the original `leaderPrev` backup.
LeaderChainedExec ==
    /\ leaderPhase = "applying"
    /\ ~chainedExec
    /\ chainedExec' = TRUE
    /\ UNCHANGED <<leaderVer, leaderPrev, leaderPhase, targetVer,
                   memberVer, memberPrev, memberState, memberEnginesAlive, memberLostInExec>>

\* `apply` converged: leader sends `MemberExecCommit`, dropping `memberPrev` and `leaderPrev`.
LeaderApplyCommit ==
    /\ leaderPhase = "applying"
    /\ leaderPrev' = None
    /\ leaderPhase' = "idle"
    /\ targetVer' = None
    /\ chainedExec' = FALSE
    /\ memberLostInExec' = FALSE
    /\ memberPrev' = [m \in Members |->
            IF memberState[m] = "disconnected" THEN memberPrev[m] ELSE None]
    /\ memberState' = [m \in Members |->
            IF memberState[m] = "disconnected" THEN "disconnected" ELSE "idle"]
    /\ UNCHANGED <<leaderVer, memberVer, memberEnginesAlive>>

\* `apply` failed (validation/prepare/trial rollback): leader initiates coordinated member rollback
\* before `execute_previous`.
LeaderApplyFail ==
    /\ leaderPhase = "applying"
    /\ IF Connected # {} /\ "SkipMemberRollback" \notin Hazards THEN
            /\ leaderPhase' = "rolling_back_members"
            /\ memberState' = [m \in Members |->
                    IF memberState[m] = "disconnected" THEN "disconnected" ELSE "rb_sent"]
            /\ UNCHANGED <<leaderVer, leaderPrev, targetVer, chainedExec,
                           memberVer, memberPrev, memberEnginesAlive, memberLostInExec>>
       ELSE
            /\ leaderVer' = leaderPrev
            /\ leaderPrev' = None
            /\ leaderPhase' = "idle"
            /\ targetVer' = None
            /\ chainedExec' = FALSE
            /\ memberLostInExec' = FALSE
            /\ memberState' = [m \in Members |->
                    IF memberState[m] = "disconnected" THEN "disconnected" ELSE "idle"]
            /\ UNCHANGED <<memberVer, memberPrev, memberEnginesAlive>>

\* Member executes `MemberExecRollback`: returns to `memberPrev[m]` (or idempotent no-op if None),
\* preserving live engines.
MemberExecuteRollback(m) ==
    /\ leaderPhase = "rolling_back_members"
    /\ m \in Members
    /\ memberState[m] = "rb_sent"
    /\ memberVer' = [memberVer EXCEPT ![m] =
            IF memberPrev[m] # None THEN memberPrev[m] ELSE memberVer[m]]
    /\ memberPrev' = [memberPrev EXCEPT ![m] = None]
    /\ memberState' = [memberState EXCEPT ![m] = "rb_done"]
    /\ UNCHANGED <<leaderVer, leaderPrev, leaderPhase, targetVer, chainedExec,
                   memberEnginesAlive, memberLostInExec>>

\* Once every rolling-back member answered (or disconnected), leader runs `execute_previous`.
LeaderFinishRollback ==
    /\ leaderPhase = "rolling_back_members"
    /\ \A m \in Members : memberState[m] # "rb_sent"
    /\ leaderVer' = leaderPrev
    /\ leaderPrev' = None
    /\ leaderPhase' = "idle"
    /\ targetVer' = None
    /\ chainedExec' = FALSE
    /\ memberLostInExec' = FALSE
    /\ memberState' = [m \in Members |->
            IF memberState[m] = "disconnected" THEN "disconnected" ELSE "idle"]
    /\ UNCHANGED <<memberVer, memberPrev, memberEnginesAlive>>

Next ==
    \/ \E v \in Versions : SubmitUpgrade(v)
    \/ \E m \in Members : MemberAcceptExec(m)
    \/ \E m \in Members : MemberRefuseExec(m)
    \/ \E m \in Members : MemberDisconnect(m)
    \/ LeaderMembersResolved
    \/ LeaderChainedExec
    \/ LeaderApplyCommit
    \/ LeaderApplyFail
    \/ \E m \in Members : MemberExecuteRollback(m)
    \/ LeaderFinishRollback

Fairness ==
    /\ \A m \in Members : WF_vars(MemberAcceptExec(m) \/ MemberRefuseExec(m))
    /\ WF_vars(LeaderMembersResolved)
    /\ WF_vars(LeaderApplyCommit \/ LeaderApplyFail)
    /\ \A m \in Members : WF_vars(MemberExecuteRollback(m))
    /\ WF_vars(LeaderFinishRollback)

Spec == Init /\ [][Next]_vars /\ Fairness

(***************************************************************************)
(* Safety invariants and liveness                                          *)
(***************************************************************************)

\* Whenever no upgrade is in flight, every connected member runs the exact same image/sysroot as leader.
UniformClusterWhenIdle ==
    leaderPhase = "idle" =>
        \A m \in Connected : memberVer[m] = leaderVer

\* Whenever settled, neither leader nor any connected member retains a stale backup descriptor.
NoOrphanBackupWhenIdle ==
    leaderPhase = "idle" =>
        /\ leaderPrev = None
        /\ \A m \in Connected : memberPrev[m] = None

\* `apply` (standby/epoch launch) never starts until every connected member matches `leaderVer`.
UniformVersionBeforeApply ==
    leaderPhase = "applying" =>
        \A m \in Connected : memberVer[m] = leaderVer

\* Every connected member that moved off `leaderPrev` holds `leaderPrev` as its rollback backup.
UpgradedMemberHoldsBackup ==
    (leaderPhase \in {"upgrading_members", "applying", "rolling_back_members"} /\ leaderPrev # None) =>
        \A m \in Connected : memberVer[m] # leaderPrev => memberPrev[m] = leaderPrev

\* Supervised engines on connected members are never stopped by exec, refusal, commit, or rollback.
EnginesNeverKilledByExec ==
    \A m \in Connected : memberEnginesAlive[m]

\* Every in-flight upgrade eventually settles (commits or rolls back) without deadlocking.
EventuallySettles ==
    (leaderPhase # "idle") ~> (leaderPhase = "idle")

TypeOK == MemberExecTypeOK

\* Reachability witnesses (checked individually via `ONLY=`; each must be violated to prove
\* the corresponding protocol path is non-vacuously reachable):
NoUpgradeCommit ==
    ~(leaderPhase = "idle" /\ leaderVer # InitVer /\ Connected # {})

NoPartialRollback ==
    ~(leaderPhase = "rolling_back_members" /\ (\E m \in Members : memberState[m] = "rb_sent")
      /\ (\E m \in Members : memberState[m] = "idle"))

NoApplyRollback ==
    ~(leaderPhase = "rolling_back_members" /\ (\A m \in Connected : memberState[m] = "rb_sent")
      /\ Connected # {})

NoChainedExecRollback ==
    ~(leaderPhase = "rolling_back_members" /\ chainedExec)

=============================================================================
