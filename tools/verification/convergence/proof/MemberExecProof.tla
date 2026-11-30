--------------------------- MODULE MemberExecProof ---------------------------
(***************************************************************************)
(* Unbounded TLAPS safety proof of `MemberExec.tla` under                  *)
(* `Design /\ Domain` (for ANY set `Members` and ANY set `Versions` with   *)
(* `InitVer \in Versions` and `None \notin Versions`).                     *)
(*                                                                         *)
(* Establishes:                                                            *)
(*   Spec => [](TypeOK                                                     *)
(*              /\ UniformClusterWhenIdle                                  *)
(*              /\ NoOrphanBackupWhenIdle                                  *)
(*              /\ UniformVersionBeforeApply                               *)
(*              /\ UpgradedMemberHoldsBackup                               *)
(*              /\ EnginesNeverKilledByExec)                               *)
(***************************************************************************)
EXTENDS MemberExec, TLAPS

Design == Hazards = {}

Domain ==
    /\ InitVer \in Versions
    /\ None \notin Versions

ASSUME Assumptions == Design /\ Domain

Safety ==
    /\ TypeOK
    /\ UniformClusterWhenIdle
    /\ NoOrphanBackupWhenIdle
    /\ UniformVersionBeforeApply
    /\ UpgradedMemberHoldsBackup
    /\ EnginesNeverKilledByExec

IdleInv ==
    leaderPhase = "idle" =>
        /\ leaderPrev = None
        /\ targetVer = None
        /\ ~chainedExec
        /\ ~memberLostInExec
        /\ \A m \in Connected :
            /\ memberState[m] = "idle"
            /\ memberVer[m] = leaderVer
            /\ memberPrev[m] = None

UpgradingInv ==
    leaderPhase = "upgrading_members" =>
        /\ leaderPrev \in Versions
        /\ leaderVer = targetVer
        /\ leaderPrev # leaderVer
        /\ ~chainedExec
        /\ \A m \in Connected :
            /\ memberState[m] \in {"exec_sent", "exec_ok", "exec_failed"}
            /\ memberState[m] \in {"exec_sent", "exec_failed"} =>
                /\ memberVer[m] = leaderPrev
                /\ memberPrev[m] = None
            /\ memberState[m] = "exec_ok" =>
                /\ memberVer[m] = leaderVer
                /\ memberPrev[m] = leaderPrev

ApplyingInv ==
    leaderPhase = "applying" =>
        /\ leaderPrev \in Versions
        /\ leaderVer = targetVer
        /\ leaderPrev # leaderVer
        /\ \A m \in Connected :
            /\ memberState[m] = "idle"
            /\ memberVer[m] = leaderVer
            /\ memberPrev[m] = leaderPrev

RollingBackInv ==
    leaderPhase = "rolling_back_members" =>
        /\ leaderPrev \in Versions
        /\ leaderVer = targetVer
        /\ leaderPrev # leaderVer
        /\ \A m \in Connected :
            /\ memberState[m] \in {"idle", "rb_sent", "rb_done"}
            /\ memberState[m] = "rb_sent" =>
                /\ memberVer[m] = leaderVer
                /\ memberPrev[m] = leaderPrev
            /\ memberState[m] \in {"idle", "rb_done"} =>
                /\ memberVer[m] = leaderPrev
                /\ memberPrev[m] = None

IndInv ==
    /\ TypeOK
    /\ EnginesNeverKilledByExec
    /\ IdleInv
    /\ UpgradingInv
    /\ ApplyingInv
    /\ RollingBackInv

(***************************************************************************)
(* Initial state and safety implication.                                   *)
(***************************************************************************)

LEMMA InitImpliesIndInv == Init => IndInv
    BY Assumptions DEF Init, IndInv, TypeOK, MemberExecTypeOK,
        EnginesNeverKilledByExec, IdleInv, UpgradingInv, ApplyingInv,
        RollingBackInv, Connected, Domain, None

LEMMA IndInvImpliesSafety == IndInv => Safety
    <1> SUFFICES ASSUME IndInv PROVE Safety
        OBVIOUS
    <1>1. TypeOK
        BY DEF IndInv
    <1>2. UniformClusterWhenIdle
        BY DEF IndInv, IdleInv, UniformClusterWhenIdle
    <1>3. NoOrphanBackupWhenIdle
        BY DEF IndInv, IdleInv, NoOrphanBackupWhenIdle
    <1>4. UniformVersionBeforeApply
        BY DEF IndInv, ApplyingInv, UniformVersionBeforeApply
    <1>5. UpgradedMemberHoldsBackup
        <2> SUFFICES ASSUME leaderPhase \in {"upgrading_members", "applying", "rolling_back_members"},
                            leaderPrev # None,
                            NEW m \in Connected,
                            memberVer[m] # leaderPrev
                     PROVE  memberPrev[m] = leaderPrev
            BY DEF UpgradedMemberHoldsBackup
        <2>1. CASE leaderPhase = "upgrading_members"
            BY <2>1 DEF IndInv, UpgradingInv
        <2>2. CASE leaderPhase = "applying"
            BY <2>2 DEF IndInv, ApplyingInv
        <2>3. CASE leaderPhase = "rolling_back_members"
            BY <2>3 DEF IndInv, RollingBackInv
        <2> QED
            BY <2>1, <2>2, <2>3
    <1>6. EnginesNeverKilledByExec
        BY DEF IndInv
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6 DEF Safety

(***************************************************************************)
(* Per-action preservation lemmas.                                         *)
(***************************************************************************)

LEMMA SubmitUpgradePreserves ==
    ASSUME IndInv, NEW v \in Versions, SubmitUpgrade(v)
    PROVE  IndInv'
    <1>1. TypeOK'
        BY DEF IndInv, TypeOK, MemberExecTypeOK, SubmitUpgrade
    <1>2. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, SubmitUpgrade, Connected
    <1>3. EnginesNeverKilledByExec'
        BY <1>2 DEF IndInv, EnginesNeverKilledByExec, SubmitUpgrade
    <1>4. IdleInv'
        BY DEF SubmitUpgrade, IdleInv
    <1>5. UpgradingInv'
        BY <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, IdleInv, SubmitUpgrade,
            UpgradingInv, Connected
    <1>6. ApplyingInv'
        BY <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, SubmitUpgrade, ApplyingInv
    <1>7. RollingBackInv'
        BY DEF SubmitUpgrade, RollingBackInv
    <1> QED
        BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA MemberAcceptExecPreserves ==
    ASSUME IndInv, NEW m \in Members, MemberAcceptExec(m)
    PROVE  IndInv'
    <1>1. "DropBackupEarly" \notin Hazards
        BY Assumptions DEF Design
    <1>2. m \in Connected
        BY DEF MemberAcceptExec, Connected
    <1>3. memberVer[m] = leaderPrev /\ memberPrev[m] = None
        BY <1>2 DEF IndInv, MemberAcceptExec, UpgradingInv
    <1>4. TypeOK'
        BY <1>1 DEF IndInv, TypeOK, MemberExecTypeOK, MemberAcceptExec, UpgradingInv
    <1>5. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberAcceptExec, Connected
    <1>6. EnginesNeverKilledByExec'
        BY <1>5 DEF IndInv, EnginesNeverKilledByExec, MemberAcceptExec
    <1>7. IdleInv'
        BY DEF MemberAcceptExec, IdleInv
    <1>8. UpgradingInv'
        BY <1>1, <1>3, <1>5 DEF IndInv, TypeOK, MemberExecTypeOK,
            MemberAcceptExec, UpgradingInv, Connected
    <1>9. ApplyingInv'
        BY DEF MemberAcceptExec, ApplyingInv
    <1>10. RollingBackInv'
        BY DEF MemberAcceptExec, RollingBackInv
    <1> QED
        BY <1>4, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA MemberRefuseExecPreserves ==
    ASSUME IndInv, NEW m \in Members, MemberRefuseExec(m)
    PROVE  IndInv'
    <1>1. TypeOK'
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberRefuseExec
    <1>2. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberRefuseExec, Connected
    <1>3. EnginesNeverKilledByExec'
        BY <1>2 DEF IndInv, EnginesNeverKilledByExec, MemberRefuseExec
    <1>4. IdleInv'
        BY DEF MemberRefuseExec, IdleInv
    <1>5. UpgradingInv'
        BY <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, MemberRefuseExec,
            UpgradingInv, Connected
    <1>6. ApplyingInv'
        BY DEF MemberRefuseExec, ApplyingInv
    <1>7. RollingBackInv'
        BY DEF MemberRefuseExec, RollingBackInv
    <1> QED
        BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA MemberDisconnectPreserves ==
    ASSUME IndInv, NEW m \in Members, MemberDisconnect(m)
    PROVE  IndInv'
    <1>1. TypeOK'
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberDisconnect
    <1>2. Connected' = Connected \ {m}
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberDisconnect, Connected
    <1>3. \A k \in Connected' :
            /\ k \in Connected
            /\ memberState'[k] = memberState[k]
            /\ memberVer'[k] = memberVer[k]
            /\ memberPrev'[k] = memberPrev[k]
            /\ memberEnginesAlive'[k] = memberEnginesAlive[k]
        BY <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, MemberDisconnect, Connected
    <1>4. EnginesNeverKilledByExec'
        BY <1>3 DEF IndInv, EnginesNeverKilledByExec
    <1>5. IdleInv'
        BY <1>3 DEF IndInv, IdleInv, MemberDisconnect, Connected
    <1>6. UpgradingInv'
        BY <1>3 DEF IndInv, UpgradingInv, MemberDisconnect
    <1>7. ApplyingInv'
        BY <1>3 DEF IndInv, ApplyingInv, MemberDisconnect
    <1>8. RollingBackInv'
        BY <1>3 DEF IndInv, RollingBackInv, MemberDisconnect
    <1> QED
        BY <1>1, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv

LEMMA LeaderMembersResolvedPreserves ==
    ASSUME IndInv, LeaderMembersResolved
    PROVE  IndInv'
    <1> DEFINE anyFailed == memberLostInExec \/ (\E m \in Members : memberState[m] = "exec_failed")
               upgraded  == { m \in Connected : memberState[m] = "exec_ok" }
    <1>1. "SkipMemberRollback" \notin Hazards
        BY Assumptions DEF Design
    <1>2. \A m \in Connected : memberState[m] \in {"exec_ok", "exec_failed"}
        BY DEF IndInv, UpgradingInv, LeaderMembersResolved, Connected
    <1>3. CASE ~anyFailed
        <2>1. \A m \in Connected : memberState[m] = "exec_ok"
            BY <1>2, <1>3 DEF Connected
        <2>2. TypeOK'
            BY <1>3 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderMembersResolved
        <2>3. Connected' = Connected
            BY <1>3 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderMembersResolved, Connected
        <2>4. EnginesNeverKilledByExec'
            BY <1>3, <2>3 DEF IndInv, EnginesNeverKilledByExec, LeaderMembersResolved
        <2>5. IdleInv'
            BY <1>3 DEF LeaderMembersResolved, IdleInv
        <2>6. UpgradingInv'
            BY <1>3 DEF LeaderMembersResolved, UpgradingInv
        <2>7. ApplyingInv'
            BY <1>3, <2>1, <2>3 DEF IndInv, TypeOK, MemberExecTypeOK,
                UpgradingInv, LeaderMembersResolved, ApplyingInv, Connected
        <2>8. RollingBackInv'
            BY <1>3 DEF LeaderMembersResolved, RollingBackInv
        <2> QED
            BY <2>2, <2>4, <2>5, <2>6, <2>7, <2>8 DEF IndInv
    <1>4. CASE anyFailed /\ upgraded # {}
        <2>1. TypeOK'
            BY <1>1, <1>4 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderMembersResolved
        <2>2. Connected' = Connected
            BY <1>1, <1>4 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderMembersResolved, Connected
        <2>3. EnginesNeverKilledByExec'
            BY <1>1, <1>4, <2>2 DEF IndInv, EnginesNeverKilledByExec, LeaderMembersResolved
        <2>4. IdleInv'
            BY <1>1, <1>4 DEF LeaderMembersResolved, IdleInv
        <2>5. UpgradingInv'
            BY <1>1, <1>4 DEF LeaderMembersResolved, UpgradingInv
        <2>6. ApplyingInv'
            BY <1>1, <1>4 DEF LeaderMembersResolved, ApplyingInv
        <2>7. RollingBackInv'
            BY <1>1, <1>2, <1>4, <2>2 DEF IndInv, TypeOK, MemberExecTypeOK,
                UpgradingInv, LeaderMembersResolved, RollingBackInv, Connected
        <2> QED
            BY <2>1, <2>3, <2>4, <2>5, <2>6, <2>7 DEF IndInv
    <1>5. CASE anyFailed /\ upgraded = {}
        <2>1. \A m \in Connected : memberState[m] = "exec_failed"
            BY <1>2, <1>5
        <2>2. TypeOK'
            BY <1>5 DEF IndInv, TypeOK, MemberExecTypeOK, UpgradingInv, LeaderMembersResolved
        <2>3. Connected' = Connected
            BY <1>5 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderMembersResolved, Connected
        <2>4. EnginesNeverKilledByExec'
            BY <1>5, <2>3 DEF IndInv, EnginesNeverKilledByExec, LeaderMembersResolved
        <2>5. IdleInv'
            BY <1>5, <2>1, <2>3 DEF IndInv, TypeOK, MemberExecTypeOK,
                UpgradingInv, LeaderMembersResolved, IdleInv, Connected
        <2>6. UpgradingInv'
            BY <1>5 DEF LeaderMembersResolved, UpgradingInv
        <2>7. ApplyingInv'
            BY <1>5 DEF LeaderMembersResolved, ApplyingInv
        <2>8. RollingBackInv'
            BY <1>5 DEF LeaderMembersResolved, RollingBackInv
        <2> QED
            BY <2>2, <2>4, <2>5, <2>6, <2>7, <2>8 DEF IndInv
    <1> QED
        BY <1>3, <1>4, <1>5

LEMMA LeaderChainedExecPreserves ==
    ASSUME IndInv, LeaderChainedExec
    PROVE  IndInv'
    BY DEF IndInv, TypeOK, MemberExecTypeOK, EnginesNeverKilledByExec,
        IdleInv, UpgradingInv, ApplyingInv, RollingBackInv, Connected,
        LeaderChainedExec

LEMMA LeaderApplyCommitPreserves ==
    ASSUME IndInv, LeaderApplyCommit
    PROVE  IndInv'
    <1>1. TypeOK'
        BY DEF IndInv, TypeOK, MemberExecTypeOK, LeaderApplyCommit
    <1>2. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, LeaderApplyCommit, Connected
    <1>3. EnginesNeverKilledByExec'
        BY <1>2 DEF IndInv, EnginesNeverKilledByExec, LeaderApplyCommit
    <1>4. IdleInv'
        BY <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, ApplyingInv,
            LeaderApplyCommit, IdleInv, Connected
    <1>5. UpgradingInv'
        BY DEF LeaderApplyCommit, UpgradingInv
    <1>6. ApplyingInv'
        BY DEF LeaderApplyCommit, ApplyingInv
    <1>7. RollingBackInv'
        BY DEF LeaderApplyCommit, RollingBackInv
    <1> QED
        BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7 DEF IndInv

LEMMA LeaderApplyFailPreserves ==
    ASSUME IndInv, LeaderApplyFail
    PROVE  IndInv'
    <1>1. "SkipMemberRollback" \notin Hazards
        BY Assumptions DEF Design
    <1>2. CASE Connected # {}
        <2>1. TypeOK'
            BY <1>1, <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderApplyFail
        <2>2. Connected' = Connected
            BY <1>1, <1>2 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderApplyFail, Connected
        <2>3. EnginesNeverKilledByExec'
            BY <1>1, <1>2, <2>2 DEF IndInv, EnginesNeverKilledByExec, LeaderApplyFail
        <2>4. IdleInv'
            BY <1>1, <1>2 DEF LeaderApplyFail, IdleInv
        <2>5. UpgradingInv'
            BY <1>1, <1>2 DEF LeaderApplyFail, UpgradingInv
        <2>6. ApplyingInv'
            BY <1>1, <1>2 DEF LeaderApplyFail, ApplyingInv
        <2>7. RollingBackInv'
            BY <1>1, <1>2, <2>2 DEF IndInv, TypeOK, MemberExecTypeOK,
                ApplyingInv, LeaderApplyFail, RollingBackInv, Connected
        <2> QED
            BY <2>1, <2>3, <2>4, <2>5, <2>6, <2>7 DEF IndInv
    <1>3. CASE Connected = {}
        <2>1. TypeOK'
            BY <1>3 DEF IndInv, TypeOK, MemberExecTypeOK, ApplyingInv, LeaderApplyFail
        <2>2. Connected' = {}
            BY <1>3 DEF IndInv, TypeOK, MemberExecTypeOK, LeaderApplyFail, Connected
        <2>3. EnginesNeverKilledByExec'
            BY <2>2 DEF EnginesNeverKilledByExec
        <2>4. IdleInv'
            BY <1>3, <2>2 DEF LeaderApplyFail, IdleInv
        <2>5. UpgradingInv'
            BY <1>3 DEF LeaderApplyFail, UpgradingInv
        <2>6. ApplyingInv'
            BY <1>3 DEF LeaderApplyFail, ApplyingInv
        <2>7. RollingBackInv'
            BY <1>3 DEF LeaderApplyFail, RollingBackInv
        <2> QED
            BY <2>1, <2>3, <2>4, <2>5, <2>6, <2>7 DEF IndInv
    <1> QED
        BY <1>2, <1>3

LEMMA MemberExecuteRollbackPreserves ==
    ASSUME IndInv, NEW m \in Members, MemberExecuteRollback(m)
    PROVE  IndInv'
    <1>1. m \in Connected
        BY DEF MemberExecuteRollback, Connected
    <1>2. memberPrev[m] = leaderPrev /\ leaderPrev \in Versions
        BY <1>1 DEF IndInv, MemberExecuteRollback, RollingBackInv
    <1>3. memberPrev[m] # None
        BY <1>2, Assumptions DEF Domain
    <1>4. TypeOK'
        BY <1>2, <1>3 DEF IndInv, TypeOK, MemberExecTypeOK, MemberExecuteRollback
    <1>5. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, MemberExecuteRollback, Connected
    <1>6. EnginesNeverKilledByExec'
        BY <1>5 DEF IndInv, EnginesNeverKilledByExec, MemberExecuteRollback
    <1>7. IdleInv'
        BY DEF MemberExecuteRollback, IdleInv
    <1>8. UpgradingInv'
        BY DEF MemberExecuteRollback, UpgradingInv
    <1>9. ApplyingInv'
        BY DEF MemberExecuteRollback, ApplyingInv
    <1>10. RollingBackInv'
        BY <1>2, <1>3, <1>5 DEF IndInv, TypeOK, MemberExecTypeOK,
            MemberExecuteRollback, RollingBackInv, Connected
    <1> QED
        BY <1>4, <1>6, <1>7, <1>8, <1>9, <1>10 DEF IndInv

LEMMA LeaderFinishRollbackPreserves ==
    ASSUME IndInv, LeaderFinishRollback
    PROVE  IndInv'
    <1>1. \A m \in Connected : memberState[m] \in {"idle", "rb_done"}
        BY DEF IndInv, RollingBackInv, LeaderFinishRollback, Connected
    <1>2. TypeOK'
        BY DEF IndInv, TypeOK, MemberExecTypeOK, RollingBackInv, LeaderFinishRollback
    <1>3. Connected' = Connected
        BY DEF IndInv, TypeOK, MemberExecTypeOK, LeaderFinishRollback, Connected
    <1>4. EnginesNeverKilledByExec'
        BY <1>3 DEF IndInv, EnginesNeverKilledByExec, LeaderFinishRollback
    <1>5. IdleInv'
        BY <1>1, <1>3 DEF IndInv, TypeOK, MemberExecTypeOK,
            RollingBackInv, LeaderFinishRollback, IdleInv, Connected
    <1>6. UpgradingInv'
        BY DEF LeaderFinishRollback, UpgradingInv
    <1>7. ApplyingInv'
        BY DEF LeaderFinishRollback, ApplyingInv
    <1>8. RollingBackInv'
        BY DEF LeaderFinishRollback, RollingBackInv
    <1> QED
        BY <1>2, <1>4, <1>5, <1>6, <1>7, <1>8 DEF IndInv

(***************************************************************************)
(* Inductive step and main unbounded safety theorem.                       *)
(***************************************************************************)

LEMMA NextPreservesIndInv == IndInv /\ [Next]_vars => IndInv'
    <1> SUFFICES ASSUME IndInv, [Next]_vars PROVE IndInv'
        OBVIOUS
    <1>1. CASE \E v \in Versions : SubmitUpgrade(v)
        BY <1>1, SubmitUpgradePreserves
    <1>2. CASE \E m \in Members : MemberAcceptExec(m)
        BY <1>2, MemberAcceptExecPreserves
    <1>3. CASE \E m \in Members : MemberRefuseExec(m)
        BY <1>3, MemberRefuseExecPreserves
    <1>4. CASE \E m \in Members : MemberDisconnect(m)
        BY <1>4, MemberDisconnectPreserves
    <1>5. CASE LeaderMembersResolved
        BY <1>5, LeaderMembersResolvedPreserves
    <1>6. CASE LeaderChainedExec
        BY <1>6, LeaderChainedExecPreserves
    <1>7. CASE LeaderApplyCommit
        BY <1>7, LeaderApplyCommitPreserves
    <1>8. CASE LeaderApplyFail
        BY <1>8, LeaderApplyFailPreserves
    <1>9. CASE \E m \in Members : MemberExecuteRollback(m)
        BY <1>9, MemberExecuteRollbackPreserves
    <1>10. CASE LeaderFinishRollback
        BY <1>10, LeaderFinishRollbackPreserves
    <1>11. CASE UNCHANGED vars
        BY <1>11 DEF IndInv, TypeOK, MemberExecTypeOK,
            EnginesNeverKilledByExec, IdleInv, UpgradingInv, ApplyingInv,
            RollingBackInv, Connected, vars
    <1> QED
        BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, <1>11 DEF Next

THEOREM Safe == Spec => []Safety
    <1>1. Init => IndInv
        BY InitImpliesIndInv
    <1>2. IndInv /\ [Next]_vars => IndInv'
        BY NextPreservesIndInv
    <1>3. IndInv => Safety
        BY IndInvImpliesSafety
    <1>4. Init /\ [][Next]_vars => []IndInv
        BY <1>1, <1>2, PTL
    <1> QED
        BY <1>3, <1>4, PTL DEF Spec

=============================================================================
