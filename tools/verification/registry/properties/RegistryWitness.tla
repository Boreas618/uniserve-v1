-------------------------- MODULE RegistryWitness ---------------------------
(***************************************************************************)
(* Non-vacuity witnesses: each invariant states a design behaviour never   *)
(* occurs; TLC must violate every one of them.                             *)
(***************************************************************************)
EXTENDS RegistrySafety

NoBaseRead == lastEvent # "BaseRead"
NoBaseWrite == lastEvent # "BaseWrite"
NoTwoArgReadSame == lastEvent # "TwoArgReadSame"
NoDeriveLent == lastEvent # "DeriveLent"
NoEndCallCleaned == lastEvent # "EndCallCleaned"
NoDowngrade == lastEvent # "Downgrade"
NoRelease == lastEvent # "Release"
NoCommit == lastEvent # "Commit"
NoRollback == lastEvent # "Rollback"
NoUnregFallbackSame == lastEvent # "UnregFallbackSame"
NoUnregFallbackParent == lastEvent # "UnregFallbackParent"
=============================================================================
