------------------------- MODULE ConnectionsWitness -------------------------
(***************************************************************************)
(* Non-vacuity witnesses for Connections: TLC must violate each invariant. *)
(***************************************************************************)
EXTENDS ConnectionsSafety

NoAccepted == lastEvent # "Accepted"
NoConnected == lastEvent # "Connected"
NoDialFailed == lastEvent # "DialFailed"
NoRead == lastEvent # "Read"
NoNeedMore == lastEvent # "NeedMore"
NoSegment == lastEvent # "Segment"
NoDelivered == lastEvent # "Delivered"
NoDeliveredAfterRecovery == lastEvent # "DeliveredAfterRecovery"
NoResponded == lastEvent # "Responded"
NoWritten == lastEvent # "Written"
NoWrittenAfterRecovery == lastEvent # "WrittenAfterRecovery"
NoWriteErrorClosed == lastEvent # "WriteErrorClosed"
NoClosed == lastEvent # "Closed"
NoExecDone == lastEvent # "ExecDone"
NoEngineRestarted == lastEvent # "EngineRestarted"
=============================================================================
