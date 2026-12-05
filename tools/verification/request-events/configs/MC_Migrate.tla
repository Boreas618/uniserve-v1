---------------------------- MODULE MC_Migrate ----------------------------
EXTENDS RequestEventsWitness, TLC

MCCauses == {"Drain", "Transfer", "Loss", "Handoff"}
=============================================================================
