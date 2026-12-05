------------------------- MODULE RequestEventsProof --------------------------
(***************************************************************************)
(* Initiation (`Init => IndInv`) and the safety properties `IndInv`        *)
(* implies (E2_NoMigratable, E2_OneTerminal, E3_OneServer, E3_NoOrphan,    *)
(* E6_MigrationBudget), with the lemmas about lives the inductive step     *)
(* shares.                                                                 *)
(***************************************************************************)
EXTENDS RequestEventsInductive, SequenceTheorems, FiniteSetTheorems, TLAPS

ASSUME Assumptions == Design /\ Sizes

USE DEF NONE

\* A new life is a life record with an empty journal, running.
LEMMA NewLifeType ==
  ASSUME NEW g \in Nat, NEW s \in BOOLEAN, NEW t \in BOOLEAN, NEW r \in Nat
  PROVE  /\ NewLife(g, s, t, r) \in LifeRec
         /\ NewLife(g, s, t, r).journal = <<>>
         /\ NewLife(g, s, t, r).status = "running"
  <1>1. Min2(r, PromptLen - 1) \in Nat
    BY Assumptions DEF Sizes, Min2
  <1> QED
    BY <1>1, Assumptions, EmptySeq DEF NewLife, LifeRec, Statuses, Sizes

LEMMA InitInv == Init => IndInv
  <1> SUFFICES ASSUME Init PROVE IndInv
    OBVIOUS
  <1>1. PICK score \in BOOLEAN, transfer \in BOOLEAN :
          /\ lives = <<NewLife(0, score, transfer, 0)>>
          /\ re = [hasRec |-> TRUE, toks |-> <<>>, score |-> score, transfer |-> transfer,
                   resume |-> 0, num |-> 0, hold |-> TRUE, counted |-> 0, pending |-> NONE,
                   resumed |-> FALSE, scheduled |-> FALSE, pp |-> 0, rep |-> 0, open |-> TRUE]
          /\ cons = [toks |-> <<>>, scores |-> <<>>, nsched |-> 0, migs |-> 0, terms |-> 0,
                     term |-> NONE, phase |-> "top", wrote |-> FALSE, asked |-> score]
    BY DEF Init
  <1>2. /\ NewLife(0, score, transfer, 0) \in LifeRec
        /\ NewLife(0, score, transfer, 0).journal = <<>>
        /\ NewLife(0, score, transfer, 0).status = "running"
    BY NewLifeType
  <1>3. /\ lives \in Seq(LifeRec) /\ Len(lives) = 1 /\ lives[1] = NewLife(0, score, transfer, 0)
    BY <1>1, <1>2
  <1>4. Jn = <<>>
    BY <1>1, <1>2, <1>3 DEF Init, Jn
  <1>5. TypeInv
    <2>1. st \in StRec /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn)
      BY <1>3, <1>4 DEF Init, StRec
    <2>2. re \in ReRec
      BY <1>1, EmptySeq DEF ReRec, CauseVals
    <2>3. mig \in MigRec
      BY DEF Init, MigRec, NoMig, NoRec, RecRec, CauseVals
    <2>4. cons \in ConsRec
      BY <1>1, EmptySeq DEF ConsRec, Terms, Phases
    <2>5. /\ nextUnit \in Nat /\ ends \in Nat /\ execs \in Nat /\ idles \in Nat
          /\ spent \in Nat /\ adopted \in Nat
      BY DEF Init
    <2>6. \A l \in 1..Len(lives) : Len(lives[l].journal) = 0
      BY <1>2, <1>3
    <2> QED
      BY <1>3, <2>1, <2>2, <2>3, <2>4, <2>5, <2>6 DEF TypeInv
  <1>6. MigInv /\ TermInv
    BY <1>1, Assumptions DEF Init, MigInv, TermInv, NoMig, Sizes
  <1>7. LifeInv /\ E3_NoOrphan
    BY <1>1, <1>2, <1>3 DEF Init, LifeInv, Last, Runs, E3_NoOrphan, NoMig
  <1> QED
    BY <1>5, <1>6, <1>7 DEF IndInv

\* The lives that run are among the last.
LEMMA OneServer == IndInv => E3_OneServer
  <1> SUFFICES ASSUME IndInv PROVE E3_OneServer
    OBVIOUS
  <1> DEFINE R == {l \in DOMAIN lives : lives[l].status = "running"}
  <1>1. lives \in Seq(LifeRec)
    BY DEF IndInv, TypeInv
  <1>2. DOMAIN lives = 1..Len(lives)
    BY <1>1
  <1>3. R \subseteq {Last}
    BY <1>2 DEF IndInv, LifeInv, Runs
  <1>4. IsFiniteSet({Last}) /\ Cardinality({Last}) = 1
    BY FS_Singleton
  <1>5. IsFiniteSet(R) /\ Cardinality(R) <= Cardinality({Last})
    BY <1>3, <1>4, FS_Subset
  <1> QED
    BY <1>4, <1>5 DEF E3_OneServer

LEMMA InvSafe ==
  IndInv => /\ E2_NoMigratable /\ E2_OneTerminal
            /\ E3_OneServer /\ E3_NoOrphan
            /\ E6_MigrationBudget
  <1> SUFFICES ASSUME IndInv
               PROVE  /\ E2_NoMigratable /\ E2_OneTerminal
                      /\ E3_OneServer /\ E3_NoOrphan
                      /\ E6_MigrationBudget
    OBVIOUS
  <1>1. E2_NoMigratable /\ E2_OneTerminal
    BY DEF IndInv, TermInv, E2_NoMigratable, E2_OneTerminal
  <1>2. E3_OneServer
    BY OneServer
  <1>3. E3_NoOrphan /\ E6_MigrationBudget
    BY DEF IndInv, MigInv, E6_MigrationBudget
  <1> QED
    BY <1>1, <1>2, <1>3
=============================================================================
