------------------------ MODULE RequestEventsEngines -------------------------
(***************************************************************************)
(* The engines keep `FullInv`: an engine action extends the journal of the *)
(* life it serves with events that continue it (its next tokens, the next  *)
(* chunk of its prompt scores, positions it committed), which the stream    *)
(* has not taken, so what the stream, the request's events and the         *)
(* consumer hold of the journals stays true (`EngineKeep`).                *)
(***************************************************************************)
EXTENDS RequestEventsStep, NaturalsInduction

USE Assumptions DEF Design, Sizes, NONE

(***************************************************************************)
(* Journals, with the committed position as a parameter.                   *)
(***************************************************************************)

CommitLifeC(L, c) ==
    /\ \A i \in 1..Len(L.journal) : CommitOf(L.journal[i]) <= c
    /\ L.declared <= c

JournalC(L, c) == OrderLife(L) /\ TokLife(L) /\ ScoreLife(L) /\ CommitLifeC(L, c)

LEMMA JournalNow == JournalInv <=> \A l \in 1..Len(lives) : JournalC(lives[l], committed)
  BY DEF JournalInv, Journal, JournalC, CommitLife, CommitLifeC

LEMMA JournalPrimed == JournalInv' <=> \A l \in 1..Len(lives') : JournalC(lives'[l], committed')
  BY DEF JournalInv, Journal, JournalC, CommitLife, CommitLifeC

LEMMA CommitOfNat ==
  ASSUME NEW e \in EvRec
  PROVE  CommitOf(e) \in Nat
  BY DEF CommitOf, EvRec

\* A larger committed position keeps a journal's commitments.
LEMMA JournalMono ==
  ASSUME NEW L \in LifeRec, NEW c \in Nat, NEW c2 \in Nat, c <= c2, JournalC(L, c)
  PROVE  JournalC(L, c2)
  <1>1. \A i \in 1..Len(L.journal) : CommitOf(L.journal[i]) \in Nat
    BY CommitOfNat DEF LifeRec
  <1>2. L.declared \in Nat
    BY DEF LifeRec
  <1> QED
    BY <1>1, <1>2 DEF JournalC, CommitLifeC

\* A function from 1..n to the naturals has a greatest value, or 0 when n = 0, among {0} and its
\* values.
LEMMA FcnMax ==
  ASSUME NEW n \in Nat, NEW f \in [1..n -> Nat]
  PROVE  \E m \in {0} \cup {f[i] : i \in 1..n} : \A i \in 1..n : f[i] <= m
  <1> DEFINE P(k) == \A g \in [1..k -> Nat] :
                       \E m \in {0} \cup {g[i] : i \in 1..k} : \A i \in 1..k : g[i] <= m
  <1>1. P(0)
    OBVIOUS
  <1>2. ASSUME NEW k \in Nat, P(k) PROVE P(k + 1)
    <2> SUFFICES ASSUME NEW g \in [1..(k + 1) -> Nat]
                 PROVE  \E m \in {0} \cup {g[i] : i \in 1..(k + 1)} : \A i \in 1..(k + 1) : g[i] <= m
      OBVIOUS
    <2> DEFINE h == [i \in 1..k |-> g[i]]
    <2>1. h \in [1..k -> Nat]
      OBVIOUS
    <2>2. PICK m \in {0} \cup {h[i] : i \in 1..k} : \A i \in 1..k : h[i] <= m
      BY <1>2, <2>1
    <2>3. m \in Nat /\ (m = 0 \/ \E i \in 1..k : m = g[i])
      BY <2>2
    <2>4. CASE g[k + 1] <= m
      <3>1. m \in {0} \cup {g[i] : i \in 1..(k + 1)}
        BY <2>3
      <3>2. \A i \in 1..(k + 1) : g[i] <= m
        BY <2>2, <2>4
      <3> QED
        BY <3>1, <3>2
    <2>5. CASE ~(g[k + 1] <= m)
      <3>1. g[k + 1] \in {0} \cup {g[i] : i \in 1..(k + 1)}
        OBVIOUS
      <3>2. \A i \in 1..(k + 1) : g[i] <= g[k + 1]
        BY <2>2, <2>3, <2>5
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>4, <2>5
  <1>3. \A k \in Nat : P(k)
    BY <1>1, <1>2, NatInduction
  <1> QED
    BY <1>3

\* `MaxCommit` bounds what its events commit.
LEMMA MaxCommitBound ==
  ASSUME NEW evs \in Seq(EvRec)
  PROVE  /\ MaxCommit(evs) \in Nat
         /\ \A i \in 1..Len(evs) : CommitOf(evs[i]) <= MaxCommit(evs)
  <1> DEFINE n == Len(evs)
             f == [i \in 1..n |-> CommitOf(evs[i])]
             M == {0} \cup {CommitOf(evs[i]) : i \in DOMAIN evs}
  <1>1. n \in Nat /\ DOMAIN evs = 1..n
    BY LenProperties
  <1>2. f \in [1..n -> Nat]
    BY CommitOfNat, ElementOfSeq
  <1>3. \E m \in {0} \cup {f[i] : i \in 1..n} : \A i \in 1..n : f[i] <= m
    BY <1>1, <1>2, FcnMax
  <1>4. \E m \in M : \A i \in DOMAIN evs : CommitOf(evs[i]) <= m
    BY <1>1, <1>3
  <1>5. MaxCommit(evs) \in M /\ \A i \in DOMAIN evs : CommitOf(evs[i]) <= MaxCommit(evs)
    BY <1>4 DEF MaxCommit
  <1>6. M \subseteq Nat
    BY <1>1, CommitOfNat, ElementOfSeq
  <1> QED
    BY <1>1, <1>5, <1>6

\* The events of a journal extended by `evs` commit at most the larger of what the journal's
\* events committed and `MaxCommit(evs)`.
LEMMA CommitExtend ==
  ASSUME NEW J \in Seq(EvRec), NEW evs \in Seq(EvRec), NEW c \in Nat,
         \A i \in 1..Len(J) : CommitOf(J[i]) <= c
  PROVE  /\ Max2(c, MaxCommit(evs)) \in Nat /\ c <= Max2(c, MaxCommit(evs))
         /\ \A i \in 1..Len(J \o evs) : CommitOf((J \o evs)[i]) <= Max2(c, MaxCommit(evs))
  <1>1. MaxCommit(evs) \in Nat /\ \A i \in 1..Len(evs) : CommitOf(evs[i]) <= MaxCommit(evs)
    BY MaxCommitBound
  <1>2. /\ Len(J \o evs) = Len(J) + Len(evs)
        /\ \A i \in 1..Len(J) + Len(evs) :
              (J \o evs)[i] = IF i <= Len(J) THEN J[i] ELSE evs[i - Len(J)]
    BY ConcatProperties
  <1>3. Len(J) \in Nat /\ Len(evs) \in Nat
    BY LenProperties
  <1>4. \A i \in 1..Len(J) : CommitOf(J[i]) \in Nat
    BY CommitOfNat, ElementOfSeq
  <1>5. c <= Max2(c, MaxCommit(evs)) /\ MaxCommit(evs) <= Max2(c, MaxCommit(evs))
        /\ Max2(c, MaxCommit(evs)) \in Nat
    BY <1>1 DEF Max2
  <1>6. \A i \in 1..Len(J \o evs) : CommitOf((J \o evs)[i]) <= Max2(c, MaxCommit(evs))
    <2> SUFFICES ASSUME NEW i \in 1..Len(J \o evs)
                 PROVE  CommitOf((J \o evs)[i]) <= Max2(c, MaxCommit(evs))
      OBVIOUS
    <2>1. CASE i <= Len(J)
      <3>1. (J \o evs)[i] = J[i] /\ i \in 1..Len(J)
        BY <1>2, <1>3, <2>1
      <3>2. CommitOf(J[i]) <= c /\ CommitOf(J[i]) \in Nat
        BY <1>4, <3>1
      <3> QED
        BY <1>5, <3>1, <3>2
    <2>2. CASE ~(i <= Len(J))
      <3>1. (J \o evs)[i] = evs[i - Len(J)] /\ i - Len(J) \in 1..Len(evs)
        BY <1>2, <1>3, <2>2
      <3>2. CommitOf(evs[i - Len(J)]) <= MaxCommit(evs) /\ CommitOf(evs[i - Len(J)]) \in Nat
        BY <1>1, <3>1, CommitOfNat, ElementOfSeq
      <3> QED
        BY <1>1, <1>5, <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>5, <1>6

\* The concatenation of two sequences of events.
LEMMA ConcatEv ==
  ASSUME NEW s \in Seq(EvRec), NEW t \in Seq(EvRec)
  PROVE  /\ s \o t \in Seq(EvRec)
         /\ Len(s \o t) = Len(s) + Len(t)
         /\ \A i \in 1..Len(s) : (s \o t)[i] = s[i]
         /\ \A i \in 1..Len(t) : (s \o t)[Len(s) + i] = t[i]
  <1>1. Len(s) \in Nat /\ Len(t) \in Nat
    BY LenProperties
  <1> QED
    BY <1>1, ConcatProperties

(***************************************************************************)
(* An engine action's update of one life, and what it keeps.               *)
(***************************************************************************)

\* Life `l` becomes `new`: its journal extended by `evs`, the same tokens before it, the same
\* request to score, at least the tokens and the prefill's position it had, admitted anew only
\* with an empty journal; the tokens it writes come after those it had, a chunk of scores starts
\* at its prefill's position; its journal holds with the new committed position, which is no
\* smaller.
EngineUpdate(l, new, evs) ==
    /\ new \in LifeRec
    /\ evs \in Seq(EvRec)
    /\ new.journal = lives[l].journal \o evs
    /\ new.gen0 = lives[l].gen0 /\ new.score = lives[l].score
    /\ lives[l].made <= new.made
    /\ lives[l].pos <= new.pos
    /\ (new.adm # lives[l].adm => Len(lives[l].journal) = 0)
    /\ \A i \in 1..Len(evs) :
          /\ (evs[i].k = "Tok" => evs[i].a > lives[l].gen0 + lives[l].made)
          /\ (evs[i].k = "Scores" => evs[i].a = lives[l].pos)
    /\ JournalC(new, committed')
    /\ lives' = [lives EXCEPT ![l] = new]
    /\ committed' \in Nat /\ committed <= committed'
    /\ UNCHANGED <<st, re, mig, cons, adopted>>

LEMMA EngineKeep ==
  ASSUME FullInv, NEW l \in 1..Len(lives), NEW new, NEW evs, EngineUpdate(l, new, evs)
  PROVE  (JournalInv /\ OrderInv /\ TokInv /\ ScoreInv /\ CommitInv)'
  <1> USE DEF EngineUpdate
  <1>1. /\ lives \in Seq(LifeRec) /\ Len(lives) >= 1 /\ DOMAIN lives = 1..Len(lives)
        /\ IndInv
    BY DomainLives DEF FullInv, IndInv, TypeInv
  <1>2. /\ lives' \in Seq(LifeRec) /\ Len(lives') = Len(lives)
        /\ \A j \in 1..Len(lives) : j # l => lives'[j] = lives[j]
        /\ lives'[l] = new
    BY <1>1, ReplaceLife
  <1>3. committed \in Nat
    BY DEF FullInv, CommitInv
  <1>4. JournalInv'
    <2>1. \A j \in 1..Len(lives) : JournalC(lives'[j], committed')
      <3> SUFFICES ASSUME NEW j \in 1..Len(lives) PROVE JournalC(lives'[j], committed')
        OBVIOUS
      <3>1. CASE j = l
        BY <1>2, <3>1
      <3>2. CASE j # l
        <4>1. JournalC(lives[j], committed)
          BY JournalNow DEF FullInv
        <4>2. lives[j] \in LifeRec
          BY <1>1, ElementOfSeq
        <4> QED
          BY <4>1, <4>2, <1>2, <1>3, <3>2, JournalMono
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <1>2, JournalPrimed
  \* The lives keep their tokens before them and their request to score, and gain tokens and
  \* prefill positions; only the life served may be admitted, with an empty journal.
  <1>5. \A k \in 1..Len(lives) :
           /\ lives'[k].gen0 = lives[k].gen0 /\ lives'[k].score = lives[k].score
           /\ lives[k].made \in Nat /\ lives'[k].made \in Nat /\ lives[k].made <= lives'[k].made
           /\ lives[k].pos \in Nat /\ lives'[k].pos \in Nat /\ lives[k].pos <= lives'[k].pos
           /\ (lives'[k].adm # lives[k].adm => k = l /\ Len(lives[k].journal) = 0)
    <2> SUFFICES ASSUME NEW k \in 1..Len(lives) PROVE
           /\ lives'[k].gen0 = lives[k].gen0 /\ lives'[k].score = lives[k].score
           /\ lives[k].made \in Nat /\ lives'[k].made \in Nat /\ lives[k].made <= lives'[k].made
           /\ lives[k].pos \in Nat /\ lives'[k].pos \in Nat /\ lives[k].pos <= lives'[k].pos
           /\ (lives'[k].adm # lives[k].adm => k = l /\ Len(lives[k].journal) = 0)
      OBVIOUS
    <2>1. lives[k] \in LifeRec /\ new \in LifeRec
      BY <1>1, ElementOfSeq
    <2>2. CASE k = l
      BY <1>2, <2>1, <2>2 DEF LifeRec
    <2>3. CASE k # l
      BY <1>2, <2>1, <2>3 DEF LifeRec
    <2> QED
      BY <2>2, <2>3
  \* The stream's journal is extended past what the stream holds, by `evs` when it reads `l`.
  <1>6. /\ st \in StRec /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn)
        /\ Jn \in Seq(EvRec) /\ Len(Jn) \in Nat
        /\ Jn' \in Seq(EvRec) /\ Len(Jn) <= Len(Jn')
        /\ \A i \in 1..Len(Jn) : Jn'[i] = Jn[i]
        /\ \A i \in (Len(Jn) + 1)..Len(Jn') :
              /\ st.life = l
              /\ i - Len(Jn) \in 1..Len(evs)
              /\ Jn'[i] = evs[i - Len(Jn)]
              /\ Jn' = new.journal
    <2>1. st \in StRec /\ st.life \in 0..Len(lives) /\ st.cur \in 0..Len(Jn)
      BY DEF FullInv, IndInv, TypeInv
    <2>2. CASE st.life = 0
      <3>1. Jn = <<>> /\ Jn' = <<>>
        BY <2>2 DEF Jn
      <3> QED
        BY <2>1, <3>1, EmptySeq
    <2>3. CASE st.life = l
      <3>1. Jn = lives[l].journal /\ Jn' = new.journal
        BY <1>2, <2>3 DEF Jn
      <3>2. WFSeq(lives[l].journal)
        BY <1>1, JournalWF
      <3>3. /\ Jn' \in Seq(EvRec) /\ Len(Jn') = Len(Jn) + Len(evs)
            /\ \A i \in 1..Len(Jn) : Jn'[i] = Jn[i]
            /\ \A i \in 1..Len(evs) : Jn'[Len(Jn) + i] = evs[i]
        BY <3>1, <3>2, ConcatEv DEF WFSeq
      <3>4. Len(Jn) \in Nat /\ Len(evs) \in Nat
        BY <3>1, <3>2, LenProperties DEF WFSeq
      <3>5. \A i \in (Len(Jn) + 1)..Len(Jn') :
               i - Len(Jn) \in 1..Len(evs) /\ Jn'[i] = evs[i - Len(Jn)]
        <4> SUFFICES ASSUME NEW i \in (Len(Jn) + 1)..Len(Jn')
                     PROVE  i - Len(Jn) \in 1..Len(evs) /\ Jn'[i] = evs[i - Len(Jn)]
          OBVIOUS
        <4>1. i - Len(Jn) \in 1..Len(evs) /\ i = Len(Jn) + (i - Len(Jn))
          BY <3>3, <3>4
        <4> QED
          BY <3>3, <4>1
      <3> QED
        BY <2>1, <2>3, <3>1, <3>2, <3>3, <3>4, <3>5 DEF WFSeq
    <2>4. CASE st.life # 0 /\ st.life # l
      <3>1. st.life \in 1..Len(lives)
        BY <2>1, <2>4
      <3>2. Jn = lives[st.life].journal /\ Jn' = Jn
        BY <1>2, <2>4, <3>1 DEF Jn
      <3>3. WFSeq(lives[st.life].journal)
        BY <1>1, <3>1, JournalWF
      <3> QED
        BY <2>1, <3>2, <3>3, LenProperties DEF WFSeq
    <2> QED
      BY <2>2, <2>3, <2>4
  <1>7. /\ re \in ReRec /\ mig \in MigRec /\ cons \in ConsRec
        /\ (mig.stage = "accept" => mig.life \in 1..Len(lives))
    BY <1>1 DEF FullInv, IndInv, TypeInv, LifeInv, Last
  <1>8. OrderInv'
    <2>1. st.life # 0 /\ st.cur >= 1 /\ cons.term = NONE /\ Terminal(Jn'[st.cur])
             => re.pending # NONE
      BY <1>6 DEF FullInv, OrderInv
    <2>2. st.life # 0 /\ st.cur >= 1 /\ lives'[st.life].adm => re.scheduled
      <3> SUFFICES ASSUME st.life # 0, st.cur >= 1, lives'[st.life].adm PROVE re.scheduled
        OBVIOUS
      <3>1. st.life \in 1..Len(lives)
        BY <1>6
      <3>2. lives[st.life].adm
        <4>1. CASE st.life = l /\ Len(lives[l].journal) = 0
          BY <4>1, <1>6 DEF Jn
        <4> QED
          BY <3>1, <4>1, <1>5
      <3> QED
        BY <3>1, <3>2 DEF FullInv, OrderInv
    <2> QED
      BY <2>1, <2>2, <1>2 DEF FullInv, OrderInv
  <1>9. TokInv'
    <2>1. mig.stage = "accept" => lives'[mig.life].gen0 = Len(cons.toks)
      BY <1>5, <1>7 DEF FullInv, TokInv
    <2>2. st.life # 0 =>
             /\ lives'[st.life].gen0 <= Len(cons.toks)
             /\ Len(cons.toks) <= lives'[st.life].gen0 + lives'[st.life].made
             /\ \A i \in 1..st.cur : Jn'[i].k = "Tok" => Jn'[i].a <= Len(cons.toks)
             /\ \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons.toks)
      <3> SUFFICES ASSUME st.life # 0 PROVE
             /\ lives'[st.life].gen0 <= Len(cons.toks)
             /\ Len(cons.toks) <= lives'[st.life].gen0 + lives'[st.life].made
             /\ \A i \in 1..st.cur : Jn'[i].k = "Tok" => Jn'[i].a <= Len(cons.toks)
             /\ \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons.toks)
        OBVIOUS
      <3>1. st.life \in 1..Len(lives)
        BY <1>6
      <3>2. /\ lives[st.life].gen0 <= Len(cons.toks)
            /\ Len(cons.toks) <= lives[st.life].gen0 + lives[st.life].made
            /\ \A i \in 1..st.cur : Jn[i].k = "Tok" => Jn[i].a <= Len(cons.toks)
            /\ \A i \in (st.cur + 1)..Len(Jn) : Jn[i].k = "Tok" => Jn[i].a > Len(cons.toks)
        BY DEF FullInv, TokInv
      <3>3. Len(cons.toks) \in Nat /\ lives[st.life].gen0 \in Nat
        BY <1>1, <1>7, <3>1, ElementOfSeq, LenProperties DEF ConsRec, LifeRec
      <3>4. \A i \in (Len(Jn) + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons.toks)
        <4> SUFFICES ASSUME NEW i \in (Len(Jn) + 1)..Len(Jn'), Jn'[i].k = "Tok"
                     PROVE  Jn'[i].a > Len(cons.toks)
          OBVIOUS
        <4>1. st.life = l /\ i - Len(Jn) \in 1..Len(evs) /\ Jn'[i] = evs[i - Len(Jn)]
          BY <1>6
        <4>2. evs[i - Len(Jn)].a > lives[l].gen0 + lives[l].made
          BY <4>1
        <4>3. /\ Len(cons.toks) <= lives[l].gen0 + lives[l].made
              /\ lives[l].gen0 \in Nat /\ lives[l].made \in Nat
          BY <3>2, <3>3, <4>1, <1>5
        <4>4. evs[i - Len(Jn)].a \in Nat
          BY <4>1, ElementOfSeq DEF EvRec
        <4> QED
          BY <3>3, <4>1, <4>2, <4>3, <4>4
      <3>5. \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Tok" => Jn'[i].a > Len(cons.toks)
        <4> SUFFICES ASSUME NEW i \in (st.cur + 1)..Len(Jn'), Jn'[i].k = "Tok"
                     PROVE  Jn'[i].a > Len(cons.toks)
          OBVIOUS
        <4>1. CASE i <= Len(Jn)
          BY <1>6, <3>2, <4>1
        <4>2. CASE i > Len(Jn)
          BY <1>6, <3>4, <4>2
        <4> QED
          BY <1>6, <4>1, <4>2
      <3> QED
        BY <1>5, <1>6, <3>1, <3>2, <3>3, <3>5
    <2>3. /\ E1_TokensExact' /\ Len(cons'.toks) <= MaxGen /\ E1_FinishedWhole'
          /\ (re'.hasRec => re'.toks = cons'.toks)
          /\ (mig'.stage # NONE => re'.hasRec /\ re'.hold /\ re'.open)
      BY DEF FullInv, TokInv, E1_TokensExact, E1_FinishedWhole
    <2> QED
      BY <2>1, <2>2, <2>3 DEF TokInv
  <1>10. ScoreInv'
    <2>1. st.life # 0 =>
             /\ \A i \in 1..st.cur : Jn'[i].k = "Scores" => Jn'[i].b + re.rep <= re.pp
             /\ \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Scores" => Jn'[i].a + re.rep >= re.pp
             /\ lives'[st.life].score => re.pp <= lives'[st.life].pos + re.rep
      <3> SUFFICES ASSUME st.life # 0 PROVE
             /\ \A i \in 1..st.cur : Jn'[i].k = "Scores" => Jn'[i].b + re.rep <= re.pp
             /\ \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Scores" => Jn'[i].a + re.rep >= re.pp
             /\ lives'[st.life].score => re.pp <= lives'[st.life].pos + re.rep
        OBVIOUS
      <3>1. st.life \in 1..Len(lives)
        BY <1>6
      <3>2. /\ \A i \in 1..st.cur : Jn[i].k = "Scores" => Jn[i].b + re.rep <= re.pp
            /\ \A i \in (st.cur + 1)..Len(Jn) : Jn[i].k = "Scores" => Jn[i].a + re.rep >= re.pp
            /\ lives[st.life].score => re.pp <= lives[st.life].pos + re.rep
        BY DEF FullInv, ScoreInv
      <3>3. re.pp \in Nat /\ re.rep \in Nat
        BY <1>7 DEF ReRec
      <3>4. \A i \in (Len(Jn) + 1)..Len(Jn') : Jn'[i].k = "Scores" => Jn'[i].a + re.rep >= re.pp
        <4> SUFFICES ASSUME NEW i \in (Len(Jn) + 1)..Len(Jn'), Jn'[i].k = "Scores"
                     PROVE  Jn'[i].a + re.rep >= re.pp
          OBVIOUS
        <4>1. st.life = l /\ i - Len(Jn) \in 1..Len(evs) /\ Jn'[i] = evs[i - Len(Jn)]
              /\ Jn' = new.journal
          BY <1>6
        <4>2. evs[i - Len(Jn)].a = lives[l].pos
          BY <4>1
        <4>3. i \in 1..Len(new.journal)
          BY <1>6, <4>1
        <4>4. new.score
          BY <4>1, <4>3 DEF JournalC, ScoreLife
        <4>5. lives[l].score
          BY <4>4
        <4> QED
          BY <3>2, <3>3, <4>1, <4>2, <4>5, <1>5
      <3>5. \A i \in (st.cur + 1)..Len(Jn') : Jn'[i].k = "Scores" => Jn'[i].a + re.rep >= re.pp
        <4> SUFFICES ASSUME NEW i \in (st.cur + 1)..Len(Jn'), Jn'[i].k = "Scores"
                     PROVE  Jn'[i].a + re.rep >= re.pp
          OBVIOUS
        <4>1. CASE i <= Len(Jn)
          BY <1>6, <3>2, <4>1
        <4>2. CASE i > Len(Jn)
          BY <1>6, <3>4, <4>2
        <4> QED
          BY <1>6, <4>1, <4>2
      <3>6. lives'[st.life].score => re.pp <= lives'[st.life].pos + re.rep
        BY <1>5, <3>1, <3>2, <3>3
      <3> QED
        BY <1>6, <3>2, <3>5, <3>6
    <2>2. mig.stage = "accept" /\ Len(cons.toks) = 0 =>
             /\ mig.rec.score = cons.asked
             /\ cons.asked => lives'[mig.life].score
      BY <1>5, <1>7 DEF FullInv, ScoreInv
    <2>3. cons.asked /\ Len(cons.toks) = 0 /\ st.life # 0 => lives'[st.life].score
      BY <1>5, <1>6 DEF FullInv, ScoreInv
    <2> QED
      BY <2>1, <2>2, <2>3 DEF FullInv, ScoreInv
  <1>11. CommitInv'
    <2>1. re.num \in Nat /\ re.resume \in Nat
      BY <1>7 DEF ReRec
    <2> QED
      BY <1>3, <2>1 DEF FullInv, CommitInv
  <1> QED
    BY <1>4, <1>8, <1>9, <1>10, <1>11

(***************************************************************************)
(* The life an engine action serves.                                       *)
(***************************************************************************)

\* A running life has the last place, no terminal event, a well-formed journal, and its journal
\* invariant.
LEMMA RunningLife ==
  ASSUME FullInv, NEW l \in DOMAIN lives, Running(l)
  PROVE  /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ lives[l] \in LifeRec
         /\ WFSeq(lives[l].journal) /\ NoTerm(lives[l].journal)
         /\ Len(lives[l].journal) \in Nat
         /\ JournalC(lives[l], committed)
         /\ committed \in Nat /\ nextUnit \in Nat
         /\ IndInv
  <1>1. IndInv
    BY DEF FullInv
  <1>2. l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ lives[l] \in LifeRec
        /\ WFSeq(lives[l].journal) /\ nextUnit \in Nat
    BY <1>1, EngineStart
  <1>3. NoTerm(lives[l].journal)
    BY <1>1, <1>2 DEF IndInv, LifeInv, Runs, Running, NoTerm
  <1>4. JournalC(lives[l], committed)
    BY <1>2, JournalNow DEF FullInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, LenProperties DEF FullInv, CommitInv, WFSeq

\* Appending an event that is no token, chunk of scores or Finished keeps the journal's tokens and
\* scores.
LEMMA AppendQuiet ==
  ASSUME NEW L \in LifeRec, NEW new \in LifeRec, NEW e \in EvRec,
         e.k \notin {"Tok", "Scores", "Fin"},
         new.journal = L.journal \o <<e>>,
         new.gen0 = L.gen0, new.made = L.made, new.pos = L.pos, new.score = L.score,
         TokLife(L), ScoreLife(L)
  PROVE  TokLife(new) /\ ScoreLife(new)
  <1> DEFINE J == L.journal
             J2 == new.journal
             m == Len(J)
  <1>1. J \in Seq(EvRec) /\ m \in Nat
    BY LenProperties DEF LifeRec
  <1>2. /\ Len(J2) = m + 1
        /\ \A i \in 1..m : J2[i] = J[i]
        /\ J2[m + 1] = e
    <2>1. <<e>> \in Seq(EvRec) /\ Len(<<e>>) = 1 /\ <<e>>[1] = e
      OBVIOUS
    <2> QED
      BY <1>1, <2>1, ConcatEv
  <1>3. \A i \in 1..Len(J2) : i \in 1..m \/ i = m + 1
    BY <1>1, <1>2
  <1>4. TokLife(new)
    BY <1>1, <1>2, <1>3 DEF TokLife
  <1>5. ScoreLife(new)
    BY <1>1, <1>2, <1>3 DEF ScoreLife
  <1> QED
    BY <1>4, <1>5

LEMMA AdmitFull ==
  ASSUME FullInv, NEW l \in DOMAIN lives, EAdmit(l)
  PROVE  FullInv'
  <1> DEFINE L == lives[l]
             e == Ev("Sched", nextUnit + 1, L.cached, 0, NONE)
             evs == <<e>>
             new == [L EXCEPT !.journal = L.journal \o evs, !.adm = TRUE]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(L.journal) /\ NoTerm(L.journal) /\ Len(L.journal) \in Nat
        /\ JournalC(L, committed) /\ committed \in Nat /\ nextUnit \in Nat /\ IndInv
    BY RunningLife DEF EAdmit
  <1>2. IndInv'
    BY <1>1, AdmitStep
  <1>3. /\ ~L.adm
        /\ committed' = Max2(committed, MaxCommit(evs))
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, adopted>>
    BY DEF EAdmit, Emit
  <1>4. e \in EvRec /\ e.k = "Sched" /\ evs \in Seq(EvRec)
    BY <1>1 DEF Ev, EvRec, EvKinds, CauseVals, LifeRec
  \* A running life the engine has not admitted wrote nothing: its events would be migratable
  \* ends, which are terminal.
  <1>5. L.journal = <<>>
    <2>1. \A i \in 1..Len(L.journal) : L.journal[i].k = "Mig"
      BY <1>1, <1>3 DEF JournalC, OrderLife
    <2>2. Len(L.journal) = 0
      <3> SUFFICES ASSUME Len(L.journal) # 0 PROVE FALSE
        OBVIOUS
      <3>1. 1 \in 1..Len(L.journal)
        BY <1>1
      <3>2. L.journal[1].k = "Mig" /\ ~Terminal(L.journal[1])
        BY <1>1, <2>1, <3>1 DEF NoTerm
      <3> QED
        BY <3>2 DEF Terminal
    <2> QED
      BY <1>1, <2>2, EmptySeq DEF WFSeq
  <1>6. new.journal = evs /\ Len(new.journal) = 1 /\ new.journal[1] = e
    <2>1. L.journal \o evs = evs
      BY <1>4, <1>5, ConcatEmptySeq
    <2> QED
      BY <1>1, <2>1 DEF LifeRec
  <1>7. new \in LifeRec /\ new.adm /\ new.journal = L.journal \o evs
        /\ new.gen0 = L.gen0 /\ new.made = L.made /\ new.pos = L.pos /\ new.score = L.score
        /\ new.declared = L.declared
    BY <1>1, <1>4, <1>6 DEF LifeRec
  <1>8. TokLife(new) /\ ScoreLife(new)
    <2>1. TokLife(L) /\ ScoreLife(L)
      BY <1>1 DEF JournalC
    <2>2. e \in EvRec /\ e.k \notin {"Tok", "Scores", "Fin"} /\ new.journal = L.journal \o <<e>>
      BY <1>4, <1>7
    <2> QED
      BY <1>1, <1>7, <2>1, <2>2, AppendQuiet
  <1>9. CommitLifeC(new, committed') /\ committed' \in Nat /\ committed <= committed'
    <2>1. /\ Max2(committed, MaxCommit(evs)) \in Nat /\ committed <= Max2(committed, MaxCommit(evs))
          /\ \A i \in 1..Len(L.journal \o evs) :
                CommitOf((L.journal \o evs)[i]) <= Max2(committed, MaxCommit(evs))
      BY <1>1, <1>4, CommitExtend DEF JournalC, CommitLifeC, WFSeq
    <2>2. L.declared <= committed /\ L.declared \in Nat
      BY <1>1 DEF JournalC, CommitLifeC, LifeRec
    <2> QED
      BY <1>1, <1>3, <1>7, <2>1, <2>2 DEF CommitLifeC
  <1>10. OrderLife(new)
    BY <1>6, <1>7, <1>4 DEF OrderLife
  <1>11. EngineUpdate(l, new, evs)
    BY <1>1, <1>3, <1>4, <1>5, <1>6, <1>7, <1>8, <1>9, <1>10, EmptySeq
       DEF EngineUpdate, JournalC, LifeRec
  <1> QED
    BY <1>1, <1>2, <1>11, EngineKeep DEF FullInv

LEMMA EndFull ==
  ASSUME FullInv, NEW l \in DOMAIN lives, NEW c \in Causes, EEnd(l, c)
  PROVE  FullInv'
  <1> DEFINE L == lives[l]
             e == Ev("Mig", nextUnit + 1, 0, 0, c)
             evs == <<e>>
             new == [L EXCEPT !.journal = L.journal \o evs, !.status = "migratable"]
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(L.journal) /\ NoTerm(L.journal) /\ Len(L.journal) \in Nat
        /\ JournalC(L, committed) /\ committed \in Nat /\ nextUnit \in Nat /\ IndInv
    BY RunningLife DEF EEnd
  <1>2. IndInv'
    BY <1>1, EndStep
  <1>3. /\ committed' = Max2(committed, MaxCommit(evs))
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, adopted>>
    BY DEF EEnd, Emit
  <1>4. e \in EvRec /\ e.k = "Mig" /\ evs \in Seq(EvRec)
    BY <1>1 DEF Ev, EvRec, EvKinds, CauseVals, Sizes
  <1>5. /\ Len(L.journal \o evs) = Len(L.journal) + 1
        /\ \A i \in 1..Len(L.journal) : (L.journal \o evs)[i] = L.journal[i]
        /\ (L.journal \o evs)[Len(L.journal) + 1] = e
    BY <1>1, <1>4, ConcatEv DEF WFSeq
  <1>6. new \in LifeRec /\ new.journal = L.journal \o evs /\ new.adm = L.adm
        /\ new.gen0 = L.gen0 /\ new.made = L.made /\ new.pos = L.pos /\ new.score = L.score
        /\ new.declared = L.declared
    <2>1. L.journal \o evs \in Seq(EvRec)
      BY <1>1, <1>4, ConcatEv DEF WFSeq
    <2> QED
      BY <1>1, <2>1 DEF LifeRec, Statuses
  <1>7. TokLife(new) /\ ScoreLife(new)
    BY <1>1, <1>4, <1>6, AppendQuiet DEF JournalC
  <1>8. OrderLife(new)
    <2>1. CASE L.adm
      BY <1>1, <1>5, <1>6, <2>1 DEF JournalC, OrderLife
    <2>2. CASE ~L.adm
      <3>1. \A i \in 1..Len(L.journal) : L.journal[i].k = "Mig"
        BY <1>1, <2>2 DEF JournalC, OrderLife
      <3>2. \A i \in 1..Len(new.journal) : i \in 1..Len(L.journal) \/ i = Len(L.journal) + 1
        BY <1>1, <1>5, <1>6
      <3> QED
        BY <1>4, <1>5, <1>6, <2>2, <3>1, <3>2 DEF OrderLife
    <2> QED
      BY <2>1, <2>2
  <1>9. CommitLifeC(new, committed') /\ committed' \in Nat /\ committed <= committed'
    <2>1. /\ Max2(committed, MaxCommit(evs)) \in Nat /\ committed <= Max2(committed, MaxCommit(evs))
          /\ \A i \in 1..Len(L.journal \o evs) :
                CommitOf((L.journal \o evs)[i]) <= Max2(committed, MaxCommit(evs))
      BY <1>1, <1>4, CommitExtend DEF JournalC, CommitLifeC, WFSeq
    <2>2. L.declared <= committed /\ L.declared \in Nat
      BY <1>1 DEF JournalC, CommitLifeC, LifeRec
    <2> QED
      BY <1>1, <1>3, <1>6, <2>1, <2>2 DEF CommitLifeC
  <1>10. EngineUpdate(l, new, evs)
    BY <1>1, <1>3, <1>4, <1>6, <1>7, <1>8, <1>9 DEF EngineUpdate, JournalC, LifeRec
  <1> QED
    BY <1>1, <1>2, <1>10, EngineKeep DEF FullInv

LEMMA DecodeFull ==
  ASSUME FullInv, NEW l \in DOMAIN lives, NEW endc, EDecode(l, endc)
  PROVE  FullInv'
  <1> DEFINE L == lives[l]
             u == nextUnit + 1
             t == L.gen0 + L.made + 1
             finished == t = MaxGen
             tok == Ev("Tok", u, t, 0, NONE)
             tail == CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                       [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                       [] OTHER -> <<>>
             evs == <<tok>> \o tail
             status == CASE finished -> "finished" [] endc = "Drain" -> "migratable"
                         [] OTHER -> "running"
             new == [L EXCEPT !.journal = L.journal \o evs, !.status = status, !.made = L.made + 1]
             J == L.journal
             m == Len(J)
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(J) /\ NoTerm(J) /\ m \in Nat
        /\ JournalC(L, committed) /\ committed \in Nat /\ nextUnit \in Nat /\ IndInv
    BY RunningLife DEF EDecode
  <1>2. IndInv'
    BY <1>1, DecodeStep
  <1>3. /\ L.adm /\ L.pos = PromptLen /\ t <= MaxGen
        /\ endc \in DrainEnds /\ (endc = "Drain" => ~finished)
        /\ committed' = Max2(committed, MaxCommit(evs))
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, adopted>>
    BY DEF EDecode, Emit
  <1>4. L.gen0 \in Nat /\ L.made \in Nat /\ u \in Nat /\ t \in Nat /\ L.pos \in Nat
    BY <1>1 DEF LifeRec
  <1>5. /\ tok \in EvRec /\ tok.k = "Tok" /\ tok.a = t
        /\ tail \in Seq(EvRec) /\ Len(tail) \in {0, 1}
        /\ (Len(tail) = 1 => /\ tail[1].k \in {"Fin", "Mig"}
                             /\ (tail[1].k = "Fin" => finished))
    BY <1>4 DEF Ev, EvRec, EvKinds, CauseVals, AllCauses
  \* The events are known by these facts from here on.
  <1> HIDE DEF tok, tail
  <1>6. /\ evs \in Seq(EvRec) /\ Len(evs) = 1 + Len(tail) /\ evs[1] = tok
        /\ \A i \in 1..Len(tail) : evs[1 + i] = tail[i]
    <2>1. <<tok>> \in Seq(EvRec) /\ Len(<<tok>>) = 1 /\ <<tok>>[1] = tok
      BY <1>5
    <2>2. /\ <<tok>> \o tail \in Seq(EvRec) /\ Len(<<tok>> \o tail) = Len(<<tok>>) + Len(tail)
          /\ \A i \in 1..Len(<<tok>>) : (<<tok>> \o tail)[i] = <<tok>>[i]
          /\ \A i \in 1..Len(tail) : (<<tok>> \o tail)[Len(<<tok>>) + i] = tail[i]
      BY <1>5, <2>1, ConcatEv
    <2> QED
      BY <1>5, <2>1, <2>2
  <1>7. /\ new.journal = J \o evs
        /\ new.journal \in Seq(EvRec) /\ Len(new.journal) = m + 1 + Len(tail)
        /\ \A i \in 1..m : new.journal[i] = J[i]
        /\ new.journal[m + 1] = tok
        /\ (Len(tail) = 1 => new.journal[m + 2] = tail[1])
    <2>1. /\ J \o evs \in Seq(EvRec) /\ Len(J \o evs) = m + Len(evs)
          /\ \A i \in 1..m : (J \o evs)[i] = J[i]
          /\ \A i \in 1..Len(evs) : (J \o evs)[m + i] = evs[i]
      BY <1>1, <1>6, ConcatEv DEF WFSeq
    <2>2. new.journal = J \o evs
      BY <1>1 DEF LifeRec
    <2>3. Len(tail) \in Nat /\ Len(evs) = 1 + Len(tail) /\ 1 \in 1..Len(evs)
      BY <1>5, <1>6
    <2>4. (J \o evs)[m + 1] = tok
      BY <1>1, <1>6, <2>1, <2>3
    <2>5. Len(tail) = 1 => (J \o evs)[m + 2] = tail[1]
      <3> SUFFICES ASSUME Len(tail) = 1 PROVE (J \o evs)[m + 2] = tail[1]
        OBVIOUS
      <3>1. 2 \in 1..Len(evs) /\ evs[2] = tail[1]
        BY <1>6, <2>3
      <3> QED
        BY <1>1, <2>1, <3>1
    <2> QED
      BY <1>1, <2>1, <2>2, <2>3, <2>4, <2>5
  <1>8. \A i \in 1..Len(new.journal) : i \in 1..m \/ i = m + 1 \/ (Len(tail) = 1 /\ i = m + 2)
    BY <1>1, <1>5, <1>7
  <1>9. /\ new \in LifeRec /\ new.adm = L.adm /\ new.gen0 = L.gen0 /\ new.made = L.made + 1
        /\ new.pos = L.pos /\ new.score = L.score /\ new.declared = L.declared
    <2>1. status \in Statuses
      BY DEF Statuses
    <2> QED
      BY <1>1, <1>4, <1>7, <2>1 DEF LifeRec
  \* The life's update is known by these facts from here on.
  <1> HIDE DEF new, status
  <1>10. TokLife(L) /\ ScoreLife(L) /\ OrderLife(L)
    BY <1>1 DEF JournalC
  <1>11. OrderLife(new)
    <2>1. m >= 1 /\ J[1].k = "Sched"
      BY <1>3, <1>10 DEF OrderLife
    <2>2. new.adm /\ Len(new.journal) >= 1 /\ new.journal[1].k = "Sched"
      BY <1>1, <1>3, <1>5, <1>7, <1>9, <2>1
    <2> QED
      BY <2>2 DEF OrderLife
  <1>12. TokLife(new)
    <2>1. \A i \in 1..m : J[i].k = "Tok" => L.gen0 < J[i].a /\ J[i].a <= L.gen0 + L.made
      BY <1>10 DEF TokLife
    <2>2. \A i \in 1..m : J[i].k # "Fin"
      BY <1>1 DEF NoTerm, Terminal
    <2>3. \A i \in 1..m : J[i].a \in Nat
      BY <1>1, ElementOfSeq DEF WFSeq, EvRec
    <2>4. \A v \in (L.gen0 + 1)..(L.gen0 + L.made) : \E i \in 1..m : J[i].k = "Tok" /\ J[i].a = v
      BY <1>10 DEF TokLife
    <2>5. \A i, j \in 1..m : i < j /\ J[i].k = "Tok" /\ J[j].k = "Tok" => J[i].a < J[j].a
      BY <1>10 DEF TokLife
    <2>6. \A v \in (L.gen0 + 1)..(L.gen0 + (L.made + 1)) :
             \E i \in 1..Len(new.journal) : new.journal[i].k = "Tok" /\ new.journal[i].a = v
      <3> SUFFICES ASSUME NEW v \in (L.gen0 + 1)..(L.gen0 + (L.made + 1))
                   PROVE  \E i \in 1..Len(new.journal) : new.journal[i].k = "Tok" /\ new.journal[i].a = v
        OBVIOUS
      <3>1. CASE v = t
        <4>1. m + 1 \in 1..Len(new.journal)
          BY <1>1, <1>5, <1>7
        <4>2. new.journal[m + 1].k = "Tok" /\ new.journal[m + 1].a = v
          BY <1>5, <1>7, <3>1
        <4> QED
          BY <4>1, <4>2
      <3>2. CASE v # t
        <4>1. v \in (L.gen0 + 1)..(L.gen0 + L.made)
          BY <1>4, <3>2
        <4>2. PICK i \in 1..m : J[i].k = "Tok" /\ J[i].a = v
          BY <2>4, <4>1
        <4>3. i \in 1..Len(new.journal) /\ new.journal[i] = J[i]
          BY <1>1, <1>5, <1>7, <4>2
        <4> QED
          BY <4>2, <4>3
      <3> QED
        BY <3>1, <3>2
    <2>7. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Tok" =>
                L.gen0 < new.journal[i].a /\ new.journal[i].a <= L.gen0 + (L.made + 1)
      <3> SUFFICES ASSUME NEW i \in 1..Len(new.journal), new.journal[i].k = "Tok"
                   PROVE  L.gen0 < new.journal[i].a /\ new.journal[i].a <= L.gen0 + (L.made + 1)
        OBVIOUS
      <3>1. CASE i \in 1..m
        BY <1>4, <1>7, <2>1, <2>3, <3>1
      <3>2. CASE i = m + 1
        BY <1>4, <1>5, <1>7, <3>2
      <3>3. CASE Len(tail) = 1 /\ i = m + 2
        BY <1>5, <1>7, <3>3
      <3> QED
        BY <1>8, <3>1, <3>2, <3>3
    <2>8. \A i, j \in 1..Len(new.journal) :
             i < j /\ new.journal[i].k = "Tok" /\ new.journal[j].k = "Tok"
                => new.journal[i].a < new.journal[j].a
      <3> SUFFICES ASSUME NEW i \in 1..Len(new.journal), NEW j \in 1..Len(new.journal), i < j,
                          new.journal[i].k = "Tok", new.journal[j].k = "Tok"
                   PROVE  new.journal[i].a < new.journal[j].a
        OBVIOUS
      <3>1. ~(Len(tail) = 1 /\ j = m + 2) /\ ~(Len(tail) = 1 /\ i = m + 2)
        BY <1>5, <1>7
      <3>2. CASE j \in 1..m
        <4>1. i \in 1..m
          BY <1>1, <3>2
        <4> QED
          BY <1>7, <2>5, <3>2, <4>1
      <3>3. CASE j = m + 1
        <4>1. i \in 1..m
          BY <1>1, <3>3
        <4> QED
          BY <1>4, <1>5, <1>7, <2>1, <2>3, <3>3, <4>1
      <3> QED
        BY <1>8, <3>1, <3>2, <3>3
    <2>9. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Fin" =>
                i >= 2 /\ new.journal[i - 1].k = "Tok" /\ new.journal[i - 1].a = MaxGen
      <3> SUFFICES ASSUME NEW i \in 1..Len(new.journal), new.journal[i].k = "Fin"
                   PROVE  i >= 2 /\ new.journal[i - 1].k = "Tok" /\ new.journal[i - 1].a = MaxGen
        OBVIOUS
      <3>1. Len(tail) = 1 /\ i = m + 2 /\ finished
        <4>1. ~(i \in 1..m) /\ i # m + 1
          BY <1>5, <1>7, <2>2
        <4>2. Len(tail) = 1 /\ i = m + 2
          BY <1>8, <4>1
        <4> QED
          BY <1>5, <1>7, <4>2
      <3>2. i - 1 = m + 1 /\ i >= 2
        BY <1>1, <3>1
      <3> QED
        BY <1>5, <1>7, <3>1, <3>2
    <2>10. /\ new.pos <= PromptLen /\ ~(new.pos < PromptLen)
           /\ new.gen0 + new.made <= MaxGen
      BY <1>3, <1>4, <1>9
    <2> QED
      BY <1>9, <2>6, <2>7, <2>8, <2>9, <2>10 DEF TokLife
  <1>13. ScoreLife(new)
    <2>1. L.score => \E j \in 1..m : J[j].k = "Scores" /\ J[j].b = PromptLen
      BY <1>3, <1>10 DEF ScoreLife, Sizes
    <2> QED
      BY <1>5, <1>7, <1>8, <1>9, <1>10, <1>1, <2>1 DEF ScoreLife
  <1>14. CommitLifeC(new, committed') /\ committed' \in Nat /\ committed <= committed'
    <2>1. /\ Max2(committed, MaxCommit(evs)) \in Nat /\ committed <= Max2(committed, MaxCommit(evs))
          /\ \A i \in 1..Len(J \o evs) : CommitOf((J \o evs)[i]) <= Max2(committed, MaxCommit(evs))
      BY <1>1, <1>6, CommitExtend DEF JournalC, CommitLifeC, WFSeq
    <2>2. L.declared <= committed /\ L.declared \in Nat
      BY <1>1 DEF JournalC, CommitLifeC, LifeRec
    <2>3. new.journal = J \o evs
      BY <1>7
    <2> QED
      BY <1>1, <1>3, <1>9, <2>1, <2>2, <2>3 DEF CommitLifeC
  <1>15. \A i \in 1..Len(evs) :
            /\ (evs[i].k = "Tok" => evs[i].a > L.gen0 + L.made)
            /\ (evs[i].k = "Scores" => evs[i].a = L.pos)
    BY <1>4, <1>5, <1>6
  <1>16. EngineUpdate(l, new, evs)
    BY <1>1, <1>3, <1>4, <1>6, <1>7, <1>9, <1>11, <1>12, <1>13, <1>14, <1>15
       DEF EngineUpdate, JournalC, LifeRec
  <1> QED
    BY <1>1, <1>2, <1>16, EngineKeep DEF FullInv

LEMMA PrefillFull ==
  ASSUME FullInv, NEW l \in DOMAIN lives, NEW n \in 1..MaxChunk, NEW endc, EPrefill(l, n, endc)
  PROVE  FullInv'
  <1> DEFINE L == lives[l]
             u == nextUnit + 1
             b == Min2(L.pos + n, PromptLen)
             t == L.gen0 + L.made + 1
             sc == Ev("Scores", u, L.pos, b, NONE)
             scores == IF L.score THEN <<sc>> ELSE <<>>
             last == b = PromptLen
             handed == last /\ L.transfer /\ t < MaxGen
             finished == last /\ t = MaxGen
             body1 == IF last THEN Ev("Tok", u, t, 0, NONE) ELSE Ev("Commit", u, b, 0, NONE)
             body == <<body1>>
             tail == CASE finished -> <<Ev("Fin", u, 0, 0, NONE)>>
                       [] handed -> <<Ev("Mig", u, 0, 0, "Handoff")>>
                       [] endc = "Drain" -> <<Ev("Mig", u, 0, 0, "Drain")>>
                       [] OTHER -> <<>>
             status == CASE finished -> "finished"
                         [] handed \/ endc = "Drain" -> "migratable"
                         [] OTHER -> "running"
             evs == scores \o body \o tail
             new == [L EXCEPT !.journal = L.journal \o scores \o body \o tail,
                              !.status = status,
                              !.pos = b,
                              !.made = IF last THEN L.made + 1 ELSE L.made]
             J == L.journal
             m == Len(J)
             s == Len(scores)
  <1>1. /\ l \in 1..Len(lives) /\ lives \in Seq(LifeRec) /\ L \in LifeRec
        /\ WFSeq(J) /\ NoTerm(J) /\ m \in Nat
        /\ JournalC(L, committed) /\ committed \in Nat /\ nextUnit \in Nat /\ IndInv
    BY RunningLife DEF EPrefill
  <1>2. IndInv'
    BY <1>1, PrefillStep
  <1>3. /\ L.adm /\ L.pos < PromptLen
        /\ endc \in DrainEnds /\ (endc = "Drain" => ~finished /\ ~handed)
        /\ committed' = Max2(committed, MaxCommit(evs))
        /\ lives' = [lives EXCEPT ![l] = new]
        /\ UNCHANGED <<st, re, mig, cons, adopted>>
    BY DEF EPrefill, Emit
  <1>4. /\ L.gen0 \in Nat /\ L.made \in Nat /\ u \in Nat /\ L.pos \in Nat /\ b \in Nat
        /\ L.pos < b /\ b <= PromptLen
    BY <1>1, <1>3 DEF LifeRec, Min2
  <1>10. TokLife(L) /\ ScoreLife(L) /\ OrderLife(L)
    BY <1>1 DEF JournalC
  \* A life still in its prompt generated nothing: its first token is 1.
  <1>5. L.gen0 = 0 /\ L.made = 0 /\ t = 1
    BY <1>3, <1>4, <1>10 DEF TokLife
  <1>6. /\ sc \in EvRec /\ sc.k = "Scores" /\ sc.a = L.pos /\ sc.b = b
        /\ body1 \in EvRec /\ body1.k = (IF last THEN "Tok" ELSE "Commit")
        /\ (last => body1.a = t)
        /\ scores \in Seq(EvRec) /\ s \in {0, 1} /\ (s = 1 <=> L.score)
        /\ (s = 1 => scores[1] = sc)
        /\ body \in Seq(EvRec) /\ Len(body) = 1 /\ body[1] = body1
        /\ tail \in Seq(EvRec) /\ Len(tail) \in {0, 1}
        /\ (Len(tail) = 1 => /\ tail[1].k \in {"Fin", "Mig"}
                             /\ (tail[1].k = "Fin" => finished))
    BY <1>4, <1>5 DEF Ev, EvRec, EvKinds, CauseVals, AllCauses
  \* The events are known by these facts from here on.
  <1> HIDE DEF sc, scores, body1, body, tail
  <1>7. /\ evs \in Seq(EvRec) /\ Len(evs) = s + 1 + Len(tail)
        /\ (s = 1 => evs[1] = sc)
        /\ evs[s + 1] = body1
        /\ (Len(tail) = 1 => evs[s + 2] = tail[1])
    <2>1. /\ scores \o body \in Seq(EvRec) /\ Len(scores \o body) = s + 1
          /\ \A i \in 1..s : (scores \o body)[i] = scores[i]
          /\ (scores \o body)[s + 1] = body1
      <3>1. /\ scores \o body \in Seq(EvRec) /\ Len(scores \o body) = Len(scores) + Len(body)
            /\ \A i \in 1..Len(scores) : (scores \o body)[i] = scores[i]
            /\ \A i \in 1..Len(body) : (scores \o body)[Len(scores) + i] = body[i]
        BY <1>6, ConcatEv
      <3> QED
        BY <1>6, <3>1
    <2>2. /\ evs \in Seq(EvRec) /\ Len(evs) = s + 1 + Len(tail)
          /\ \A i \in 1..(s + 1) : evs[i] = (scores \o body)[i]
          /\ \A i \in 1..Len(tail) : evs[s + 1 + i] = tail[i]
      <3>1. /\ evs \in Seq(EvRec) /\ Len(evs) = Len(scores \o body) + Len(tail)
            /\ \A i \in 1..Len(scores \o body) : evs[i] = (scores \o body)[i]
            /\ \A i \in 1..Len(tail) : evs[Len(scores \o body) + i] = tail[i]
        BY <1>6, <2>1, ConcatEv
      <3> QED
        BY <1>6, <2>1, <3>1
    <2> QED
      BY <1>6, <2>1, <2>2
  <1>8. /\ new.journal = J \o evs /\ new.journal \in Seq(EvRec)
        /\ Len(new.journal) = m + s + 1 + Len(tail)
        /\ \A i \in 1..m : new.journal[i] = J[i]
        /\ (s = 1 => new.journal[m + 1] = sc)
        /\ new.journal[m + s + 1] = body1
        /\ (Len(tail) = 1 => new.journal[m + s + 2] = tail[1])
    <2>1. J \o scores \o body \o tail = J \o evs
      <3>1. J \in Seq(EvRec)
        BY <1>1 DEF WFSeq
      <3>2. (J \o scores) \o body = J \o (scores \o body)
        BY <1>6, <3>1, ConcatAssociative
      <3>3. scores \o body \in Seq(EvRec) /\ J \o scores \in Seq(EvRec)
        BY <1>6, <3>1, ConcatProperties
      <3>4. (J \o (scores \o body)) \o tail = J \o ((scores \o body) \o tail)
        BY <1>6, <3>1, <3>3, ConcatAssociative
      <3> QED
        BY <3>2, <3>4
    <2>2. new.journal = J \o evs
      BY <1>1, <2>1 DEF LifeRec
    <2>3. /\ J \o evs \in Seq(EvRec) /\ Len(J \o evs) = m + Len(evs)
          /\ \A i \in 1..m : (J \o evs)[i] = J[i]
          /\ \A i \in 1..Len(evs) : (J \o evs)[m + i] = evs[i]
      BY <1>1, <1>7, ConcatEv DEF WFSeq
    <2> QED
      BY <1>1, <1>6, <1>7, <2>2, <2>3
  <1>9. \A i \in 1..Len(new.journal) :
           \/ i \in 1..m
           \/ s = 1 /\ i = m + 1
           \/ i = m + s + 1
           \/ Len(tail) = 1 /\ i = m + s + 2
    BY <1>1, <1>6, <1>8
  <1>11. /\ new \in LifeRec /\ new.adm = L.adm /\ new.gen0 = L.gen0
         /\ new.made = (IF last THEN L.made + 1 ELSE L.made)
         /\ new.pos = b /\ new.score = L.score /\ new.declared = L.declared
    <2>1. status \in Statuses
      BY DEF Statuses
    <2> QED
      BY <1>1, <1>4, <1>8, <2>1 DEF LifeRec
  \* The life's update is known by these facts from here on.
  <1> HIDE DEF new, status
  \* No token is in the journal yet, nor a Finished.
  <1>12. \A i \in 1..m : J[i].k # "Tok" /\ J[i].k # "Fin"
    <2>1. \A i \in 1..m : J[i].k = "Tok" => L.gen0 < J[i].a /\ J[i].a <= L.gen0 + L.made
      BY <1>10 DEF TokLife
    <2>2. \A i \in 1..m : J[i].a \in Nat
      BY <1>1, ElementOfSeq DEF WFSeq, EvRec
    <2> QED
      BY <1>1, <1>5, <2>1, <2>2 DEF NoTerm, Terminal
  <1>13. OrderLife(new)
    <2>1. m >= 1 /\ J[1].k = "Sched"
      BY <1>3, <1>10 DEF OrderLife
    <2>2. new.adm /\ Len(new.journal) >= 1 /\ new.journal[1].k = "Sched"
      BY <1>1, <1>3, <1>6, <1>8, <1>11, <2>1
    <2> QED
      BY <2>2 DEF OrderLife
  <1>14. TokLife(new)
    <2>1. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Tok" => i = m + s + 1 /\ last /\ new.journal[i].a = 1
      BY <1>5, <1>6, <1>8, <1>9, <1>12
    <2>2. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Fin" => i = m + s + 2 /\ finished /\ Len(tail) = 1
      BY <1>6, <1>8, <1>9, <1>12
    <2>3. new.made = (IF last THEN 1 ELSE 0) /\ new.gen0 = 0
      BY <1>5, <1>11
    <2>4. last => new.journal[m + s + 1].k = "Tok" /\ new.journal[m + s + 1].a = 1
          /\ m + s + 1 \in 1..Len(new.journal)
      BY <1>1, <1>5, <1>6, <1>8
    <2> QED
      BY <1>1, <1>4, <1>6, <1>11, <2>1, <2>2, <2>3, <2>4, <1>5 DEF TokLife, Sizes
  <1>15. ScoreLife(new)
    <2>1. \A i \in 1..m : J[i].k = "Scores" =>
             /\ L.score /\ J[i].b <= L.pos
             /\ J[i].a = 0 \/ \E j \in 1..(i - 1) : J[j].k = "Scores" /\ J[j].b = J[i].a
      BY <1>10 DEF ScoreLife
    <2>2. \A i, j \in 1..m : i < j /\ J[i].k = "Scores" /\ J[j].k = "Scores" => J[i].b <= J[j].a
      BY <1>10 DEF ScoreLife
    <2>3. L.score /\ L.pos > 0 => \E j \in 1..m : J[j].k = "Scores" /\ J[j].b = L.pos
      BY <1>10 DEF ScoreLife
    <2>4. \A i \in 1..m : J[i].b \in Nat /\ J[i].a \in Nat
      BY <1>1, ElementOfSeq DEF WFSeq, EvRec
    <2>5. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Scores" => (i \in 1..m \/ (s = 1 /\ i = m + 1))
      BY <1>6, <1>8, <1>9
    <2>6. \A i \in 1..Len(new.journal) :
             new.journal[i].k = "Tok" => i = m + s + 1 /\ last
      BY <1>6, <1>8, <1>9, <1>12
    <2>7. \A i \in 1..Len(new.journal) : new.journal[i].k = "Scores" =>
             /\ new.score /\ new.journal[i].b <= new.pos
             /\ \/ new.journal[i].a = 0
                \/ \E j \in 1..(i - 1) : new.journal[j].k = "Scores" /\ new.journal[j].b = new.journal[i].a
      <3> SUFFICES ASSUME NEW i \in 1..Len(new.journal), new.journal[i].k = "Scores"
                   PROVE  /\ new.score /\ new.journal[i].b <= new.pos
                          /\ \/ new.journal[i].a = 0
                             \/ \E j \in 1..(i - 1) : new.journal[j].k = "Scores"
                                                    /\ new.journal[j].b = new.journal[i].a
        OBVIOUS
      <3>1. CASE i \in 1..m
        <4>1. /\ L.score /\ J[i].b <= L.pos
              /\ J[i].a = 0 \/ \E j \in 1..(i - 1) : J[j].k = "Scores" /\ J[j].b = J[i].a
          BY <1>8, <2>1, <3>1
        <4>2. new.journal[i] = J[i] /\ new.score /\ new.journal[i].b <= new.pos
          BY <1>4, <1>8, <1>11, <2>4, <3>1, <4>1
        <4>3. CASE J[i].a = 0
          BY <4>1, <4>2, <4>3
        <4>4. CASE J[i].a # 0
          <5>1. PICK j \in 1..(i - 1) : J[j].k = "Scores" /\ J[j].b = J[i].a
            BY <4>1, <4>4
          <5>2. j \in 1..m /\ new.journal[j] = J[j]
            BY <1>1, <1>8, <3>1, <5>1
          <5>3. new.journal[j].k = "Scores" /\ new.journal[j].b = new.journal[i].a
            BY <4>2, <5>1, <5>2
          <5> QED
            BY <4>2, <5>1, <5>3
        <4> QED
          BY <4>3, <4>4
      <3>2. CASE ~(i \in 1..m)
        <4>1. s = 1 /\ i = m + 1 /\ new.journal[i] = sc /\ L.score
          BY <1>6, <1>8, <2>5, <3>2
        <4>2. L.pos = 0 \/ \E j \in 1..m : J[j].k = "Scores" /\ J[j].b = L.pos
          BY <1>4, <2>3, <4>1
        <4>3. new.score /\ new.journal[i].b <= new.pos /\ new.journal[i].a = L.pos
          BY <1>4, <1>6, <1>11, <4>1
        <4>4. CASE L.pos = 0
          BY <4>3, <4>4
        <4>5. CASE L.pos # 0
          <5>1. PICK j \in 1..m : J[j].k = "Scores" /\ J[j].b = L.pos
            BY <4>2, <4>5
          <5>2. j \in 1..(i - 1) /\ new.journal[j] = J[j]
            BY <1>1, <1>8, <4>1, <5>1
          <5>3. new.journal[j].k = "Scores" /\ new.journal[j].b = new.journal[i].a
            BY <4>3, <5>1, <5>2
          <5> QED
            BY <4>3, <5>2, <5>3
        <4> QED
          BY <4>4, <4>5
      <3> QED
        BY <3>1, <3>2
    <2>8. \A i, j \in 1..Len(new.journal) :
             i < j /\ new.journal[i].k = "Scores" /\ new.journal[j].k = "Scores"
                => new.journal[i].b <= new.journal[j].a
      <3> SUFFICES ASSUME NEW i \in 1..Len(new.journal), NEW j \in 1..Len(new.journal), i < j,
                          new.journal[i].k = "Scores", new.journal[j].k = "Scores"
                   PROVE  new.journal[i].b <= new.journal[j].a
        OBVIOUS
      <3>1. i \in 1..m
        BY <1>1, <2>5
      <3>2. CASE j \in 1..m
        BY <1>8, <2>2, <3>1, <3>2
      <3>3. CASE ~(j \in 1..m)
        <4>1. s = 1 /\ j = m + 1 /\ new.journal[j] = sc
          BY <1>6, <1>8, <2>5, <3>3
        <4> QED
          BY <1>6, <1>8, <2>1, <3>1, <4>1
      <3> QED
        BY <3>2, <3>3
    <2>9. new.score /\ new.pos > 0 =>
             \E j \in 1..Len(new.journal) : new.journal[j].k = "Scores" /\ new.journal[j].b = new.pos
      <3> SUFFICES ASSUME new.score
                   PROVE  \E j \in 1..Len(new.journal) :
                             new.journal[j].k = "Scores" /\ new.journal[j].b = new.pos
        OBVIOUS
      <3>1. s = 1 /\ m + 1 \in 1..Len(new.journal) /\ new.journal[m + 1] = sc
        BY <1>1, <1>6, <1>8, <1>11
      <3>2. new.journal[m + 1].k = "Scores" /\ new.journal[m + 1].b = new.pos
        BY <1>6, <1>11, <3>1
      <3> QED
        BY <3>1, <3>2
    <2>10. new.score =>
             \A i \in 1..Len(new.journal) :
                new.journal[i].k = "Tok" =>
                   \E j \in 1..(i - 1) : new.journal[j].k = "Scores" /\ new.journal[j].b = PromptLen
      BY <1>1, <1>6, <1>8, <1>11, <2>6
    <2> QED
      BY <2>7, <2>8, <2>9, <2>10 DEF ScoreLife
  <1>16. CommitLifeC(new, committed') /\ committed' \in Nat /\ committed <= committed'
    <2>1. /\ Max2(committed, MaxCommit(evs)) \in Nat /\ committed <= Max2(committed, MaxCommit(evs))
          /\ \A i \in 1..Len(J \o evs) : CommitOf((J \o evs)[i]) <= Max2(committed, MaxCommit(evs))
      BY <1>1, <1>7, CommitExtend DEF JournalC, CommitLifeC, WFSeq
    <2>2. L.declared <= committed /\ L.declared \in Nat
      BY <1>1 DEF JournalC, CommitLifeC, LifeRec
    <2> QED
      BY <1>1, <1>3, <1>8, <1>11, <2>1, <2>2 DEF CommitLifeC
  <1>17. \A i \in 1..Len(evs) :
            /\ (evs[i].k = "Tok" => evs[i].a > L.gen0 + L.made)
            /\ (evs[i].k = "Scores" => evs[i].a = L.pos)
    <2>1. \A i \in 1..Len(evs) : (i = 1 /\ s = 1) \/ i = s + 1 \/ (Len(tail) = 1 /\ i = s + 2)
      BY <1>6, <1>7
    <2> QED
      BY <1>5, <1>6, <1>7, <2>1
  <1>18. EngineUpdate(l, new, evs)
    BY <1>1, <1>3, <1>4, <1>7, <1>8, <1>11, <1>13, <1>14, <1>15, <1>16, <1>17
       DEF EngineUpdate, JournalC, LifeRec
  <1> QED
    BY <1>1, <1>2, <1>18, EngineKeep DEF FullInv

LEMMA EngineNextFull ==
  ASSUME FullInv, EngineNext
  PROVE  FullInv'
  <1>1. PICK l \in DOMAIN lives :
          \/ EngineStep(l)
          \/ \E n \in 1..MaxChunk : EPrefill(l, n, "Drain")
          \/ EDecode(l, "Drain")
          \/ \E c \in Causes : EEnd(l, c)
    BY DEF EngineNext
  <1> QED
    BY <1>1, AdmitFull, PrefillFull, DecodeFull, EndFull DEF EngineStep
=============================================================================
