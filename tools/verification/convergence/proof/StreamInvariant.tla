--------------------------- MODULE StreamInvariant ---------------------------
(***************************************************************************)
(* The invariant of the engines' streams (`StreamInv`): each world's       *)
(* stream of jobs and batches determines, at every position, the graph     *)
(* generation every bucket runs (`GraphAt`) and the generations released   *)
(* so far (`ReleasedAt`); every rank's graph table and released set are    *)
(* those of its position in its world's stream; a bucket is switched, and  *)
(* a rollback goes back, only to graphs every rank of the world captured;  *)
(* and no position runs a released generation. It is the engines' own     *)
(* protocol: the daemon's inputs, the effects carried out and the requests *)
(* change none of it but an engine's life.                                *)
(*                                                                         *)
(* It gives three of C2's formulas: one batch runs one generation's graphs *)
(* on every rank (`OneGeneration`), on graphs the rank holds               *)
(* (`HeldGraphs`), and no batch runs a generation a rollback job before it *)
(* in its stream released (`RolledBackInStream`, the first conjunct of     *)
(* `NoNewAfterRollback`).                                                  *)
(***************************************************************************)
EXTENDS ConvergenceTypeInvariant

(* Each launch's world is one of the worlds: its head is its own head. The  *)
(* daemon names an engine's world by its scheduler node's main process,     *)
(* whose world is its own (backends/daemon/src/updates/update.rs, `Node`,   *)
(* and the target launches' `head`).                                        *)
ASSUME HeadsAssumption == \A l \in Launches : Info[l].head \in Worlds

EFields == {"life", "gst", "gen", "next", "numbered", "whole", "shrink", "lend", "helloed", "update"}
GStates == {"steady", "preparing", "prepared", "switching", "trial"}

(* The graph table and the released generations after the first `k` items  *)
(* of the stream `s`.                                                       *)
GraphStep(gm, j) ==
    CASE j.k = "bucket"   -> [gm EXCEPT ![j.b] = j.g]
      [] j.k = "rollback" -> [b \in Buckets |-> j.kept]
      [] OTHER            -> gm

GraphAt(s, k) == FoldRange(k, [b \in Buckets |-> 1], LAMBDA gm, idx : GraphStep(gm, s[idx]))

ReleasedAt(s, k) == {s[j].g : j \in {idx \in 1..k : s[idx].k \in {"rollback", "release"}}}

StreamTypeOK ==
    /\ DOMAIN eng = Launches
    /\ \A l \in Launches :
          /\ DOMAIN eng[l] = EFields /\ eng[l].gst \in GStates
          /\ eng[l].gen \in Nat \ {0} /\ eng[l].next \in Nat /\ eng[l].numbered \in Nat \ {0}
          /\ eng[l].whole \in BOOLEAN
    /\ DOMAIN stream = Worlds /\ \A w \in Worlds : IsSeq(stream[w])
    /\ DOMAIN pos = Launches /\ \A l \in Launches : pos[l] \in 1..(Len(stream[Info[l].head]) + 1)
    /\ DOMAIN graph = Launches /\ DOMAIN installed = Launches /\ DOMAIN released = Launches
    /\ DOMAIN switching = Worlds /\ \A w \in Worlds : switching[w] \subseteq Buckets

(* An engine numbers its generations: the one it prepares is the newest.    *)
LaunchInv(l) ==
    /\ eng[l].gen <= eng[l].numbered
    /\ eng[l].gst = "steady" => eng[l].next = 0
    /\ eng[l].gst # "steady" => eng[l].next = eng[l].numbered /\ eng[l].gen < eng[l].next

WorldStreamInv(w) ==
    LET s == stream[w]
        L == Len(s)
        e == eng[w]
    IN /\ \A i \in 1..L :
             /\ s[i].k = "bucket" =>
                   s[i].b \in Buckets /\ \A r \in RanksOf(w) : <<s[i].b, s[i].g>> \in installed[r]
             /\ s[i].k = "rollback" => \A r \in RanksOf(w), b \in Buckets : <<b, s[i].kept>> \in installed[r]
             /\ s[i].k = "batch" => s[i].b \in Buckets
       /\ \A r \in RanksOf(w), b \in Buckets : <<b, e.gen>> \in installed[r]
       /\ e.gst \in {"steady", "preparing", "prepared"} => \A b \in Buckets : GraphAt(s, L)[b] = e.gen
       /\ e.gst \in {"switching", "trial"} =>
             /\ \A b \in Buckets : GraphAt(s, L)[b] = IF b \in switching[w] THEN e.next ELSE e.gen
             /\ \A b \in switching[w], r \in RanksOf(w) : <<b, e.next>> \in installed[r]
             /\ (e.whole \/ e.gst = "trial") => (Buckets # {} => switching[w] # {})
       /\ e.gen \notin ReleasedAt(s, L)
       /\ e.gst # "steady" => \A x \in ReleasedAt(s, L) : x < e.next
       /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered
       /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)

RankInv(r) ==
    /\ graph[r] = GraphAt(stream[Info[r].head], pos[r] - 1)
    /\ released[r] = ReleasedAt(stream[Info[r].head], pos[r] - 1)
    /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]

RanInv ==
    \A x \in ran :
        /\ x[1] \in Worlds
        /\ x[2] \in 1..Len(stream[x[1]])
        /\ stream[x[1]][x[2]].k = "batch"
        /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]

StreamInv ==
    /\ StreamTypeOK
    /\ \A l \in Launches : LaunchInv(l)
    /\ \A w \in Worlds : WorldStreamInv(w)
    /\ \A r \in Launches : RankInv(r)
    /\ ~misrun
    /\ RanInv

(* The first conjunct of `NoNewAfterRollback`.                              *)
RolledBackInStream ==
    \A x \in ran :
        LET w == x[1]
            i == x[2]
            g == x[4]
        IN \A j \in 1..(i - 1) : stream[w][j].k = "rollback" => stream[w][j].g # g

-----------------------------------------------------------------------------
(* `FoldRange` at zero and at a successor.                                  *)

THEOREM FoldRangeZero ==
  ASSUME NEW base, NEW Op(_, _)
  PROVE  FoldRange(0, base, Op) = base
  <1>1. \E f : /\ f = [i \in 0..0 |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
               /\ FoldRange(0, base, Op) = f[0]
    <2>1. 0 \in Nat
      OBVIOUS
    <2> QED
      BY ONLY <2>1, FoldRangeDef, IsaM("blast")
  <1>2. PICK f : /\ f = [i \in 0..0 |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
                 /\ FoldRange(0, base, Op) = f[0]
    BY ONLY <1>1, IsaM("blast")
  <1> QED
    BY <1>2

THEOREM FoldRangeSucc ==
  ASSUME NEW k \in Nat, NEW base, NEW Op(_, _)
  PROVE  FoldRange(k + 1, base, Op) = Op(FoldRange(k, base, Op), k + 1)
  <1>0. k + 1 \in Nat
    OBVIOUS
  <1>1. \E f : /\ f = [i \in 0..k |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
               /\ FoldRange(k, base, Op) = f[k]
    BY ONLY FoldRangeDef, k \in Nat, IsaM("blast")
  <1>2. \E f : /\ f = [i \in 0..(k + 1) |-> IF i = 0 THEN base ELSE Op(f[i - 1], i)]
               /\ FoldRange(k + 1, base, Op) = f[k + 1]
    BY ONLY <1>0, FoldRangeDef, IsaM("blast")
  <1>3. PICK f1 : /\ f1 = [i \in 0..k |-> IF i = 0 THEN base ELSE Op(f1[i - 1], i)]
                  /\ FoldRange(k, base, Op) = f1[k]
    BY ONLY <1>1, IsaM("blast")
  <1>4. PICK f2 : /\ f2 = [i \in 0..(k + 1) |-> IF i = 0 THEN base ELSE Op(f2[i - 1], i)]
                  /\ FoldRange(k + 1, base, Op) = f2[k + 1]
    BY ONLY <1>2, IsaM("blast")
  <1>5. \A m \in Nat : m <= k => f1[m] = f2[m]
    <2> DEFINE Ind(m) == m <= k => f1[m] = f2[m]
    <2>1. Ind(0)
      BY <1>3, <1>4 DEF Ind
    <2>2. \A m \in Nat : Ind(m) => Ind(m + 1)
      <3> SUFFICES ASSUME NEW m \in Nat, Ind(m), m + 1 <= k PROVE f1[m + 1] = f2[m + 1]
        BY DEF Ind
      <3>1. m <= k /\ m + 1 \in 0..k /\ m + 1 \in 0..(k + 1) /\ m + 1 # 0 /\ (m + 1) - 1 = m
        OBVIOUS
      <3>2. f1[m] = f2[m]
        BY <3>1 DEF Ind
      <3> QED
        BY <1>3, <1>4, <3>1, <3>2
    <2>3. \A m \in Nat : Ind(m)
      <3> HIDE DEF Ind
      <3> QED
        BY ONLY <2>1, <2>2, NatInduction, IsaM("blast")
    <2> QED
      BY <2>3 DEF Ind
  <1>6. f1[k] = f2[k] /\ f2[k + 1] = Op(f2[k], k + 1)
    BY <1>4, <1>5
  <1> QED
    BY <1>3, <1>4, <1>6

-----------------------------------------------------------------------------
(* The graph table and the released generations along a stream.            *)

LEMMA GraphAtZero ==
  ASSUME NEW s
  PROVE  GraphAt(s, 0) = [b \in Buckets |-> 1]
  BY FoldRangeZero DEF GraphAt

LEMMA GraphAtSucc ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  GraphAt(s, k + 1) = GraphStep(GraphAt(s, k), s[k + 1])
  <1> DEFINE base == [b \in Buckets |-> 1]
             Op(gm, idx) == GraphStep(gm, s[idx])
  <1>1. FoldRange(k + 1, base, Op) = Op(FoldRange(k, base, Op), k + 1)
    <2> HIDE DEF base, Op
    <2> QED
      BY ONLY FoldRangeSucc, k \in Nat, IsaM("blast")
  <1> QED
    BY <1>1 DEF GraphAt, base, Op

LEMMA GraphAtDomain ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  DOMAIN GraphAt(s, k) = Buckets
  <1> DEFINE Ind(m) == DOMAIN GraphAt(s, m) = Buckets
  <1>1. Ind(0)
    BY GraphAtZero DEF Ind
  <1>2. \A m \in Nat : Ind(m) => Ind(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, Ind(m) PROVE DOMAIN GraphAt(s, m + 1) = Buckets
      BY DEF Ind
    <2>1. GraphAt(s, m + 1) = GraphStep(GraphAt(s, m), s[m + 1])
      BY GraphAtSucc
    <2> QED
      BY <2>1 DEF Ind, GraphStep
  <1>3. \A m \in Nat : Ind(m)
    <2> HIDE DEF Ind
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1> QED
    BY <1>3 DEF Ind

LEMMA GraphAtAgree ==
  ASSUME NEW s1, NEW s2, NEW k \in Nat, \A i \in 1..k : s1[i] = s2[i]
  PROVE  GraphAt(s1, k) = GraphAt(s2, k)
  <1> DEFINE Ind(m) == m <= k => GraphAt(s1, m) = GraphAt(s2, m)
  <1>1. Ind(0)
    BY GraphAtZero DEF Ind
  <1>2. \A m \in Nat : Ind(m) => Ind(m + 1)
    <2> SUFFICES ASSUME NEW m \in Nat, Ind(m), m + 1 <= k PROVE GraphAt(s1, m + 1) = GraphAt(s2, m + 1)
      BY DEF Ind
    <2>1. GraphAt(s1, m) = GraphAt(s2, m) /\ s1[m + 1] = s2[m + 1]
      BY DEF Ind
    <2> QED
      BY <2>1, GraphAtSucc
  <1>3. \A m \in Nat : Ind(m)
    <2> HIDE DEF Ind
    <2> QED
      BY ONLY <1>1, <1>2, NatInduction, IsaM("blast")
  <1> QED
    BY <1>3 DEF Ind

LEMMA ReleasedAtSucc ==
  ASSUME NEW s, NEW k \in Nat
  PROVE  ReleasedAt(s, k + 1) =
           IF s[k + 1].k \in {"rollback", "release"}
           THEN ReleasedAt(s, k) \cup {s[k + 1].g}
           ELSE ReleasedAt(s, k)
  <1>1. 1..(k + 1) = (1..k) \cup {k + 1}
    OBVIOUS
  <1>2. {idx \in 1..(k + 1) : s[idx].k \in {"rollback", "release"}} =
          IF s[k + 1].k \in {"rollback", "release"}
          THEN {idx \in 1..k : s[idx].k \in {"rollback", "release"}} \cup {k + 1}
          ELSE {idx \in 1..k : s[idx].k \in {"rollback", "release"}}
    BY <1>1
  <1> QED
    BY <1>2 DEF ReleasedAt

(* Appending item `j` to a stream: what it determined stays, and the new    *)
(* last position steps over `j`.                                            *)
LEMMA StreamAppend ==
  ASSUME NEW s, IsSeq(s), NEW j
  PROVE  LET s2 == Append(s, j)
             L == Len(s)
         IN /\ L \in Nat /\ IsSeq(s2) /\ Len(s2) = L + 1
            /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
            /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
            /\ GraphAt(s2, L + 1) = GraphStep(GraphAt(s, L), j)
            /\ ReleasedAt(s2, L + 1) = IF j.k \in {"rollback", "release"}
                                       THEN ReleasedAt(s, L) \cup {j.g} ELSE ReleasedAt(s, L)
  <1> DEFINE s2 == Append(s, j)
             L == Len(s)
  <1>1. L \in Nat /\ IsSeq(s2) /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
    BY IsSeqLen, IsSeqAppend
  <1>2. \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
    <2> SUFFICES ASSUME NEW k \in 0..L PROVE GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
      OBVIOUS
    <2>1. k \in Nat /\ \A i \in 1..k : s2[i] = s[i]
      BY <1>1
    <2>2. GraphAt(s2, k) = GraphAt(s, k)
      BY <2>1, GraphAtAgree
    <2> QED
      BY <2>1, <2>2 DEF ReleasedAt
  <1>3. GraphAt(s2, L + 1) = GraphStep(GraphAt(s, L), j)
    BY <1>1, <1>2, GraphAtSucc
  <1>4. ReleasedAt(s2, L + 1) = IF j.k \in {"rollback", "release"} THEN ReleasedAt(s, L) \cup {j.g} ELSE ReleasedAt(s, L)
    BY <1>1, <1>2, ReleasedAtSucc
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

LEMMA AtMostOne ==
  ASSUME NEW S, \A x, y \in S : x = y
  PROVE  Cardinality(S) <= 1
  <1>1. CASE S = {}
    BY <1>1, FS_EmptySet
  <1>2. CASE S # {}
    <2>1. PICK x \in S : TRUE
      BY <1>2
    <2>2. S = {x}
      BY <2>1
    <2> QED
      BY <2>2, FS_Singleton
  <1> QED
    BY <1>1, <1>2

-----------------------------------------------------------------------------
(* Initiation and what the invariant gives.                                 *)

LEMMA StreamInit == Init => StreamInv
  <1> SUFFICES ASSUME Init PROVE StreamInv
    OBVIOUS
  <1>1. \A w \in Worlds : stream[w] = << >> /\ IsSeq(stream[w]) /\ Len(stream[w]) = 0
    BY IsSeqEmpty DEF Init
  <1>2. \A l \in Launches : eng[l].gst = "steady" /\ eng[l].gen = 1 /\ eng[l].next = 0 /\ eng[l].numbered = 1
                            /\ DOMAIN eng[l] = EFields /\ eng[l].whole = FALSE
    BY DEF Init, EFields
  <1>3. \A l \in Launches : pos[l] = 1 /\ Info[l].head \in Worlds
    BY HeadsAssumption DEF Init
  <1>4. GraphAt(<< >>, 0) = [b \in Buckets |-> 1] /\ ReleasedAt(<< >>, 0) = {}
    BY GraphAtZero DEF ReleasedAt
  <1>5. StreamTypeOK
    <2>1. /\ DOMAIN eng = Launches /\ DOMAIN stream = Worlds /\ DOMAIN pos = Launches
          /\ DOMAIN graph = Launches /\ DOMAIN installed = Launches /\ DOMAIN released = Launches
          /\ DOMAIN switching = Worlds /\ (\A w \in Worlds : switching[w] = {})
      BY DEF Init
    <2>2. \A l \in Launches : pos[l] \in 1..Len(stream[Info[l].head]) + 1
      BY <1>1, <1>3
    <2> QED
      BY <1>1, <1>2, <2>1, <2>2 DEF StreamTypeOK, GStates
  <1>6. \A w \in Worlds : WorldStreamInv(w)
    <2> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)
      OBVIOUS
    <2>1. w \in Launches /\ stream[w] = << >> /\ Len(stream[w]) = 0
      BY <1>1 DEF Worlds
    <2>2. eng[w].gst = "steady" /\ eng[w].gen = 1 /\ eng[w].numbered = 1
      BY <1>2, <2>1
    <2>3. \A r \in RanksOf(w), b \in Buckets : <<b, 1>> \in installed[r]
      BY DEF Init, RanksOf
    <2>4. \A k \in 0..0, b \in Buckets : GraphAt(<< >>, k)[b] \notin ReleasedAt(<< >>, k)
      <3> SUFFICES ASSUME NEW k \in 0..0, NEW b \in Buckets
                   PROVE  GraphAt(<< >>, k)[b] \notin ReleasedAt(<< >>, k)
        OBVIOUS
      <3>1. k = 0
        OBVIOUS
      <3> QED
        BY <1>4, <3>1
    <2>5. 1..0 = {}
      OBVIOUS
    <2> QED
      BY <1>4, <2>1, <2>2, <2>3, <2>4, <2>5 DEF WorldStreamInv
  <1>7. \A r \in Launches : RankInv(r)
    BY <1>1, <1>3, <1>4 DEF RankInv, Init
  \* Each remaining conjunct of `StreamInv` on its own, so that no step expands `Init` beside it.
  <1>8. \A l \in Launches : LaunchInv(l)
    BY <1>2 DEF LaunchInv
  <1>9. ~misrun /\ ran = {}
    BY DEF Init
  <1>10. RanInv
    BY <1>9 DEF RanInv
  <1> QED
    BY <1>5, <1>6, <1>7, <1>8, <1>9, <1>10 DEF StreamInv

THEOREM StreamSafe ==
  ASSUME StreamInv
  PROVE  OneGeneration /\ HeldGraphs /\ RolledBackInStream
  <1>1. OneGeneration
    <2> SUFFICES ASSUME NEW w \in Worlds, NEW i \in 1..Len(stream[w])
                 PROVE  Cardinality({x[4] : x \in {y \in ran : y[1] = w /\ y[2] = i}}) <= 1
      BY DEF OneGeneration
    <2> DEFINE S == {x[4] : x \in {y \in ran : y[1] = w /\ y[2] = i}}
    <2>1. \A a, c \in S : a = c
      BY DEF S, StreamInv, RanInv
    <2> QED
      BY <2>1, AtMostOne
  <1>2. HeldGraphs
    BY DEF StreamInv, HeldGraphs
  <1>3. RolledBackInStream
    <2> SUFFICES ASSUME NEW x \in ran, NEW j \in 1..(x[2] - 1), stream[x[1]][j].k = "rollback"
                 PROVE  stream[x[1]][j].g # x[4]
      BY DEF RolledBackInStream
    <2> DEFINE w == x[1]
               i == x[2]
    <2>1. w \in Worlds /\ i \in 1..Len(stream[w]) /\ stream[w][i].k = "batch"
          /\ x[4] = GraphAt(stream[w], i - 1)[stream[w][i].b]
      BY DEF StreamInv, RanInv
    <2>2. Len(stream[w]) \in Nat /\ i - 1 \in 0..Len(stream[w])
      BY <2>1, IsSeqLen DEF StreamInv, StreamTypeOK
    <2>3. stream[w][i].b \in Buckets
      BY <2>1 DEF StreamInv, WorldStreamInv
    <2>4. x[4] \notin ReleasedAt(stream[w], i - 1)
      BY <2>1, <2>2, <2>3 DEF StreamInv, WorldStreamInv
    <2> QED
      BY <2>4 DEF ReleasedAt
  <1> QED
    BY <1>1, <1>2, <1>3

-----------------------------------------------------------------------------
(* A step that changes no stream, position, graph table, released set,     *)
(* switch or run, captures nothing but more, and changes no engine's       *)
(* generations keeps the invariant.                                         *)

SameGens(e1, e2) ==
    /\ DOMAIN e2 = EFields
    /\ e2.gst = e1.gst /\ e2.gen = e1.gen /\ e2.next = e1.next
    /\ e2.numbered = e1.numbered /\ e2.whole = e1.whole

LEMMA StreamFrame ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, released, switching, ran, misrun>>,
         DOMAIN installed' = Launches, \A l \in Launches : installed[l] \subseteq installed'[l],
         DOMAIN eng' = Launches, \A l \in Launches : SameGens(eng[l], eng'[l])
  PROVE  StreamInv'
  <1>1. StreamTypeOK'
    BY DEF StreamInv, StreamTypeOK, SameGens
  <1>2. \A l \in Launches : LaunchInv(l)'
    BY DEF StreamInv, LaunchInv, SameGens
  <1>3. \A w \in Worlds : WorldStreamInv(w)'
    <2> SUFFICES ASSUME NEW w \in Worlds PROVE WorldStreamInv(w)'
      OBVIOUS
    <2>1. WorldStreamInv(w)
      BY DEF StreamInv
    <2>2. RanksOf(w) \subseteq Launches /\ w \in Launches
      BY DEF RanksOf, Worlds
    <2>3. SameGens(eng[w], eng'[w])
      BY <2>2
    <2> QED
      BY <2>1, <2>2, <2>3 DEF WorldStreamInv, SameGens
  <1>4. \A r \in Launches : RankInv(r)'
    BY DEF StreamInv, RankInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4 DEF StreamInv, RanInv

LEMMA SameGensLife ==
  ASSUME NEW e, DOMAIN e = EFields, NEW f \in {"life", "shrink", "lend", "helloed", "update"}, NEW v
  PROVE  SameGens(e, [e EXCEPT ![f] = v])
  BY DEF SameGens, EFields

(* No engine changes, or one engine's life or greeting does.                 *)
LEMMA LifeFrame0 ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun, eng>>
  PROVE  StreamInv'
  <1>1. DOMAIN installed = Launches /\ DOMAIN eng = Launches /\ \A l \in Launches : DOMAIN eng[l] = EFields
    BY DEF StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, StreamFrame DEF SameGens

LEMMA LifeFrame ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>,
         NEW x, NEW v, eng' = [eng EXCEPT ![x].life = v]
  PROVE  StreamInv'
  <1>1. DOMAIN installed = Launches /\ DOMAIN eng = Launches /\ \A l \in Launches : DOMAIN eng[l] = EFields
    BY DEF StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, StreamFrame DEF SameGens, EFields

LEMMA HelloFrame ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>,
         NEW x, NEW v, eng' = [eng EXCEPT ![x].helloed = v]
  PROVE  StreamInv'
  <1>1. DOMAIN installed = Launches /\ DOMAIN eng = Launches /\ \A l \in Launches : DOMAIN eng[l] = EFields
    BY DEF StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, StreamFrame DEF SameGens, EFields

(* A drain: an engine's life and what it gives back and lends.             *)
LEMMA DrainFrame ==
  ASSUME StreamInv,
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>,
         NEW x, NEW v1, NEW v2, NEW v3,
         eng' = [eng EXCEPT ![x].life = v1, ![x].shrink = v2, ![x].lend = v3]
  PROVE  StreamInv'
  <1>1. DOMAIN eng' = Launches /\ \A l \in Launches : SameGens(eng[l], eng'[l])
    <2>1. DOMAIN eng = Launches /\ \A l \in Launches : DOMAIN eng[l] = EFields
      BY DEF StreamInv, StreamTypeOK
    <2> QED
      BY <2>1 DEF SameGens, EFields
  <1>2. DOMAIN installed = Launches
    BY DEF StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, <1>2, StreamFrame

-----------------------------------------------------------------------------
(* The engines an effect's end leaves: one engine's life changes at most.   *)

LEMMA EndsOfEng ==
  ASSUME NEW m, m.k \in EffectKinds, NEW env, DOMAIN env = {"eng", "pages", "req", "exits", "route"},
         NEW e \in EndsOf(m, env)
  PROVE  e.env.eng \in {env.eng, [env.eng EXCEPT ![m.launch].life = "starting"],
                        [env.eng EXCEPT ![m.launch].life = "stopped"],
                        [env.eng EXCEPT ![m.launch].life = "fenced"],
                        [env.eng EXCEPT ![Relaunch[m.launch]].life = "serving"],
                        [env.eng EXCEPT ![Restarts[m.replica]].life = "serving"],
                        [env.eng EXCEPT ![m.launch].life = IF env.eng[m.launch].life \in Living THEN "revoked"
                                                           ELSE env.eng[m.launch].life]}
  <1>1. e.env \in EndEnvs(m, env)
    BY EndsOfEnv
  <1>2. /\ [env EXCEPT !.eng[m.launch].life = "starting"].eng = [env.eng EXCEPT ![m.launch].life = "starting"]
        /\ Stopped(env, m.launch).eng = [env.eng EXCEPT ![m.launch].life = "stopped"]
        /\ EndRequests([env EXCEPT !.eng[m.launch].life = "fenced"], m.launch).eng
             = [env.eng EXCEPT ![m.launch].life = "fenced"]
        /\ [env EXCEPT !.eng[Relaunch[m.launch]].life = "serving"].eng
             = [env.eng EXCEPT ![Relaunch[m.launch]].life = "serving"]
        /\ Restarted(env, Restarts[m.replica]).eng = [env.eng EXCEPT ![Restarts[m.replica]].life = "serving"]
        /\ ClaimEffect(env, m).eng = env.eng
        /\ KeepEffect(env, m).eng = env.eng
        /\ Revoke(env, m.launch).eng = [env.eng EXCEPT ![m.launch].life = IF env.eng[m.launch].life \in Living
                                                                          THEN "revoked" ELSE env.eng[m.launch].life]
    BY DEF Stopped, EndRequests, Restarted, ClaimEffect, KeepEffect, GiveUpOn, Revoke
  <1> QED
    BY <1>1, <1>2 DEF EndEnvs

-----------------------------------------------------------------------------
(* The steps that change streams or generations.                            *)

(* Facts about world `w` the step proofs below share.                       *)
WF(w) ==
    /\ w \in Launches /\ Info[w].head = w /\ w \in RanksOf(w) /\ RanksOf(w) \subseteq Launches
    /\ IsSeq(stream[w]) /\ Len(stream[w]) \in Nat
    /\ DOMAIN eng[w] = EFields /\ eng[w].gst \in GStates
    /\ eng[w].gen \in Nat \ {0} /\ eng[w].next \in Nat /\ eng[w].numbered \in Nat \ {0}
    /\ eng[w].whole \in BOOLEAN
    /\ LaunchInv(w) /\ WorldStreamInv(w)

LEMMA StreamWorldFacts ==
  ASSUME StreamInv, NEW w \in Worlds
  PROVE  WF(w)
  <1>1. IsSeq(stream[w])
    BY DEF StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, IsSeqLen DEF WF, StreamInv, StreamTypeOK, Worlds, RanksOf

(* An engine replaced at one launch, pointwise.                              *)
LEMMA ExceptEng ==
  ASSUME StreamInv, NEW x \in Launches, NEW e2, eng' = [eng EXCEPT ![x] = e2]
  PROVE  DOMAIN eng' = Launches /\ eng'[x] = e2 /\ \A v \in Launches \ {x} : eng'[v] = eng[v]
  BY DEF StreamInv, StreamTypeOK

(* A job appended to world `w`'s stream, the engines changing at `w` alone  *)
(* (as `e2`) and the switch under way changing at `w` alone (as `sw`): the  *)
(* invariant holds after it when the world's invariant does.                *)
LEMMA JobStep ==
  ASSUME StreamInv, NEW w \in Worlds, NEW j, NEW e2, NEW sw,
         stream' = [stream EXCEPT ![w] = Append(@, j)],
         DOMAIN eng' = Launches, eng'[w] = e2, \A v \in Launches \ {w} : eng'[v] = eng[v],
         DOMAIN switching' = Worlds, switching'[w] = sw, \A v \in Worlds \ {w} : switching'[v] = switching[v],
         UNCHANGED <<pos, graph, installed, released, ran, misrun>>,
         DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
         /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN,
         sw \subseteq Buckets,
         LaunchInv(w)',
         WorldStreamInv(w)'
  PROVE  StreamInv'
  <1>0. /\ w \in Launches /\ IsSeq(stream[w]) /\ Len(stream[w]) \in Nat
    BY StreamWorldFacts DEF WF
  <1> DEFINE s2 == Append(stream[w], j)
             L == Len(stream[w])
  <1>1. stream'[w] = s2 /\ IsSeq(s2) /\ Len(s2) = L + 1
        /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(stream[w], k) /\ ReleasedAt(s2, k) = ReleasedAt(stream[w], k)
    <2>1. DOMAIN stream = Worlds
      BY DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>0, <2>1, StreamAppend
  <1>2. StreamTypeOK'
    <2>1. \A l \in Launches : pos[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      <3> SUFFICES ASSUME NEW l \in Launches PROVE pos[l] \in 1..(Len(stream'[Info[l].head]) + 1)
        OBVIOUS
      <3>1. Info[l].head \in Worlds /\ pos[l] \in 1..(Len(stream[Info[l].head]) + 1)
        BY HeadsAssumption DEF StreamInv, StreamTypeOK
      <3>2. CASE Info[l].head = w
        BY <1>0, <1>1, <3>1, <3>2
      <3>3. CASE Info[l].head # w
        BY <3>1, <3>3 DEF StreamInv, StreamTypeOK
      <3> QED
        BY <3>2, <3>3
    <2> QED
      BY <1>0, <1>1, <2>1 DEF StreamInv, StreamTypeOK
  <1>3. \A l \in Launches : LaunchInv(l)'
    <2> SUFFICES ASSUME NEW l \in Launches, l # w PROVE LaunchInv(l)'
      OBVIOUS
    <2>1. eng'[l] = eng[l] /\ LaunchInv(l)
      BY DEF StreamInv
    <2> QED
      BY <2>1 DEF LaunchInv
  <1>4. \A v \in Worlds : WorldStreamInv(v)'
    <2> SUFFICES ASSUME NEW v \in Worlds, v # w PROVE WorldStreamInv(v)'
      OBVIOUS
    <2>1. v \in Launches /\ WorldStreamInv(v) /\ stream'[v] = stream[v] /\ eng'[v] = eng[v]
          /\ switching'[v] = switching[v]
      BY DEF StreamInv, StreamTypeOK, Worlds
    <2> QED
      BY <2>1 DEF WorldStreamInv
  <1>5. \A r \in Launches : RankInv(r)'
    <2> SUFFICES ASSUME NEW r \in Launches PROVE RankInv(r)'
      OBVIOUS
    <2>1. RankInv(r) /\ Info[r].head \in Worlds
      BY HeadsAssumption DEF StreamInv
    <2>2. CASE Info[r].head = w
      <3>1. pos[r] - 1 \in 0..L
        BY <1>0, <2>2 DEF StreamInv, StreamTypeOK
      <3> QED
        BY <1>1, <2>1, <2>2, <3>1 DEF RankInv
    <2>3. CASE Info[r].head # w
      BY <2>1, <2>3 DEF RankInv, StreamInv, StreamTypeOK
    <2> QED
      BY <2>2, <2>3
  <1>6. RanInv'
    <2> SUFFICES ASSUME NEW x \in ran
                 PROVE  /\ x[1] \in Worlds /\ x[2] \in 1..Len(stream'[x[1]])
                        /\ stream'[x[1]][x[2]].k = "batch"
                        /\ x[4] = GraphAt(stream'[x[1]], x[2] - 1)[stream'[x[1]][x[2]].b]
      BY DEF RanInv
    <2>1. x[1] \in Worlds /\ x[2] \in 1..Len(stream[x[1]]) /\ stream[x[1]][x[2]].k = "batch"
          /\ x[4] = GraphAt(stream[x[1]], x[2] - 1)[stream[x[1]][x[2]].b]
      BY DEF StreamInv, RanInv
    <2>2. CASE x[1] = w
      <3>1. x[2] - 1 \in 0..L /\ x[2] \in 1..L
        BY <2>1, <2>2, <1>0
      <3>2. s2[x[2]] = stream[w][x[2]]
        BY <1>0, <3>1, IsSeqAppend
      <3>3. GraphAt(s2, x[2] - 1) = GraphAt(stream[w], x[2] - 1)
        BY <1>1, <3>1
      <3>4. stream'[x[1]] = s2 /\ x[2] \in 1..Len(s2)
        BY <1>0, <1>1, <2>2, <3>1
      <3> QED
        BY <2>1, <2>2, <3>2, <3>3, <3>4
    <2>3. CASE x[1] # w
      BY <2>1, <2>3 DEF StreamInv, StreamTypeOK
    <2> QED
      BY <2>2, <2>3
  <1> QED
    BY <1>2, <1>3, <1>4, <1>5, <1>6 DEF StreamInv

(* The engine at `l` changes, nothing else of the streams.                  *)
LEMMA EngStep ==
  ASSUME StreamInv, NEW l \in Launches, NEW e2,
         eng' = [eng EXCEPT ![l] = e2],
         UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>,
         DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
         /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN,
         LaunchInv(l)',
         l \in Worlds => WorldStreamInv(l)'
  PROVE  StreamInv'
  <1>0. DOMAIN eng' = Launches /\ eng'[l] = e2 /\ \A v \in Launches \ {l} : eng'[v] = eng[v]
    BY ExceptEng
  <1>1. StreamTypeOK'
    BY <1>0 DEF StreamInv, StreamTypeOK
  <1>2. \A x \in Launches : LaunchInv(x)'
    <2> SUFFICES ASSUME NEW x \in Launches, x # l PROVE LaunchInv(x)'
      OBVIOUS
    <2>1. eng'[x] = eng[x] /\ LaunchInv(x)
      BY <1>0 DEF StreamInv
    <2> QED
      BY <2>1 DEF LaunchInv
  <1>3. \A v \in Worlds : WorldStreamInv(v)'
    <2> SUFFICES ASSUME NEW v \in Worlds, v # l PROVE WorldStreamInv(v)'
      OBVIOUS
    <2>1. v \in Launches /\ WorldStreamInv(v) /\ eng'[v] = eng[v]
      BY <1>0 DEF StreamInv, StreamTypeOK, Worlds
    <2> QED
      BY <2>1 DEF WorldStreamInv
  <1> QED
    BY <1>1, <1>2, <1>3 DEF StreamInv, RankInv, RanInv

LEMMA StepPrepareEnds ==
  ASSUME StreamInv, NEW l \in Launches, PrepareEnds(l)
  PROVE  StreamInv'
  <1>1. eng[l].gst = "preparing" /\ DOMAIN eng[l] = EFields /\ LaunchInv(l)
        /\ eng[l].gen \in Nat \ {0} /\ eng[l].next \in Nat /\ eng[l].numbered \in Nat \ {0}
        /\ eng[l].whole \in BOOLEAN
    BY DEF PrepareEnds, StreamInv, StreamTypeOK
  <1>2. UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>
    BY DEF PrepareEnds, batchVars
  <1>3. CASE eng' = [eng EXCEPT ![l].gst = "prepared"]
    <2> DEFINE e2 == [eng[l] EXCEPT !.gst = "prepared"]
    <2>1. eng' = [eng EXCEPT ![l] = e2]
      BY <1>3
    <2>2. l \in Worlds => WorldStreamInv(l)'
      <3> SUFFICES ASSUME l \in Worlds PROVE WorldStreamInv(l)'
        OBVIOUS
      <3>1. WorldStreamInv(l) /\ eng'[l] = e2
        BY <2>1 DEF StreamInv, StreamTypeOK
      <3> QED
        BY <1>1, <1>2, <3>1 DEF WorldStreamInv, EFields
    <2> QED
      BY <1>1, <1>2, <2>1, <2>2, EngStep DEF LaunchInv, EFields, GStates, StreamInv, StreamTypeOK
  <1>4. CASE eng' = [eng EXCEPT ![l].gst = "steady", ![l].next = 0]
    <2> DEFINE e2 == [eng[l] EXCEPT !.gst = "steady", !.next = 0]
    <2>1. eng' = [eng EXCEPT ![l] = e2]
      BY <1>4
    <2>2. l \in Worlds => WorldStreamInv(l)'
      <3> SUFFICES ASSUME l \in Worlds PROVE WorldStreamInv(l)'
        OBVIOUS
      <3>1. WorldStreamInv(l) /\ eng'[l] = e2
        BY <2>1 DEF StreamInv, StreamTypeOK
      <3> QED
        BY <1>1, <1>2, <3>1 DEF WorldStreamInv, EFields
    <2> QED
      BY <1>1, <1>2, <2>1, <2>2, EngStep DEF LaunchInv, EFields, GStates, StreamInv, StreamTypeOK
  <1> QED
    BY <1>3, <1>4 DEF PrepareEnds

LEMMA StepInstall ==
  ASSUME StreamInv, NEW l \in Launches, NEW b \in Buckets, Install(l, b)
  PROVE  StreamInv'
  <1>1. DOMAIN installed' = Launches /\ \A x \in Launches : installed[x] \subseteq installed'[x]
    BY DEF Install, StreamInv, StreamTypeOK
  <1>2. \A x \in Launches : SameGens(eng[x], eng'[x])
    BY DEF Install, engineVars, SameGens, StreamInv, StreamTypeOK
  <1> QED
    BY <1>1, <1>2, StreamFrame DEF Install, StreamInv, StreamTypeOK, engineVars

LEMMA StepSwitchBucket ==
  ASSUME StreamInv, NEW w \in Worlds, NEW b \in Buckets, SwitchBucket(w, b)
  PROVE  StreamInv'
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1> DEFINE g == eng[w].next
             j == [k |-> "bucket", b |-> b, g |-> g]
             s == stream[w]
             L == Len(s)
             sw == switching[w] \cup {b}
  <1>2. /\ eng[w].gst \in {"switching", "trial"} /\ b \notin switching[w]
        /\ \A r \in RanksOf(w) : <<b, g>> \in installed[r]
        /\ switching' = [switching EXCEPT ![w] = sw]
        /\ stream' = [stream EXCEPT ![w] = Append(@, j)]
        /\ UNCHANGED <<eng, pos, graph, installed, released, ran, misrun>>
    BY <1>0 DEF SwitchBucket, Job, engineVars
  <1>3. /\ DOMAIN eng' = Launches /\ eng'[w] = eng[w] /\ \A v \in Launches \ {w} : eng'[v] = eng[v]
        /\ DOMAIN switching' = Worlds /\ switching'[w] = sw /\ \A v \in Worlds \ {w} : switching'[v] = switching[v]
    BY <1>1, <1>2 DEF StreamInv, StreamTypeOK, Worlds
  <1>4. LET s2 == Append(s, j)
        IN /\ GraphAt(s2, L + 1) = [GraphAt(s, L) EXCEPT ![b] = g]
           /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L)
           /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
           /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
    BY <1>1, StreamAppend DEF GraphStep
  <1>5. WorldStreamInv(w)'
    <2>1. stream'[w] = Append(s, j) /\ eng'[w] = eng[w] /\ switching'[w] = sw
      BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
    <2>2. sw # {}
      OBVIOUS
    <2>4. DOMAIN GraphAt(s, L) = Buckets
      BY <1>1, GraphAtDomain
    <2>5. \A x \in ReleasedAt(s, L) : x < g
      BY <1>1, <1>2 DEF WorldStreamInv
    <2>6. g \notin ReleasedAt(s, L) /\ eng[w].gen \notin ReleasedAt(s, L)
      BY <1>1, <2>5 DEF WorldStreamInv
    <2> QED
      BY <1>1, <1>2, <1>4, <2>1, <2>2, <2>4, <2>5, <2>6 DEF WorldStreamInv
  <1>6. /\ sw \subseteq Buckets /\ LaunchInv(w)'
        /\ UNCHANGED <<pos, graph, installed, released, ran, misrun>>
    BY <1>1, <1>2, <1>3 DEF StreamInv, StreamTypeOK, LaunchInv
  <1> QED
    BY <1>1, <1>2, <1>3, <1>5, <1>6, JobStep

LEMMA StepSwitchWhole ==
  ASSUME StreamInv, NEW w \in Worlds, SwitchWhole(w)
  PROVE  StreamInv'
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1> DEFINE j == [k |-> "whole", g |-> eng[w].next]
             s == stream[w]
             L == Len(s)
             e2 == [eng[w] EXCEPT !.whole = TRUE]
  <1>2. /\ eng[w].gst = "switching" /\ (Buckets # {} => switching[w] # {})
        /\ eng' = [eng EXCEPT ![w] = e2]
        /\ stream' = [stream EXCEPT ![w] = Append(@, j)]
        /\ UNCHANGED <<switching, pos, graph, installed, released, ran, misrun>>
    BY <1>1 DEF SwitchWhole, Job, StreamInv, StreamTypeOK
  <1>3. LET s2 == Append(s, j)
        IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
           /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L)
           /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
           /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
    BY <1>1, StreamAppend DEF GraphStep
  <1>4. WorldStreamInv(w)'
    <2>1. stream'[w] = Append(s, j) /\ eng'[w] = e2 /\ switching'[w] = switching[w]
      BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1 DEF WorldStreamInv, EFields
  <1>5. /\ DOMAIN eng' = Launches /\ eng'[w] = e2 /\ \A v \in Launches \ {w} : eng'[v] = eng[v]
        /\ DOMAIN switching' = Worlds /\ switching'[w] = switching[w] /\ \A v \in Worlds \ {w} : switching'[v] = switching[v]
    BY <1>1, <1>2 DEF StreamInv, StreamTypeOK, Worlds
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5, JobStep DEF StreamInv, StreamTypeOK, LaunchInv, EFields

LEMMA StepSwitchEnds ==
  ASSUME StreamInv, NEW w \in Worlds, SwitchEnds(w)
  PROVE  StreamInv'
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1> DEFINE e2 == [eng[w] EXCEPT !.gst = "trial"]
  <1>2. /\ eng[w].gst = "switching" /\ eng[w].whole
        /\ eng' = [eng EXCEPT ![w] = e2]
        /\ UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>
    BY <1>0, <1>1 DEF SwitchEnds, StreamInv, StreamTypeOK
  <1>3. Buckets # {} => switching[w] # {}
    BY <1>1, <1>2 DEF WorldStreamInv
  <1>4. WorldStreamInv(w)'
    <2>1. eng'[w] = e2
      BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1 DEF WorldStreamInv, EFields
  <1> QED
    BY <1>1, <1>2, <1>4, EngStep DEF StreamInv, StreamTypeOK, LaunchInv, EFields, GStates

(* A world goes back to its kept generation by a rollback job.              *)
LEMMA RollbackJobStep ==
  ASSUME StreamInv, NEW w \in Worlds, eng[w].gst \in {"switching", "trial"},
         stream' = [stream EXCEPT ![w] = Append(@, [k |-> "rollback", g |-> eng[w].next, kept |-> eng[w].gen])],
         eng' = [eng EXCEPT ![w] = [eng[w] EXCEPT !.gst = "steady", !.next = 0]],
         UNCHANGED <<pos, graph, installed, released, switching, ran, misrun>>
  PROVE  StreamInv'
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1> DEFINE j == [k |-> "rollback", g |-> eng[w].next, kept |-> eng[w].gen]
             s == stream[w]
             L == Len(s)
             e2 == [eng[w] EXCEPT !.gst = "steady", !.next = 0]
  <1>2. LET s2 == Append(s, j)
        IN /\ GraphAt(s2, L + 1) = [b \in Buckets |-> eng[w].gen]
           /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {eng[w].next}
           /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
           /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
    BY <1>1, StreamAppend DEF GraphStep
  <1>3. eng[w].gen < eng[w].next /\ eng[w].next = eng[w].numbered
    BY <1>1 DEF LaunchInv
  <1>4. WorldStreamInv(w)'
    <2>1. stream'[w] = Append(s, j) /\ eng'[w] = e2 /\ switching'[w] = switching[w]
      BY <1>1 DEF StreamInv, StreamTypeOK
    <2>2. \A x \in ReleasedAt(s, L) : x < eng[w].next /\ x \in Nat
      BY <1>1 DEF WorldStreamInv
    <2>3. eng[w].gen \notin ReleasedAt(s, L) \cup {eng[w].next}
      BY <1>1, <1>3 DEF WorldStreamInv
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1, <2>2, <2>3 DEF WorldStreamInv, EFields
  <1>5. /\ DOMAIN eng' = Launches /\ eng'[w] = e2 /\ \A v \in Launches \ {w} : eng'[v] = eng[v]
        /\ DOMAIN switching' = Worlds /\ switching'[w] = switching[w] /\ \A v \in Worlds \ {w} : switching'[v] = switching[v]
    BY <1>1 DEF StreamInv, StreamTypeOK, Worlds
  <1> QED
    BY <1>1, <1>3, <1>4, <1>5, JobStep DEF StreamInv, StreamTypeOK, LaunchInv, EFields, GStates

LEMMA StepGoesBack ==
  ASSUME StreamInv, NEW w \in Worlds, GoesBack(w)
  PROVE  StreamInv'
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1>2. eng' = [eng EXCEPT ![w] = [eng[w] EXCEPT !.gst = "steady", !.next = 0]]
    BY <1>1 DEF GoesBack, StreamInv, StreamTypeOK
  <1> QED
    BY <1>2, RollbackJobStep DEF GoesBack, Job

LEMMA StepBatch ==
  ASSUME StreamInv, NEW w \in Worlds, NEW b \in Buckets, Batch(w, b)
  PROVE  StreamInv'
  <1>1. WF(w)
    BY StreamWorldFacts
  <1> USE DEF WF
  <1> DEFINE j == [k |-> "batch", b |-> b]
             s == stream[w]
             L == Len(s)
  <1>2. /\ stream' = [stream EXCEPT ![w] = Append(@, j)]
        /\ UNCHANGED <<eng, switching, pos, graph, installed, released, ran, misrun>>
    BY <1>1 DEF Batch, Job, engineVars
  <1>3. LET s2 == Append(s, j)
        IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
           /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L)
           /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
           /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
    BY <1>1, StreamAppend DEF GraphStep
  <1>4. WorldStreamInv(w)'
    <2>1. stream'[w] = Append(s, j) /\ eng'[w] = eng[w] /\ switching'[w] = switching[w]
      BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>1, <1>2, <1>3, <2>1 DEF WorldStreamInv
  <1>5. /\ DOMAIN eng' = Launches /\ eng'[w] = eng[w] /\ \A v \in Launches \ {w} : eng'[v] = eng[v]
        /\ DOMAIN switching' = Worlds /\ switching'[w] = switching[w] /\ \A v \in Worlds \ {w} : switching'[v] = switching[v]
    BY <1>1, <1>2 DEF StreamInv, StreamTypeOK, Worlds
  <1> QED
    BY <1>1, <1>2, <1>4, <1>5, JobStep DEF StreamInv, StreamTypeOK, LaunchInv

LEMMA StepRun ==
  ASSUME StreamInv, NEW r \in Launches, Run(r)
  PROVE  StreamInv'
  <1> DEFINE w == Info[r].head
             i == pos[r]
             j == stream[w][i]
             s == stream[w]
             L == Len(s)
  <1>1. /\ i <= L
        /\ pos' = [pos EXCEPT ![r] = i + 1]
        /\ CASE j.k = "batch" ->
                  LET g == graph[r][j.b]
                  IN /\ ran' = ran \cup {<<w, i, r, g>>}
                     /\ misrun' = (misrun \/ <<j.b, g>> \notin installed[r] \/ g \in released[r])
                     /\ UNCHANGED <<graph, released>>
             [] j.k = "bucket" ->
                  /\ graph' = [graph EXCEPT ![r][j.b] = j.g]
                  /\ UNCHANGED <<ran, misrun, released>>
             [] j.k = "rollback" ->
                  /\ graph' = [graph EXCEPT ![r] = [b \in Buckets |-> j.kept]]
                  /\ released' = [released EXCEPT ![r] = @ \cup {j.g}]
                  /\ UNCHANGED <<ran, misrun>>
             [] j.k = "release" ->
                  /\ released' = [released EXCEPT ![r] = @ \cup {j.g}]
                  /\ UNCHANGED <<ran, misrun, graph>>
             [] OTHER -> UNCHANGED <<ran, misrun, graph, released>>
        /\ UNCHANGED <<eng, stream, installed, switching>>
    BY DEF Run, engineVars
  <1>2. w \in Worlds /\ r \in RanksOf(w) /\ IsSeq(s) /\ L \in Nat
        /\ i \in 1..L /\ i - 1 \in 0..L /\ (i - 1) + 1 = i
    <2>1. w \in Worlds /\ r \in RanksOf(w)
      BY HeadsAssumption DEF RanksOf
    <2>2. IsSeq(s) /\ L \in Nat /\ i \in 1..(L + 1)
      BY <2>1, IsSeqLen DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>1, <2>1, <2>2
  <1>3. RankInv(r) /\ ~misrun /\ WorldStreamInv(w)
    BY <1>2 DEF StreamInv
  <1>3a. /\ graph[r] = GraphAt(s, i - 1)
         /\ released[r] = ReleasedAt(s, i - 1)
         /\ \A b \in Buckets : <<b, graph[r][b]>> \in installed[r]
    BY <1>3 DEF RankInv
  <1>4. /\ GraphAt(s, i) = GraphStep(graph[r], j)
        /\ ReleasedAt(s, i) = IF j.k \in {"rollback", "release"} THEN released[r] \cup {j.g} ELSE released[r]
    <2>1. i - 1 \in Nat
      BY <1>2
    <2>2. GraphAt(s, (i - 1) + 1) = GraphStep(GraphAt(s, i - 1), s[(i - 1) + 1])
      BY <2>1, GraphAtSucc
    <2>3. ReleasedAt(s, (i - 1) + 1) =
            IF s[(i - 1) + 1].k \in {"rollback", "release"}
            THEN ReleasedAt(s, i - 1) \cup {s[(i - 1) + 1].g}
            ELSE ReleasedAt(s, i - 1)
      BY <2>1, ReleasedAtSucc
    <2> QED
      BY <1>2, <1>3a, <2>2, <2>3
  <1>5. /\ DOMAIN graph' = Launches /\ DOMAIN released' = Launches
        /\ \A r2 \in Launches : r2 # r => graph'[r2] = graph[r2] /\ released'[r2] = released[r2]
        /\ graph'[r] = GraphAt(s, i)
        /\ released'[r] = ReleasedAt(s, i)
        /\ \A b \in Buckets : <<b, graph'[r][b]>> \in installed[r]
        /\ ~misrun'
    <2>0. DOMAIN graph = Launches /\ DOMAIN released = Launches
      BY DEF StreamInv, StreamTypeOK
    <2>1. CASE j.k = "batch"
      <3>1. j.b \in Buckets
        BY <1>2, <1>3, <2>1 DEF WorldStreamInv
      <3>2. <<j.b, graph[r][j.b]>> \in installed[r]
        BY <1>3a, <3>1
      <3>3. graph[r][j.b] \notin released[r]
        BY <1>2, <1>3, <1>3a, <3>1 DEF WorldStreamInv
      <3>4. ~misrun' /\ graph' = graph /\ released' = released
        BY <1>1, <1>3, <2>1, <3>2, <3>3
      <3>5. GraphStep(graph[r], j) = graph[r]
        BY <2>1 DEF GraphStep
      <3> QED
        BY <1>3a, <1>4, <2>0, <2>1, <3>4, <3>5
    <2>2. CASE j.k = "bucket"
      <3>1. j.b \in Buckets /\ <<j.b, j.g>> \in installed[r]
        BY <1>2, <1>3, <2>2 DEF WorldStreamInv
      <3>2. graph' = [graph EXCEPT ![r][j.b] = j.g] /\ released' = released /\ misrun' = misrun
        BY <1>1, <2>2
      <3>3. GraphStep(graph[r], j) = [graph[r] EXCEPT ![j.b] = j.g]
        BY <2>2 DEF GraphStep
      <3>4. DOMAIN graph[r] = Buckets
        BY <1>2, <1>3a, GraphAtDomain
      <3>5. graph'[r] = [graph[r] EXCEPT ![j.b] = j.g]
            /\ \A r2 \in Launches : r2 # r => graph'[r2] = graph[r2]
        BY <2>0, <3>2
      <3>6. \A b \in Buckets : <<b, graph'[r][b]>> \in installed[r]
        BY <1>3a, <3>1, <3>4, <3>5
      <3>7. graph'[r] = GraphAt(s, i)
        BY <1>4, <3>3, <3>5
      <3>8. DOMAIN graph' = Launches /\ released' = released /\ ~misrun'
        BY <1>3, <2>0, <3>2
      <3>9. released'[r] = ReleasedAt(s, i)
        BY <1>3a, <1>4, <2>2, <3>8
      <3> QED
        BY <2>0, <3>5, <3>6, <3>7, <3>8, <3>9
    <2>3. CASE j.k = "rollback"
      <3>1. \A b \in Buckets : <<b, j.kept>> \in installed[r]
        BY <1>2, <1>3, <2>3 DEF WorldStreamInv
      <3>2. graph' = [graph EXCEPT ![r] = [b \in Buckets |-> j.kept]]
            /\ released' = [released EXCEPT ![r] = @ \cup {j.g}] /\ misrun' = misrun
        BY <1>1, <2>3
      <3>3. GraphStep(graph[r], j) = [b \in Buckets |-> j.kept]
        BY <2>3 DEF GraphStep
      <3> QED
        BY <1>3, <1>3a, <1>4, <2>0, <2>3, <3>1, <3>2, <3>3
    <2>4. CASE j.k = "release"
      <3>1. released' = [released EXCEPT ![r] = @ \cup {j.g}] /\ graph' = graph /\ misrun' = misrun
        BY <1>1, <2>4
      <3>2. GraphStep(graph[r], j) = graph[r]
        BY <2>4 DEF GraphStep
      <3> QED
        BY <1>3, <1>3a, <1>4, <2>0, <2>4, <3>1, <3>2
    <2>5. CASE j.k \notin {"batch", "bucket", "rollback", "release"}
      <3>1. graph' = graph /\ released' = released /\ misrun' = misrun
        BY <1>1, <2>5
      <3>2. GraphStep(graph[r], j) = graph[r]
        BY <2>5 DEF GraphStep
      <3> QED
        BY <1>3, <1>3a, <1>4, <2>0, <2>5, <3>1, <3>2
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5
  <1>6. StreamTypeOK'
    <2>1. DOMAIN pos' = Launches /\ \A l \in Launches : pos'[l] \in 1..(Len(stream'[Info[l].head]) + 1)
      BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
    <2> QED
      BY <1>1, <1>5, <2>1 DEF StreamInv, StreamTypeOK
  <1>7. \A r2 \in Launches : RankInv(r2)'
    <2> SUFFICES ASSUME NEW r2 \in Launches PROVE RankInv(r2)'
      OBVIOUS
    <2>1. CASE r2 = r
      <3>1. pos'[r] - 1 = i
        BY <1>1, <1>2 DEF StreamInv, StreamTypeOK
      <3> QED
        BY <2>1, <3>1, <1>1, <1>5 DEF RankInv
    <2>2. CASE r2 # r
      BY <2>2, <1>1, <1>5 DEF StreamInv, StreamTypeOK, RankInv
    <2> QED
      BY <2>1, <2>2
  <1>8. RanInv'
    <2>1. CASE j.k = "batch"
      <3>1. ran' = ran \cup {<<w, i, r, graph[r][j.b]>>}
        BY <1>1, <2>1
      <3> QED
        BY <3>1, <2>1, <1>1, <1>2, <1>3a DEF StreamInv, RanInv
    <2>2. CASE j.k # "batch"
      <3>1. ran' = ran
        BY <2>2, <1>1
      <3> QED
        BY <3>1, <1>1 DEF StreamInv, RanInv
    <2> QED
      BY <2>1, <2>2
  <1>9. \A x \in Worlds : WorldStreamInv(x)'
    BY <1>1 DEF StreamInv, WorldStreamInv
  <1> QED
    BY <1>1, <1>5, <1>6, <1>7, <1>8, <1>9 DEF StreamInv, LaunchInv
LEMMA StepReceive ==
  ASSUME StreamInv, NEW l \in Launches, Receive(l)
  PROVE  StreamInv'
  <1>0. Hazards = {}
    BY Assumptions DEF Design
  <1> DEFINE m == Head(cmds[l])
             e == eng[l]
  <1>1. /\ DOMAIN e = EFields /\ e.gst \in GStates /\ e.gen \in Nat \ {0} /\ e.next \in Nat
        /\ e.numbered \in Nat \ {0} /\ e.whole \in BOOLEAN /\ LaunchInv(l)
        /\ DOMAIN eng = Launches
    BY DEF StreamInv, StreamTypeOK
  <1>2. UNCHANGED <<pos, installed, ran, misrun>>
    BY DEF Receive
  <1>3. CASE ~Alive(l)
    <2>1. UNCHANGED <<eng, stream, graph, released, switching>>
      BY <1>3 DEF Receive
    <2> QED
      BY <1>2, <2>1, LifeFrame0
  <1>4. CASE Alive(l)
    <2>0. IsHead(l) <=> l \in Worlds
      BY DEF IsHead
    <2>1. CASE m.k = "prepare" /\ e.life = "serving"
               /\ (e.gst = "steady" \/ (e.gst \in {"preparing", "prepared"} /\ m.n > e.update))
      \* The number the daemon gave is past every one the engine numbered: it prepares it.
      <3>a. CASE m.g \in Nat /\ m.g > e.numbered
        <4> DEFINE e2 == [e EXCEPT !.gst = "preparing", !.next = m.g, !.numbered = m.g, !.update = m.n]
        <4>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
          BY <1>4, <2>1, <3>a DEF Receive
        <4>2. LaunchInv(l)'
          BY <1>1, <3>a, <4>1 DEF LaunchInv, EFields
        <4>3. l \in Worlds => WorldStreamInv(l)'
          <5> SUFFICES ASSUME l \in Worlds PROVE WorldStreamInv(l)'
            OBVIOUS
          <5> DEFINE s == stream[l]
                     L == Len(s)
          <5>1. WorldStreamInv(l)
            BY DEF StreamInv
          \* The world's stream, installed graphs and switching set stay; its engine is `e2`.
          <5>2. stream'[l] = s /\ installed' = installed /\ switching'[l] = switching[l] /\ eng'[l] = e2
            BY <1>1, <1>2, <4>1
          <5>3. /\ e2.gst = "preparing" /\ e2.gen = e.gen /\ e2.next = m.g /\ e2.numbered = m.g
                /\ e.gst \in {"steady", "preparing", "prepared"} /\ e.numbered \in Nat /\ m.g \in Nat
                /\ e.numbered < m.g
            BY <1>1, <2>1, <3>a DEF EFields
          \* The conjuncts of the serving invariant the new engine state relies on.
          <5>4. /\ \A i \in 1..L :
                      /\ s[i].k = "bucket" =>
                            s[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s[i].b, s[i].g>> \in installed[r]
                      /\ s[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s[i].kept>> \in installed[r]
                      /\ s[i].k = "batch" => s[i].b \in Buckets
                /\ \A r \in RanksOf(l), b \in Buckets : <<b, e.gen>> \in installed[r]
                /\ e.gen \notin ReleasedAt(s, L)
                /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered
                /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)
            BY <5>1 DEF WorldStreamInv
          <5>5. \A b \in Buckets : GraphAt(s, L)[b] = e.gen
            BY <5>1, <5>3 DEF WorldStreamInv
          \* Each conjunct of `WorldStreamInv(l)'`, over the stream, graphs and engine it reads.
          <5>6. \A r \in RanksOf(l), b \in Buckets : <<b, e2.gen>> \in installed[r]
            BY <5>3, <5>4
          <5>7. e2.gst \in {"steady", "preparing", "prepared"} => \A b \in Buckets : GraphAt(s, L)[b] = e2.gen
            BY <5>3, <5>5
          <5>8. e2.gst \in {"switching", "trial"} =>
                      /\ \A b \in Buckets : GraphAt(s, L)[b] = IF b \in switching[l] THEN e2.next ELSE e2.gen
                      /\ \A b \in switching[l], r \in RanksOf(l) : <<b, e2.next>> \in installed[r]
                      /\ (e2.whole \/ e2.gst = "trial") => (Buckets # {} => switching[l] # {})
            BY <5>3
          <5>9. e2.gen \notin ReleasedAt(s, L)
            BY <5>3, <5>4
          <5>10. /\ e2.gst # "steady" => \A x \in ReleasedAt(s, L) : x < e2.next
                 /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e2.numbered
            BY <5>3, <5>4
          <5> QED
            BY <5>2, <5>4, <5>6, <5>7, <5>8, <5>9, <5>10 DEF WorldStreamInv
        <4> QED
          BY <1>1, <1>2, <3>a, <4>1, <4>2, <4>3, EngStep DEF EFields, GStates
      \* Otherwise the engine refuses it, steady, what an ended update left discarded.
      <3>b. CASE ~(m.g \in Nat /\ m.g > e.numbered)
        <4> DEFINE e2 == [e EXCEPT !.gst = "steady", !.next = 0]
        <4>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
          BY <1>4, <2>1, <3>b DEF Receive, Report
        <4>2. LaunchInv(l)'
          BY <1>1, <2>1, <4>1 DEF LaunchInv, EFields
        <4>3. l \in Worlds => WorldStreamInv(l)'
          <5> SUFFICES ASSUME l \in Worlds PROVE WorldStreamInv(l)'
            OBVIOUS
          <5>1. WorldStreamInv(l) /\ eng'[l] = e2
            BY <1>1, <4>1 DEF StreamInv
          <5> QED
            BY <1>1, <1>2, <2>1, <4>1, <5>1 DEF WorldStreamInv, EFields
        <4> QED
          BY <1>1, <1>2, <4>1, <4>2, <4>3, EngStep DEF EFields, GStates
      <3> QED
        BY <3>a, <3>b
    <2>2. CASE m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g
      <3>1. CASE l \in Worlds
        <4> DEFINE e2 == [e EXCEPT !.gst = "switching", !.whole = FALSE]
                   j == [k |-> "policy", g |-> m.g]
                   s == stream[l]
                   L == Len(s)
        <4>1. WF(l)
          BY <3>1, StreamWorldFacts
        <4>2. /\ eng' = [eng EXCEPT ![l] = e2]
              /\ stream' = [stream EXCEPT ![l] = Append(@, j)]
              /\ switching' = [switching EXCEPT ![l] = {}]
              /\ UNCHANGED <<graph, released>>
          BY <1>4, <2>2, <2>0, <3>1 DEF Receive, Job
        <4>3. LET s2 == Append(s, j)
              IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                 /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L)
                 /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                 /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
          BY <4>1, StreamAppend DEF WF, GraphStep
        <4>4. WorldStreamInv(l)'
          <5>1. stream'[l] = Append(s, j) /\ eng'[l] = e2 /\ switching'[l] = {}
            BY <1>1, <3>1, <4>1, <4>2 DEF WF, StreamInv, StreamTypeOK
          <5> DEFINE s2 == Append(s, j)
          <5>2. /\ e2.gst = "switching" /\ e2.gen = e.gen /\ e2.next = e.next /\ e2.numbered = e.numbered
                /\ ~e2.whole
            BY <1>1 DEF EFields
          <5>3. /\ \A b \in Buckets : GraphAt(s, L)[b] = e.gen
                /\ \A r \in RanksOf(l), b \in Buckets : <<b, e.gen>> \in installed[r]
                /\ e.gen \notin ReleasedAt(s, L)
                /\ \A x \in ReleasedAt(s, L) : x < e.next /\ x \in Nat /\ x <= e.numbered
                /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)
            BY <2>2, <4>1 DEF WF, WorldStreamInv
          <5>4. \A i \in 1..(L + 1) :
                  /\ s2[i].k = "bucket" =>
                        s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed'[r]
                  /\ s2[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed'[r]
                  /\ s2[i].k = "batch" => s2[i].b \in Buckets
            <6> SUFFICES ASSUME NEW i \in 1..(L + 1)
                         PROVE  /\ s2[i].k = "bucket" =>
                                      s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed'[r]
                                /\ s2[i].k = "rollback" =>
                                      \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed'[r]
                                /\ s2[i].k = "batch" => s2[i].b \in Buckets
              OBVIOUS
            <6>1. CASE i \in 1..L
              BY <1>2, <4>1, <4>3, <6>1 DEF WF, WorldStreamInv
            <6>2. CASE i = L + 1
              BY <4>1, <4>3, <6>2 DEF WF
            <6> QED
              BY <4>1, <6>1, <6>2 DEF WF
          <5>5. \A k \in 0..(L + 1), b \in Buckets : GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
            <6> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                         PROVE  GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
              OBVIOUS
            <6>1. CASE k \in 0..L
              BY <4>3, <5>3, <6>1
            <6>2. CASE k = L + 1
              BY <4>3, <5>3, <6>2
            <6> QED
              BY <4>1, <6>1, <6>2 DEF WF
          <5>6. /\ \A b \in Buckets : GraphAt(s2, L + 1)[b] = IF b \in {} THEN e2.next ELSE e2.gen
                /\ e2.gen \notin ReleasedAt(s2, L + 1)
                /\ \A x \in ReleasedAt(s2, L + 1) : x < e2.next /\ x \in Nat /\ x <= e2.numbered
            BY <4>3, <5>2, <5>3
          <5>7. Len(s2) = L + 1 /\ installed' = installed
            BY <1>2, <4>3
          <5> QED
            BY <5>1, <5>2, <5>3, <5>4, <5>5, <5>6, <5>7 DEF WorldStreamInv
        <4>5. LaunchInv(l)'
          BY <1>1, <2>2, <4>2 DEF LaunchInv, EFields
        <4>6. /\ DOMAIN eng' = Launches /\ eng'[l] = e2 /\ \A v \in Launches \ {l} : eng'[v] = eng[v]
              /\ DOMAIN switching' = Worlds /\ switching'[l] = {} /\ \A v \in Worlds \ {l} : switching'[v] = switching[v]
          BY <1>1, <3>1, <4>2 DEF StreamInv, StreamTypeOK
        <4>7. /\ DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
              /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN
          BY <1>1 DEF EFields, GStates
        <4>8. UNCHANGED <<pos, graph, installed, released, ran, misrun>>
          BY <1>2, <4>2
        <4> QED
          BY <3>1, <4>2, <4>4, <4>5, <4>6, <4>7, <4>8, JobStep
      <3>2. CASE l \notin Worlds
        <4> DEFINE e2 == [e EXCEPT !.gst = "trial"]
        <4>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
          BY <1>4, <2>2, <2>0, <3>2 DEF Receive
        <4>2. LaunchInv(l)'
          BY <1>1, <2>2, <4>1 DEF LaunchInv, EFields
        <4> QED
          BY <1>1, <1>2, <3>2, <4>1, <4>2, EngStep DEF EFields, GStates
      <3> QED
        BY <3>1, <3>2
    \* A newer update's prepare on trial: the trial is committed (its earlier graphs released, as
    \* a commit releases them) and the next generation prepares past it.
    <2>2a. CASE m.k = "prepare" /\ e.life = "serving" /\ e.gst = "trial" /\ m.n > e.update
      <3>a. CASE m.g \in Nat /\ m.g > e.numbered
        <4> DEFINE e2 == [e EXCEPT !.gst = "preparing", !.gen = e.next, !.next = m.g,
                                   !.numbered = m.g, !.update = m.n]
        <4>0. e.next = e.numbered /\ e.gen < e.next
          BY <1>1, <2>2a, <3>a DEF LaunchInv
        <4>1. CASE l \in Worlds
          <5> DEFINE j == [k |-> "release", g |-> e.gen]
                     s == stream[l]
                     L == Len(s)
          <5>1. WF(l)
            BY <4>1, StreamWorldFacts
          <5>2. /\ switching[l] = Buckets
                /\ eng' = [eng EXCEPT ![l] = e2]
                /\ stream' = [stream EXCEPT ![l] = Append(@, j)]
                /\ UNCHANGED <<switching, graph, released>>
            BY <1>0, <1>4, <2>2a, <3>a, <2>0, <4>1, <5>1 DEF Receive, Job, WF
          <5>3. LET s2 == Append(s, j)
                IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                   /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                   /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                   /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
            BY <5>1, StreamAppend DEF WF, GraphStep
          <5>4. WorldStreamInv(l)'
            <6> DEFINE s2 == Append(s, j)
            <6>0. L \in Nat
              BY <5>1 DEF WF
            <6>1. stream'[l] = s2 /\ eng'[l] = e2 /\ switching'[l] = switching[l] /\ installed' = installed
              BY <1>1, <1>2, <4>1, <5>1, <5>2 DEF WF, StreamInv, StreamTypeOK
            <6>2. \A x \in ReleasedAt(s, L) : x < e.next /\ x \in Nat
              BY <2>2a, <5>1 DEF WF, WorldStreamInv
            <6>3. e.next \notin ReleasedAt(s, L) \cup {e.gen}
              BY <4>0, <6>2
            <6>4. /\ e2.gst = "preparing" /\ e2.gen = e.next /\ e2.next = m.g /\ e2.numbered = m.g
                  /\ e.numbered \in Nat /\ e.gen \in Nat /\ m.g \in Nat /\ e.numbered < m.g
              BY <1>1, <3>a DEF EFields
            \* The conjuncts of the trial's invariant the next generation's preparation relies on.
            <6>5. /\ \A i \in 1..L :
                        /\ s[i].k = "bucket" =>
                              s[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s[i].b, s[i].g>> \in installed[r]
                        /\ s[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s[i].kept>> \in installed[r]
                        /\ s[i].k = "batch" => s[i].b \in Buckets
                  /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered
                  /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)
              BY <5>1 DEF WF, WorldStreamInv
            <6>6. /\ \A b \in Buckets : GraphAt(s, L)[b] = e.next
                  /\ \A b \in Buckets, r \in RanksOf(l) : <<b, e.next>> \in installed[r]
              BY <2>2a, <5>1, <5>2 DEF WF, WorldStreamInv
            <6>7. /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                  /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                  /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                  /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
              BY <5>3
            \* Each conjunct of `WorldStreamInv(l)'`, over the stream, graphs and engine it reads.
            <6>8. \A i \in 1..Len(s2) :
                    /\ s2[i].k = "bucket" =>
                          s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                    /\ s2[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                    /\ s2[i].k = "batch" => s2[i].b \in Buckets
              <7> SUFFICES ASSUME NEW i \in 1..(L + 1)
                           PROVE  /\ s2[i].k = "bucket" =>
                                        s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                                  /\ s2[i].k = "rollback" =>
                                        \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                                  /\ s2[i].k = "batch" => s2[i].b \in Buckets
                BY <6>7
              <7>1. CASE i \in 1..L
                BY <6>5, <6>7, <7>1
              \* The appended job releases: it is no bucket, rollback or batch.
              <7>2. CASE i = L + 1
                BY <6>7, <7>2
              <7> QED
                BY <6>0, <7>1, <7>2
            <6>9. \A r \in RanksOf(l), b \in Buckets : <<b, e2.gen>> \in installed[r]
              BY <6>4, <6>6
            <6>10. e2.gst \in {"steady", "preparing", "prepared"} => \A b \in Buckets : GraphAt(s2, Len(s2))[b] = e2.gen
              BY <6>4, <6>6, <6>7
            <6>11. e2.gst \in {"switching", "trial"} =>
                         /\ \A b \in Buckets : GraphAt(s2, Len(s2))[b] = IF b \in switching[l] THEN e2.next ELSE e2.gen
                         /\ \A b \in switching[l], r \in RanksOf(l) : <<b, e2.next>> \in installed[r]
                         /\ (e2.whole \/ e2.gst = "trial") => (Buckets # {} => switching[l] # {})
              BY <6>4
            <6>12. e2.gen \notin ReleasedAt(s2, Len(s2))
              BY <6>3, <6>4, <6>7
            <6>13. /\ e2.gst # "steady" => \A x \in ReleasedAt(s2, Len(s2)) : x < e2.next
                   /\ \A x \in ReleasedAt(s2, Len(s2)) : x \in Nat /\ x <= e2.numbered
              BY <4>0, <6>2, <6>4, <6>5, <6>7
            <6>14. \A k \in 0..Len(s2), b \in Buckets : GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
              <7> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                           PROVE  GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
                BY <6>7
              <7>1. CASE k \in 0..L
                BY <6>5, <6>7, <7>1
              \* The appended release names the trial's previous generation, which no bucket runs.
              <7>2. CASE k = L + 1
                BY <6>3, <6>6, <6>7, <7>2
              <7> QED
                BY <6>0, <7>1, <7>2
            <6> QED
              BY <6>1, <6>7, <6>8, <6>9, <6>10, <6>11, <6>12, <6>13, <6>14 DEF WorldStreamInv
          <5>5. LaunchInv(l)'
            BY <1>1, <3>a, <4>0, <5>2 DEF LaunchInv, EFields
          <5>6. /\ DOMAIN eng' = Launches /\ eng'[l] = e2 /\ \A v \in Launches \ {l} : eng'[v] = eng[v]
                /\ DOMAIN switching' = Worlds /\ switching'[l] = switching[l] /\ \A v \in Worlds \ {l} : switching'[v] = switching[v]
            BY <1>1, <4>1, <5>2 DEF StreamInv, StreamTypeOK
          <5>7. /\ switching[l] \subseteq Buckets
                /\ DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
                /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN
                /\ UNCHANGED <<pos, graph, installed, released, ran, misrun>>
            BY <1>1, <1>2, <3>a, <4>0, <4>1, <5>2 DEF StreamInv, StreamTypeOK, EFields, GStates
          <5> QED
            BY <4>1, <5>2, <5>4, <5>5, <5>6, <5>7, JobStep
        <4>2. CASE l \notin Worlds
          <5>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
            BY <1>0, <1>4, <2>2a, <3>a, <2>0, <4>2 DEF Receive
          <5>2. LaunchInv(l)'
            BY <1>1, <3>a, <4>0, <5>1 DEF LaunchInv, EFields
          <5> QED
            BY <1>1, <1>2, <3>a, <4>0, <4>2, <5>1, <5>2, EngStep DEF EFields, GStates
        <4> QED
          BY <4>1, <4>2
      <3>b. CASE ~(m.g \in Nat /\ m.g > e.numbered)
        <4> DEFINE e2 == [e EXCEPT !.gst = "steady", !.gen = e.next, !.next = 0]
        <4>0. e.next = e.numbered /\ e.gen < e.next
          BY <1>1, <2>2a, <3>b DEF LaunchInv
        <4>1. CASE l \in Worlds
          <5> DEFINE j == [k |-> "release", g |-> e.gen]
                     s == stream[l]
                     L == Len(s)
          <5>1. WF(l)
            BY <4>1, StreamWorldFacts
          <5>2. /\ switching[l] = Buckets
                /\ eng' = [eng EXCEPT ![l] = e2]
                /\ stream' = [stream EXCEPT ![l] = Append(@, j)]
                /\ UNCHANGED <<switching, graph, released>>
            BY <1>0, <1>4, <2>2a, <3>b, <2>0, <4>1, <5>1 DEF Receive, Job, WF, Report
          <5>3. LET s2 == Append(s, j)
                IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                   /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                   /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                   /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
            BY <5>1, StreamAppend DEF WF, GraphStep
          <5>4. WorldStreamInv(l)'
            <6> DEFINE s2 == Append(s, j)
            <6>0. L \in Nat
              BY <5>1 DEF WF
            <6>1. stream'[l] = s2 /\ eng'[l] = e2 /\ switching'[l] = switching[l] /\ installed' = installed
              BY <1>1, <1>2, <4>1, <5>1, <5>2 DEF WF, StreamInv, StreamTypeOK
            <6>2. \A x \in ReleasedAt(s, L) : x < e.next /\ x \in Nat
              BY <2>2a, <3>b, <5>1 DEF WF, WorldStreamInv
            <6>3. e.next \notin ReleasedAt(s, L) \cup {e.gen}
              BY <4>0, <6>2
            <6>4. /\ e2.gst = "steady" /\ e2.gen = e.next /\ e2.next = 0 /\ e2.numbered = e.numbered
                  /\ e.numbered \in Nat /\ e.gen \in Nat
              BY <1>1 DEF EFields
            \* The conjuncts of the trial's invariant the committed engine state relies on.
            <6>5. /\ \A i \in 1..L :
                        /\ s[i].k = "bucket" =>
                              s[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s[i].b, s[i].g>> \in installed[r]
                        /\ s[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s[i].kept>> \in installed[r]
                        /\ s[i].k = "batch" => s[i].b \in Buckets
                  /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered
                  /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)
              BY <5>1 DEF WF, WorldStreamInv
            <6>6. /\ \A b \in Buckets : GraphAt(s, L)[b] = e.next
                  /\ \A b \in Buckets, r \in RanksOf(l) : <<b, e.next>> \in installed[r]
              BY <2>2a, <5>1, <5>2 DEF WF, WorldStreamInv
            <6>7. /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                  /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                  /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                  /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
              BY <5>3
            \* Each conjunct of `WorldStreamInv(l)'`, over the stream, graphs and engine it reads.
            <6>8. \A i \in 1..Len(s2) :
                    /\ s2[i].k = "bucket" =>
                          s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                    /\ s2[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                    /\ s2[i].k = "batch" => s2[i].b \in Buckets
              <7> SUFFICES ASSUME NEW i \in 1..(L + 1)
                           PROVE  /\ s2[i].k = "bucket" =>
                                        s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                                  /\ s2[i].k = "rollback" =>
                                        \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                                  /\ s2[i].k = "batch" => s2[i].b \in Buckets
                BY <6>7
              <7>1. CASE i \in 1..L
                BY <6>5, <6>7, <7>1
              \* The appended job releases: it is no bucket, rollback or batch.
              <7>2. CASE i = L + 1
                BY <6>7, <7>2
              <7> QED
                BY <6>0, <7>1, <7>2
            <6>9. \A r \in RanksOf(l), b \in Buckets : <<b, e2.gen>> \in installed[r]
              BY <6>4, <6>6
            <6>10. e2.gst \in {"steady", "preparing", "prepared"} => \A b \in Buckets : GraphAt(s2, Len(s2))[b] = e2.gen
              BY <6>4, <6>6, <6>7
            <6>11. e2.gst \in {"switching", "trial"} =>
                         /\ \A b \in Buckets : GraphAt(s2, Len(s2))[b] = IF b \in switching[l] THEN e2.next ELSE e2.gen
                         /\ \A b \in switching[l], r \in RanksOf(l) : <<b, e2.next>> \in installed[r]
                         /\ (e2.whole \/ e2.gst = "trial") => (Buckets # {} => switching[l] # {})
              BY <6>4
            <6>12. e2.gen \notin ReleasedAt(s2, Len(s2))
              BY <6>3, <6>4, <6>7
            <6>13. /\ e2.gst # "steady" => \A x \in ReleasedAt(s2, Len(s2)) : x < e2.next
                   /\ \A x \in ReleasedAt(s2, Len(s2)) : x \in Nat /\ x <= e2.numbered
              BY <4>0, <6>4, <6>5, <6>7
            <6>14. \A k \in 0..Len(s2), b \in Buckets : GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
              <7> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                           PROVE  GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
                BY <6>7
              <7>1. CASE k \in 0..L
                BY <6>5, <6>7, <7>1
              \* The appended release names the trial's previous generation, which no bucket runs.
              <7>2. CASE k = L + 1
                BY <6>3, <6>6, <6>7, <7>2
              <7> QED
                BY <6>0, <7>1, <7>2
            <6> QED
              BY <6>1, <6>7, <6>8, <6>9, <6>10, <6>11, <6>12, <6>13, <6>14 DEF WorldStreamInv
          <5>5. LaunchInv(l)'
            BY <1>1, <4>0, <5>2 DEF LaunchInv, EFields
          <5>6. /\ DOMAIN eng' = Launches /\ eng'[l] = e2 /\ \A v \in Launches \ {l} : eng'[v] = eng[v]
                /\ DOMAIN switching' = Worlds /\ switching'[l] = switching[l] /\ \A v \in Worlds \ {l} : switching'[v] = switching[v]
            BY <1>1, <4>1, <5>2 DEF StreamInv, StreamTypeOK
          <5>7. /\ switching[l] \subseteq Buckets
                /\ DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
                /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN
                /\ UNCHANGED <<pos, graph, installed, released, ran, misrun>>
            BY <1>1, <1>2, <4>0, <4>1, <5>2 DEF StreamInv, StreamTypeOK, EFields, GStates
          <5> QED
            BY <4>1, <5>2, <5>4, <5>5, <5>6, <5>7, JobStep
        <4>2. CASE l \notin Worlds
          <5>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
            BY <1>0, <1>4, <2>2a, <3>b, <2>0, <4>2 DEF Receive, Report
          <5>2. LaunchInv(l)'
            BY <1>1, <4>0, <5>1 DEF LaunchInv, EFields
          <5> QED
            BY <1>1, <1>2, <4>0, <4>2, <5>1, <5>2, EngStep DEF EFields, GStates
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>a, <3>b
    <2>3. CASE m.k = "commit" /\ e.gst = "trial"
      <3> DEFINE e2 == [e EXCEPT !.gst = "steady", !.gen = e.next, !.next = 0]
      <3>0. e.next = e.numbered /\ e.gen < e.next
        BY <1>1, <2>3 DEF LaunchInv
      <3>1. CASE l \in Worlds
        <4> DEFINE j == [k |-> "release", g |-> e.gen]
                   s == stream[l]
                   L == Len(s)
        <4>1. WF(l)
          BY <3>1, StreamWorldFacts
        <4>2. /\ switching[l] = Buckets
              /\ eng' = [eng EXCEPT ![l] = e2]
              /\ stream' = [stream EXCEPT ![l] = Append(@, j)]
              /\ UNCHANGED <<switching, graph, released>>
          BY <1>0, <1>4, <2>3, <2>0, <3>1, <4>1 DEF Receive, Job, WF
        <4>3. LET s2 == Append(s, j)
              IN /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                 /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                 /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                 /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
          BY <4>1, StreamAppend DEF WF, GraphStep
        <4>4. WorldStreamInv(l)'
          <5> DEFINE s2 == Append(s, j)
          <5>0. L \in Nat
            BY <4>1 DEF WF
          <5>1. stream'[l] = s2 /\ eng'[l] = e2 /\ switching'[l] = switching[l] /\ installed' = installed
            BY <1>1, <1>2, <3>1, <4>1, <4>2 DEF WF, StreamInv, StreamTypeOK
          <5>2. \A x \in ReleasedAt(s, L) : x < e.next /\ x \in Nat
            BY <2>3, <4>1 DEF WF, WorldStreamInv
          <5>3. e.next \notin ReleasedAt(s, L) \cup {e.gen}
            BY <3>0, <5>2
          <5>4. /\ e2.gst = "steady" /\ e2.gen = e.next /\ e2.next = 0 /\ e2.numbered = e.numbered
                /\ e.numbered \in Nat /\ e.gen \in Nat
            BY <1>1 DEF EFields
          \* The conjuncts of the trial's invariant the committed engine state relies on.
          <5>5. /\ \A i \in 1..L :
                      /\ s[i].k = "bucket" =>
                            s[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s[i].b, s[i].g>> \in installed[r]
                      /\ s[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s[i].kept>> \in installed[r]
                      /\ s[i].k = "batch" => s[i].b \in Buckets
                /\ \A x \in ReleasedAt(s, L) : x \in Nat /\ x <= e.numbered
                /\ \A k \in 0..L, b \in Buckets : GraphAt(s, k)[b] \notin ReleasedAt(s, k)
            BY <4>1 DEF WF, WorldStreamInv
          <5>6. /\ \A b \in Buckets : GraphAt(s, L)[b] = e.next
                /\ \A b \in Buckets, r \in RanksOf(l) : <<b, e.next>> \in installed[r]
            BY <2>3, <4>1, <4>2 DEF WF, WorldStreamInv
          <5>7. /\ Len(s2) = L + 1 /\ s2[L + 1] = j /\ \A i \in 1..L : s2[i] = s[i]
                /\ GraphAt(s2, L + 1) = GraphAt(s, L)
                /\ ReleasedAt(s2, L + 1) = ReleasedAt(s, L) \cup {e.gen}
                /\ \A k \in 0..L : GraphAt(s2, k) = GraphAt(s, k) /\ ReleasedAt(s2, k) = ReleasedAt(s, k)
            BY <4>3
          \* Each conjunct of `WorldStreamInv(l)'`, over the stream, graphs and engine it reads.
          <5>8. \A i \in 1..Len(s2) :
                  /\ s2[i].k = "bucket" =>
                        s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                  /\ s2[i].k = "rollback" => \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                  /\ s2[i].k = "batch" => s2[i].b \in Buckets
            <6> SUFFICES ASSUME NEW i \in 1..(L + 1)
                         PROVE  /\ s2[i].k = "bucket" =>
                                      s2[i].b \in Buckets /\ \A r \in RanksOf(l) : <<s2[i].b, s2[i].g>> \in installed[r]
                                /\ s2[i].k = "rollback" =>
                                      \A r \in RanksOf(l), b \in Buckets : <<b, s2[i].kept>> \in installed[r]
                                /\ s2[i].k = "batch" => s2[i].b \in Buckets
              BY <5>7
            <6>1. CASE i \in 1..L
              BY <5>5, <5>7, <6>1
            \* The appended job releases: it is no bucket, rollback or batch.
            <6>2. CASE i = L + 1
              BY <5>7, <6>2
            <6> QED
              BY <5>0, <6>1, <6>2
          <5>9. \A r \in RanksOf(l), b \in Buckets : <<b, e2.gen>> \in installed[r]
            BY <5>4, <5>6
          <5>10. e2.gst \in {"steady", "preparing", "prepared"} => \A b \in Buckets : GraphAt(s2, Len(s2))[b] = e2.gen
            BY <5>4, <5>6, <5>7
          <5>11. e2.gst \in {"switching", "trial"} =>
                       /\ \A b \in Buckets : GraphAt(s2, Len(s2))[b] = IF b \in switching[l] THEN e2.next ELSE e2.gen
                       /\ \A b \in switching[l], r \in RanksOf(l) : <<b, e2.next>> \in installed[r]
                       /\ (e2.whole \/ e2.gst = "trial") => (Buckets # {} => switching[l] # {})
            BY <5>4
          <5>12. e2.gen \notin ReleasedAt(s2, Len(s2))
            BY <5>3, <5>4, <5>7
          <5>13. /\ e2.gst # "steady" => \A x \in ReleasedAt(s2, Len(s2)) : x < e2.next
                 /\ \A x \in ReleasedAt(s2, Len(s2)) : x \in Nat /\ x <= e2.numbered
            BY <3>0, <5>4, <5>5, <5>7
          <5>14. \A k \in 0..Len(s2), b \in Buckets : GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
            <6> SUFFICES ASSUME NEW k \in 0..(L + 1), NEW b \in Buckets
                         PROVE  GraphAt(s2, k)[b] \notin ReleasedAt(s2, k)
              BY <5>7
            <6>1. CASE k \in 0..L
              BY <5>5, <5>7, <6>1
            \* The appended release names the trial's previous generation, which no bucket runs.
            <6>2. CASE k = L + 1
              BY <5>3, <5>6, <5>7, <6>2
            <6> QED
              BY <5>0, <6>1, <6>2
          <5> QED
            BY <5>1, <5>7, <5>8, <5>9, <5>10, <5>11, <5>12, <5>13, <5>14 DEF WorldStreamInv
        <4>5. LaunchInv(l)'
          BY <1>1, <3>0, <4>2 DEF LaunchInv, EFields
        <4>6. /\ DOMAIN eng' = Launches /\ eng'[l] = e2 /\ \A v \in Launches \ {l} : eng'[v] = eng[v]
              /\ DOMAIN switching' = Worlds /\ switching'[l] = switching[l] /\ \A v \in Worlds \ {l} : switching'[v] = switching[v]
          BY <1>1, <3>1, <4>2 DEF StreamInv, StreamTypeOK
        <4>7. /\ switching[l] \subseteq Buckets
              /\ DOMAIN e2 = EFields /\ e2.gst \in GStates /\ e2.gen \in Nat \ {0} /\ e2.next \in Nat
              /\ e2.numbered \in Nat \ {0} /\ e2.whole \in BOOLEAN
              /\ UNCHANGED <<pos, graph, installed, released, ran, misrun>>
          BY <1>1, <1>2, <3>0, <3>1, <4>2 DEF StreamInv, StreamTypeOK, EFields, GStates
        <4> QED
          BY <3>1, <4>2, <4>4, <4>5, <4>6, <4>7, JobStep
      <3>2. CASE l \notin Worlds
        <4>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
          BY <1>0, <1>4, <2>3, <2>0, <3>2 DEF Receive
        <4>2. LaunchInv(l)'
          BY <1>1, <3>0, <4>1 DEF LaunchInv, EFields
        <4> QED
          BY <1>1, <1>2, <3>0, <3>2, <4>1, <4>2, EngStep DEF EFields, GStates
      <3> QED
        BY <3>1, <3>2
    <2>4. CASE m.k = "rollback" /\ e.gst \in {"preparing", "prepared"}
      <3> DEFINE e2 == [e EXCEPT !.gst = "steady", !.next = 0]
      <3>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<stream, graph, released, switching>>
        BY <1>4, <2>4 DEF Receive
      <3>2. LaunchInv(l)'
        BY <1>1, <2>4, <3>1 DEF LaunchInv, EFields
      <3>3. l \in Worlds => WorldStreamInv(l)'
        <4> SUFFICES ASSUME l \in Worlds PROVE WorldStreamInv(l)'
          OBVIOUS
        <4>1. WorldStreamInv(l) /\ eng'[l] = e2
          BY <1>1, <3>1 DEF StreamInv
        <4> QED
          BY <1>1, <1>2, <2>4, <3>1, <4>1 DEF WorldStreamInv, EFields
      <3> QED
        BY <1>1, <1>2, <3>1, <3>2, <3>3, EngStep DEF EFields, GStates
    <2>5. CASE m.k = "rollback" /\ e.gst \in {"switching", "trial"}
      <3> DEFINE e2 == [e EXCEPT !.gst = "steady", !.next = 0]
      <3>1. eng' = [eng EXCEPT ![l] = e2] /\ UNCHANGED <<graph, released, switching>>
        BY <1>0, <1>4, <2>5 DEF Receive
      <3>2. CASE l \in Worlds
        <4>1. stream' = [stream EXCEPT ![l] = Append(@, [k |-> "rollback", g |-> e.next, kept |-> e.gen])]
          BY <1>0, <1>4, <2>5, <2>0, <3>2 DEF Receive, Job
        <4> QED
          BY <1>2, <2>5, <3>1, <3>2, <4>1, RollbackJobStep
      <3>3. CASE l \notin Worlds
        <4>1. UNCHANGED stream
          BY <1>0, <1>4, <2>5, <2>0, <3>3 DEF Receive
        <4>2. LaunchInv(l)'
          BY <1>1, <2>5, <3>1 DEF LaunchInv, EFields
        <4> QED
          BY <1>1, <1>2, <3>1, <3>3, <4>1, <4>2, EngStep DEF EFields, GStates
      <3> QED
        BY <3>2, <3>3
    <2>6. CASE m.k = "promote" /\ e.life \in {"parked", "draining", "serving"}
      <3>1. eng' = [eng EXCEPT ![l].life = "serving"] /\ UNCHANGED <<stream, graph, released, switching>>
        BY <1>4, <2>6 DEF Receive
      <3> QED
        BY <1>2, <3>1, LifeFrame
    <2>7. CASE m.k = "drain" /\ e.life = "serving"
      <3>1. eng' = [eng EXCEPT ![l].life = "draining", ![l].shrink = m.shrink, ![l].lend = m.lend]
            /\ UNCHANGED <<stream, graph, released, switching>>
        BY <1>4, <2>7 DEF Receive
      <3> QED
        BY <1>2, <3>1, DrainFrame
    <2>8. CASE m.k = "grow"
      <3>1. UNCHANGED <<eng, stream, graph, released, switching>>
        BY <1>4, <2>8 DEF Receive
      <3> QED
        BY <1>2, <3>1, LifeFrame0
    <2>9. CASE ~(m.k = "prepare" /\ e.life = "serving"
                 /\ (e.gst = "steady" \/ (e.gst \in {"preparing", "prepared"} /\ m.n > e.update)))
               /\ ~(m.k = "prepare" /\ e.life = "serving" /\ e.gst = "trial" /\ m.n > e.update)
               /\ ~(m.k = "switch" /\ e.gst = "prepared" /\ e.next = m.g)
               /\ ~(m.k = "commit" /\ e.gst = "trial")
               /\ ~(m.k = "rollback" /\ e.gst \in {"preparing", "prepared"})
               /\ ~(m.k = "rollback" /\ e.gst \in {"switching", "trial"})
               /\ ~(m.k = "promote" /\ e.life \in {"parked", "draining", "serving"})
               /\ ~(m.k = "drain" /\ e.life = "serving")
               /\ m.k # "grow"
      <3>1. UNCHANGED <<eng, stream, graph, released, switching>>
        BY <1>4, <2>9 DEF Receive
      <3> QED
        BY <1>2, <3>1, LifeFrame0
    <2> QED
      BY <2>1, <2>2, <2>2a, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8, <2>9
  <1> QED
    BY <1>3, <1>4

-----------------------------------------------------------------------------
(* Every step keeps the invariant.                                          *)

LEMMA StreamNext ==
  ASSUME TypeInv, StreamInv, [Next]_vars
  PROVE  StreamInv'
  <1> DEFINE Frozen == UNCHANGED <<stream, pos, graph, installed, released, switching, ran, misrun>>
  <1>0. Frozen /\ UNCHANGED eng => StreamInv'
    BY LifeFrame0
  <1>1. CASE UNCHANGED vars
    BY <1>1, <1>0 DEF vars, engineVars, batchVars
  <1>2. CASE Apply \/ (\E kind \in {"commit", "rollback", "threshold", "begin_trial"} : Decide(kind))
             \/ (\E s \in Steers : Steer(s))
             \/ Wake \/ TakeEnd \/ RetainWeights \/ RetireKept
    BY <1>2, <1>0 DEF Apply, Decide, Steer, Wake, TakeEnd, RetainWeights, RetireKept, OutsideDaemon
  <1>3. CASE \E x \in Executors : Perform(x)
    <2> SUFFICES ASSUME NEW x \in Executors, Perform(x) PROVE StreamInv'
      BY <1>3
    <2> DEFINE m == Head(asks[x])
               env == [eng |-> eng, pages |-> pages, req |-> req, exits |-> exits, route |-> route]
    <2>1. asks[x] # << >> /\ KindsIn(asks[x], EffectKinds)
      BY DEF Perform, TypeInv, AsksOK
    <2>2. m.k \in EffectKinds
      BY <2>1, KindsInTail
    <2>3. PICK e \in EndsOf(m, env) : eng' = e.env.eng
      BY DEF Perform
    <2>4. eng' \in {eng, [eng EXCEPT ![m.launch].life = "starting"], [eng EXCEPT ![m.launch].life = "stopped"],
                     [eng EXCEPT ![m.launch].life = "fenced"],
                     [eng EXCEPT ![Relaunch[m.launch]].life = "serving"],
                     [eng EXCEPT ![Restarts[m.replica]].life = "serving"],
                     [eng EXCEPT ![m.launch].life = IF eng[m.launch].life \in Living THEN "revoked"
                                                    ELSE eng[m.launch].life]}
      BY <2>2, <2>3, EndsOfEng
    <2>5. Frozen
      BY DEF Perform, batchVars
    <2>6. CASE eng' = eng
      BY <2>5, <2>6, LifeFrame0
    <2>7. CASE eng' = [eng EXCEPT ![m.launch].life = "starting"]
      BY <2>5, <2>7, LifeFrame
    <2>8. CASE eng' = [eng EXCEPT ![m.launch].life = "stopped"]
      BY <2>5, <2>8, LifeFrame
    <2>8a. CASE eng' = [eng EXCEPT ![m.launch].life = "fenced"]
      BY <2>5, <2>8a, LifeFrame
    <2>9. CASE eng' = [eng EXCEPT ![Relaunch[m.launch]].life = "serving"]
      BY <2>5, <2>9, LifeFrame
    <2>10. CASE eng' = [eng EXCEPT ![Restarts[m.replica]].life = "serving"]
      BY <2>5, <2>10, LifeFrame
    <2>11. CASE eng' = [eng EXCEPT ![m.launch].life = IF eng[m.launch].life \in Living THEN "revoked"
                                                     ELSE eng[m.launch].life]
      BY <2>5, <2>11, LifeFrame
    <2> QED
      BY <2>4, <2>6, <2>7, <2>8, <2>8a, <2>9, <2>10, <2>11
  <1>4. CASE \E l \in Launches :
               \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
               \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
    <2> SUFFICES ASSUME NEW l \in Launches,
                        \/ Receive(l) \/ PrepareEnds(l) \/ Fault(l) \/ Lose(l) \/ Greet(l) \/ Park(l)
                        \/ Undeliver(l) \/ GiveBack(l) \/ Drained(l) \/ HandBack(l) \/ Run(l) \/ \E b \in Buckets : Install(l, b)
                 PROVE  StreamInv'
      BY <1>4
    <2>1. CASE Receive(l)
      BY <2>1, StepReceive
    <2>2. CASE PrepareEnds(l)
      BY <2>2, StepPrepareEnds
    <2>3. CASE Fault(l) \/ Undeliver(l) \/ GiveBack(l) \/ HandBack(l)
      BY <2>3, <1>0 DEF Fault, Undeliver, GiveBack, HandBack, batchVars
    <2>4. CASE Lose(l)
      <3>1. eng' = [eng EXCEPT ![l].life = "exited"]
        BY <2>4 DEF Lose, EndRequests
      <3> QED
        BY <2>4, <3>1, LifeFrame DEF Lose, batchVars
    <2>5. CASE Greet(l)
      BY <2>5, HelloFrame DEF Greet, batchVars
    <2>6. CASE Park(l) \/ Drained(l)
      BY <2>6, LifeFrame DEF Park, Drained, batchVars
    <2>7. CASE Run(l)
      BY <2>7, StepRun
    <2>8. CASE \E b \in Buckets : Install(l, b)
      BY <2>8, StepInstall
    <2> QED
      BY <2>1, <2>2, <2>3, <2>4, <2>5, <2>6, <2>7, <2>8
  <1>5. CASE \E w \in Worlds : \/ SwitchWhole(w) \/ SwitchEnds(w) \/ GoesBack(w)
                               \/ \E b \in Buckets : SwitchBucket(w, b) \/ Batch(w, b)
    BY <1>5, StepSwitchWhole, StepSwitchEnds, StepGoesBack, StepSwitchBucket, StepBatch
  <1>6. CASE \E q \in Requests : \/ Decode(q) \/ Finish(q) \/ Migrate(q) \/ LendEnds(q)
                                 \/ \E r \in Replicas : Arrive(q, r)
    BY <1>6, <1>0 DEF Decode, Finish, Migrate, LendEnds, Arrive, ArriveAt, engineVars, batchVars
  <1>7. CASE \E r \in Replicas : Follow(r) \/ \E x \in Roles : RoleSwitch(r, x)
    BY <1>7, <1>0 DEF Follow, RoleSwitch, engineVars, batchVars
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4, <1>5, <1>6, <1>7 DEF Next

THEOREM StreamHolds == Spec => [](TypeInv /\ StreamInv)
  <1>1. Init => TypeInv /\ StreamInv
    BY TypeInvInit, StreamInit
  <1>2. TypeInv /\ StreamInv /\ [Next]_vars => (TypeInv /\ StreamInv)'
    BY TypeInvNext, StreamNext
  <1> QED
    BY <1>1, <1>2, PTL DEF Spec

(* Three of C2's formulas.                                                  *)
THEOREM StreamSafety == Spec => [](OneGeneration /\ HeldGraphs /\ RolledBackInStream)
  BY StreamHolds, StreamSafe, PTL
=============================================================================
