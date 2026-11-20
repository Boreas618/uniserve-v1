---------------------------- MODULE StorageArith ----------------------------
(***************************************************************************)
(* Arithmetic and finite-set lemmas for DeviceStorage: cardinality at most *)
(* one, minima and maxima over subsets of Nat, and finite sums SumOf(S, f).*)
(***************************************************************************)
EXTENDS StorageInductive, FiniteSetTheorems, WellFoundedInduction, TLAPS

(* A set whose elements are all equal has cardinality at most one.          *)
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
(* Min over non-empty subsets of Nat.                                       *)
LEMMA MinProps ==
  ASSUME NEW S \in SUBSET Nat, S # {}
  PROVE  Min(S) \in S /\ Min(S) \in Nat /\ \A n \in S : Min(S) <= n
  <1>1. PICK x \in S : TRUE
    OBVIOUS
  <1>2. \E m \in Nat : m \in S /\ \A k \in 0 .. m - 1 : k \notin S
    <2> DEFINE P(n) == n \in S
    <2>1. x \in Nat /\ P(x)
      BY <1>1
    <2>2. HIDE DEF P
    <2>3. \E m \in Nat : P(m) /\ \A k \in 0 .. m - 1 : ~P(k)
      BY <2>1, SmallestNatural
    <2> QED
      BY <2>3 DEF P
  <1>3. \E m \in S : \A n \in S : m <= n
    <2>1. PICK m \in Nat : m \in S /\ \A k \in 0 .. m - 1 : k \notin S
      BY <1>2
    <2>2. \A n \in S : m <= n
      <3> SUFFICES ASSUME NEW n \in S PROVE m <= n
        OBVIOUS
      <3>1. n \in Nat
        OBVIOUS
      <3>2. ~(n < m)
        BY <2>1, <3>1
      <3> QED
        BY <3>1, <3>2
    <2> QED
      BY <2>1, <2>2
  <1> QED
    BY <1>3 DEF Min

LEMMA MinSubset ==
  ASSUME NEW S \in SUBSET Nat, NEW T \in SUBSET S, T # {}
  PROVE  S # {} /\ Min(S) \in Nat /\ Min(T) \in Nat /\ Min(S) <= Min(T)
  <1>1. S # {} /\ T \in SUBSET Nat
    OBVIOUS
  <1>2. Min(S) \in S /\ Min(S) \in Nat /\ \A n \in S : Min(S) <= n
    BY <1>1, MinProps
  <1>3. Min(T) \in T /\ Min(T) \in Nat
    BY <1>1, MinProps
  <1>4. Min(T) \in S
    BY <1>3
  <1> QED
    BY <1>1, <1>2, <1>3, <1>4

-----------------------------------------------------------------------------
(* Max over finite subsets of Nat.                                          *)
LEMMA MaxProps ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S)
  PROVE  /\ Max(S) \in Nat
         /\ \A n \in S : n <= Max(S)
         /\ S # {} => Max(S) \in S
  <1>1. CASE S = {}
    BY <1>1 DEF Max
  <1>2. CASE S # {}
    <2>1. \E m \in S : \A n \in S : n <= m
      <3> DEFINE P(T) == T \in SUBSET Nat => (T = {} \/ \E m \in T : \A n \in T : n <= m)
      <3>1. P({})
        OBVIOUS
      <3>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW x \in S \ T
            PROVE  P(T \cup {x})
        <4>1. T \in SUBSET Nat /\ x \in Nat
          OBVIOUS
        <4>2. CASE T = {}
          <5>1. T \cup {x} = {x}
            BY <4>2
          <5> QED
            BY <4>1, <5>1
        <4>3. CASE T # {}
          <5>1. PICK m \in T : \A n \in T : n <= m
            BY <3>2, <4>1, <4>3
          <5>2. m \in Nat
            BY <4>1, <5>1
          <5>3. CASE x <= m
            BY <4>1, <5>1, <5>2, <5>3
          <5>4. CASE m < x
            BY <4>1, <5>1, <5>2, <5>4
          <5> QED
            BY <4>1, <5>2, <5>3, <5>4
        <4> QED
          BY <4>2, <4>3
      <3>3. HIDE DEF P
      <3>4. P(S)
        BY <3>1, <3>2, FS_Induction, IsaM("blast")
      <3> QED
        BY <1>2, <3>4 DEF P
    <2> QED
      BY <1>2, <2>1 DEF Max
  <1> QED
    BY <1>1, <1>2

LEMMA MaxLeBound ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S), NEW b \in Nat, \A n \in S : n <= b
  PROVE  Max(S) <= b
  <1>1. CASE S = {}
    BY <1>1 DEF Max
  <1>2. CASE S # {}
    BY <1>2, MaxProps
  <1> QED
    BY <1>1, <1>2

LEMMA MaxLe ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S),
         NEW T \in SUBSET Nat, IsFiniteSet(T),
         \A x \in S : \E y \in T : x <= y
  PROVE  Max(S) <= Max(T)
  <1>1. Max(T) \in Nat /\ \A y \in T : y <= Max(T)
    BY MaxProps
  <1>2. \A x \in S : x <= Max(T)
    <2> SUFFICES ASSUME NEW x \in S PROVE x <= Max(T)
      OBVIOUS
    <2>1. PICK y \in T : x <= y
      OBVIOUS
    <2>2. x \in Nat /\ y \in Nat /\ y <= Max(T)
      BY <1>1
    <2> QED
      BY <2>1, <2>2, <1>1
  <1> QED
    BY <1>1, <1>2, MaxLeBound

LEMMA MaxAddZero ==
  ASSUME NEW S \in SUBSET Nat, IsFiniteSet(S)
  PROVE  Max(S \cup {0}) = Max(S)
  <1>1. IsFiniteSet(S \cup {0}) /\ (S \cup {0}) \in SUBSET Nat
    BY FS_AddElement
  <1>2. Max(S) \in Nat /\ Max(S \cup {0}) \in Nat
    BY <1>1, MaxProps
  <1>3. Max(S) <= Max(S \cup {0})
    BY <1>1, MaxLe
  <1>4. Max(S \cup {0}) <= Max(S)
    <2>1. \A n \in S \cup {0} : n <= Max(S)
      BY <1>2, MaxProps
    <2> QED
      BY <1>1, <1>2, <2>1, MaxLeBound
  <1> QED
    BY <1>2, <1>3, <1>4

-----------------------------------------------------------------------------
(* Finite sums SumOf(S, f).                                                 *)
LOCAL SumDef(f, g, T) ==
    IF T = {} THEN 0 ELSE LET x == CHOOSE x \in T : TRUE IN f[x] + g[T \ {x}]

LOCAL SumFn(S, f) ==
    CHOOSE sum : sum = [T \in SUBSET S |-> SumDef(f, sum, T)]

LOCAL LEMMA SumFnMatches ==
  \A S, f : SumOf(S, f) = SumFn(S, f)[S]
  BY DEF SumOf, SumFn, SumDef

LOCAL LEMMA SumFnEq ==
  ASSUME NEW S, IsFiniteSet(S), NEW f
  PROVE  SumFn(S, f) = [T \in SUBSET S |-> SumDef(f, SumFn(S, f), T)]
  <1> DEFINE Def(g, T) == SumDef(f, g, T)
             R == StrictSubsetOrdering(S)
             dom == SUBSET S
  <1>1. IsWellFoundedOn(R, dom)
    BY FS_StrictSubsetOrderingWellFounded, FS_FiniteSubsetsOfFinite DEF R, dom
  <1>2. WFDefOn(R, dom, Def)
    <2> SUFFICES ASSUME NEW g, NEW h, NEW T \in dom,
                        \A U \in SetLessThan(T, R, dom) : g[U] = h[U]
                 PROVE  Def(g, T) = Def(h, T)
      BY DEF WFDefOn
    <2>1. CASE T = {}
      BY <2>1 DEF Def, SumDef
    <2>2. CASE T # {}
      <3> DEFINE x == CHOOSE z \in T : TRUE
      <3>1. x \in T
        BY <2>2
      <3>2. T \ {x} \in SetLessThan(T, R, dom)
        BY <3>1 DEF SetLessThan, R, StrictSubsetOrdering, dom
      <3>3. g[T \ {x}] = h[T \ {x}]
        BY <3>2
      <3> QED
        BY <2>2, <3>3 DEF Def, SumDef
    <2> QED
      BY <2>1, <2>2
  <1>3. OpDefinesFcn(SumFn(S, f), dom, Def)
    BY DEF OpDefinesFcn, SumFn, Def, dom
  <1>4. WFInductiveDefines(SumFn(S, f), dom, Def)
    BY <1>1, <1>2, <1>3, WFInductiveDef
  <1> QED
    BY <1>4 DEF WFInductiveDefines, Def, dom

LOCAL LEMMA SumFnRestrict ==
  ASSUME NEW S, IsFiniteSet(S), NEW T \in SUBSET S, NEW f
  PROVE  SumFn(T, f)[T] = SumFn(S, f)[T]
  <1> DEFINE Def(g, U) == SumDef(f, g, U)
             R == StrictSubsetOrdering(T)
             dom == SUBSET T
             h == [U \in dom |-> SumFn(S, f)[U]]
  <1>0. IsFiniteSet(T)
    BY FS_Subset
  <1>1. IsWellFoundedOn(R, dom)
    BY <1>0, FS_StrictSubsetOrderingWellFounded, FS_FiniteSubsetsOfFinite DEF R, dom
  <1>2. WFDefOn(R, dom, Def)
    <2> SUFFICES ASSUME NEW g1, NEW g2, NEW U \in dom,
                        \A V \in SetLessThan(U, R, dom) : g1[V] = g2[V]
                 PROVE  Def(g1, U) = Def(g2, U)
      BY DEF WFDefOn
    <2>1. CASE U = {}
      BY <2>1 DEF Def, SumDef
    <2>2. CASE U # {}
      <3> DEFINE x == CHOOSE z \in U : TRUE
      <3>1. x \in U
        BY <2>2
      <3>2. U \ {x} \in SetLessThan(U, R, dom)
        BY <3>1 DEF SetLessThan, R, StrictSubsetOrdering, dom
      <3>3. g1[U \ {x}] = g2[U \ {x}]
        BY <3>2
      <3> QED
        BY <2>2, <3>3 DEF Def, SumDef
    <2> QED
      BY <2>1, <2>2
  <1>3. WFInductiveDefines(SumFn(T, f), dom, Def)
    BY <1>0, SumFnEq DEF WFInductiveDefines, Def, dom
  <1>4. WFInductiveDefines(h, dom, Def)
    <2>1. SumFn(S, f) = [U \in SUBSET S |-> Def(SumFn(S, f), U)]
      BY SumFnEq DEF Def
    <2>2. \A U \in dom : h[U] = Def(h, U)
      <3> SUFFICES ASSUME NEW U \in dom PROVE h[U] = Def(h, U)
        OBVIOUS
      <3>1. U \in SUBSET S
        BY DEF dom
      <3>2. h[U] = Def(SumFn(S, f), U)
        BY <2>1, <3>1 DEF h
      <3>3. CASE U = {}
        BY <3>2, <3>3 DEF Def, SumDef
      <3>4. CASE U # {}
        <4> DEFINE x == CHOOSE z \in U : TRUE
        <4>1. U \ {x} \in dom
          BY DEF dom
        <4>2. h[U \ {x}] = SumFn(S, f)[U \ {x}]
          BY <4>1 DEF h
        <4> QED
          BY <3>2, <3>4, <4>2 DEF Def, SumDef
      <3> QED
        BY <3>3, <3>4
    <2> QED
      BY <2>2 DEF WFInductiveDefines, h
  <1>5. WFInductiveUnique(dom, Def)
    BY <1>1, <1>2, WFDefOnUnique, Isa
  <1>6. SumFn(T, f) = h
    BY <1>3, <1>4, <1>5 DEF WFInductiveUnique
  <1> QED
    BY <1>6 DEF h, dom

LEMMA SumOfEmpty == \A f : SumOf({}, f) = 0
  <1> SUFFICES ASSUME NEW f PROVE SumOf({}, f) = 0
    OBVIOUS
  <1>1. SumFn({}, f) = [T \in SUBSET {} |-> SumDef(f, SumFn({}, f), T)]
    BY FS_EmptySet, SumFnEq
  <1>2. SumFn({}, f)[{}] = 0
    BY <1>1 DEF SumDef
  <1> QED
    BY <1>2, SumFnMatches

LEMMA SumOfStep ==
  ASSUME NEW S, IsFiniteSet(S), S # {}, NEW f
  PROVE  LET x == CHOOSE z \in S : TRUE IN SumOf(S, f) = f[x] + SumOf(S \ {x}, f)
  <1> DEFINE x == CHOOSE z \in S : TRUE
  <1>1. SumFn(S, f) = [T \in SUBSET S |-> SumDef(f, SumFn(S, f), T)]
    BY SumFnEq
  <1>2. SumFn(S, f)[S] = f[x] + SumFn(S, f)[S \ {x}]
    BY <1>1 DEF SumDef
  <1>3. S \ {x} \in SUBSET S
    OBVIOUS
  <1>4. SumFn(S \ {x}, f)[S \ {x}] = SumFn(S, f)[S \ {x}]
    BY <1>3, SumFnRestrict
  <1> QED
    BY <1>2, <1>4, SumFnMatches

(* Order independence and natural-number typing of SumOf.                   *)
LEMMA SumOfRemove ==
  ASSUME NEW S, IsFiniteSet(S), NEW f, \A x \in S : f[x] \in Nat
  PROVE  /\ SumOf(S, f) \in Nat
         /\ \A y \in S : SumOf(S, f) = f[y] + SumOf(S \ {y}, f)
  <1> DEFINE P(U) == SumOf(U, f) \in Nat /\ \A y \in U : SumOf(U, f) = f[y] + SumOf(U \ {y}, f)
  <1>1. ASSUME NEW U \in SUBSET S, \A V \in (SUBSET U) \ {U} : P(V)
        PROVE  P(U)
    <2>0. IsFiniteSet(U)
      BY FS_Subset
    <2>1. CASE U = {}
      BY <2>1, SumOfEmpty
    <2>2. CASE U # {}
      <3> DEFINE c == CHOOSE z \in U : TRUE
      <3>1. c \in U /\ f[c] \in Nat
        BY <2>2
      <3>2. U \ {c} \in (SUBSET U) \ {U}
        BY <3>1
      <3>3. SumOf(U, f) = f[c] + SumOf(U \ {c}, f)
        BY <2>0, <2>2, SumOfStep
      <3>4. SumOf(U \ {c}, f) \in Nat
        BY <1>1, <3>2
      <3>5. SumOf(U, f) \in Nat
        BY <3>1, <3>3, <3>4
      <3>6. ASSUME NEW y \in U PROVE SumOf(U, f) = f[y] + SumOf(U \ {y}, f)
        <4>1. CASE y = c
          BY <3>3, <4>1
        <4>2. CASE y # c
          <5>1. y \in U \ {c} /\ c \in U \ {y} /\ f[y] \in Nat
            BY <3>1, <4>2
          <5>2. U \ {y} \in (SUBSET U) \ {U}
            BY <3>6
          <5>3. (U \ {c}) \ {y} = (U \ {y}) \ {c}
            OBVIOUS
          <5>4. (U \ {c}) \ {y} \in (SUBSET U) \ {U}
            BY <3>1
          <5>5. SumOf((U \ {c}) \ {y}, f) \in Nat
            BY <1>1, <5>4
          <5>6. SumOf(U \ {c}, f) = f[y] + SumOf((U \ {c}) \ {y}, f)
            BY <1>1, <3>2, <5>1
          <5>7. SumOf(U \ {y}, f) = f[c] + SumOf((U \ {y}) \ {c}, f)
            BY <1>1, <5>2, <5>1
          <5> QED
            BY <3>1, <3>3, <5>1, <5>3, <5>5, <5>6, <5>7
        <4> QED
          BY <4>1, <4>2
      <3> QED
        BY <3>5, <3>6
    <2> QED
      BY <2>1, <2>2
  <1>2. HIDE DEF P
  <1>3. P(S)
    BY <1>1, FS_WFInduction, IsaM("blast")
  <1> QED
    BY <1>3 DEF P

LEMMA SumOfAdd ==
  ASSUME NEW S, IsFiniteSet(S), NEW x, x \notin S, NEW f,
         \A y \in S \cup {x} : f[y] \in Nat
  PROVE  SumOf(S \cup {x}, f) = f[x] + SumOf(S, f)
  <1>1. IsFiniteSet(S \cup {x})
    BY FS_AddElement
  <1>2. (S \cup {x}) \ {x} = S
    OBVIOUS
  <1> QED
    BY <1>1, <1>2, SumOfRemove

LEMMA SumOfNat ==
  ASSUME NEW S, IsFiniteSet(S), NEW f, \A x \in S : f[x] \in Nat
  PROVE  SumOf(S, f) \in Nat
  BY SumOfRemove

LEMMA SumOfEq ==
  ASSUME NEW S, IsFiniteSet(S), NEW f, NEW g,
         \A x \in S : f[x] \in Nat /\ f[x] = g[x]
  PROVE  SumOf(S, f) = SumOf(S, g)
  <1> DEFINE P(T) == SumOf(T, f) = SumOf(T, g)
  <1>1. P({})
    BY SumOfEmpty
  <1>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW x \in S \ T
        PROVE  P(T \cup {x})
    <2>1. \A y \in T \cup {x} : f[y] \in Nat /\ g[y] \in Nat /\ f[y] = g[y]
      OBVIOUS
    <2>2. SumOf(T \cup {x}, f) = f[x] + SumOf(T, f)
      BY <1>2, <2>1, SumOfAdd
    <2>3. SumOf(T \cup {x}, g) = g[x] + SumOf(T, g)
      BY <1>2, <2>1, SumOfAdd
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3
  <1>3. HIDE DEF P
  <1>4. P(S)
    BY <1>1, <1>2, FS_Induction, IsaM("blast")
  <1> QED
    BY <1>4 DEF P

LEMMA SumOfLe ==
  ASSUME NEW S, IsFiniteSet(S), NEW f, NEW g,
         \A x \in S : f[x] \in Nat /\ g[x] \in Nat /\ f[x] <= g[x]
  PROVE  SumOf(S, f) <= SumOf(S, g)
  <1> DEFINE P(T) == SumOf(T, f) <= SumOf(T, g)
  <1>1. P({})
    BY SumOfEmpty
  <1>2. ASSUME NEW T \in SUBSET S, IsFiniteSet(T), P(T), NEW x \in S \ T
        PROVE  P(T \cup {x})
    <2>1. \A y \in T \cup {x} : f[y] \in Nat /\ g[y] \in Nat /\ f[y] <= g[y]
      OBVIOUS
    <2>2. SumOf(T, f) \in Nat /\ SumOf(T, g) \in Nat
      BY <1>2, <2>1, SumOfNat
    <2>3. SumOf(T \cup {x}, f) = f[x] + SumOf(T, f)
      BY <1>2, <2>1, SumOfAdd
    <2>4. SumOf(T \cup {x}, g) = g[x] + SumOf(T, g)
      BY <1>2, <2>1, SumOfAdd
    <2> QED
      BY <1>2, <2>1, <2>2, <2>3, <2>4
  <1>3. HIDE DEF P
  <1>4. P(S)
    BY <1>1, <1>2, FS_Induction, IsaM("blast")
  <1> QED
    BY <1>4 DEF P

LEMMA SumOfDisjointUnion ==
  ASSUME NEW S, IsFiniteSet(S), NEW T, IsFiniteSet(T), S \cap T = {},
         NEW f, \A x \in S \cup T : f[x] \in Nat
  PROVE  SumOf(S \cup T, f) = SumOf(S, f) + SumOf(T, f)
  <1> DEFINE P(U) == SumOf(S \cup U, f) = SumOf(S, f) + SumOf(U, f)
  <1>0. SumOf(S, f) \in Nat
    BY SumOfNat
  <1>1. P({})
    BY <1>0, SumOfEmpty
  <1>2. ASSUME NEW U \in SUBSET T, IsFiniteSet(U), P(U), NEW x \in T \ U
        PROVE  P(U \cup {x})
    <2>1. IsFiniteSet(S \cup U)
      BY <1>2, FS_Union
    <2>2. x \notin S \cup U /\ x \notin U /\ f[x] \in Nat
      OBVIOUS
    <2>3. S \cup (U \cup {x}) = (S \cup U) \cup {x}
      OBVIOUS
    <2>4. \A y \in (S \cup U) \cup {x} : f[y] \in Nat
      OBVIOUS
    <2>5. \A y \in U \cup {x} : f[y] \in Nat
      OBVIOUS
    <2>6. SumOf((S \cup U) \cup {x}, f) = f[x] + SumOf(S \cup U, f)
      BY <2>1, <2>2, <2>4, SumOfAdd
    <2>7. SumOf(U \cup {x}, f) = f[x] + SumOf(U, f)
      BY <1>2, <2>2, <2>5, SumOfAdd
    <2>8. SumOf(U, f) \in Nat
      BY <1>2, <2>5, SumOfNat
    <2> QED
      BY <1>0, <1>2, <2>2, <2>3, <2>6, <2>7, <2>8
  <1>3. HIDE DEF P
  <1>3a. IsFiniteSet(T)
    OBVIOUS
  <1>4. P(T)
    BY ONLY <1>3a, <1>1, <1>2, FS_Induction, IsaM("blast")
  <1> QED
    BY <1>4 DEF P

LEMMA SumOfSubset ==
  ASSUME NEW S, IsFiniteSet(S), NEW T \in SUBSET S, NEW f,
         \A x \in S : f[x] \in Nat
  PROVE  SumOf(T, f) <= SumOf(S, f)
  <1>1. IsFiniteSet(T) /\ IsFiniteSet(S \ T)
    BY FS_Subset, FS_Difference
  <1>2. T \cup (S \ T) = S /\ T \cap (S \ T) = {}
    OBVIOUS
  <1>3. SumOf(S, f) = SumOf(T, f) + SumOf(S \ T, f)
    BY <1>1, <1>2, SumOfDisjointUnion
  <1>4. SumOf(T, f) \in Nat /\ SumOf(S \ T, f) \in Nat
    BY <1>1, SumOfNat
  <1> QED
    BY <1>3, <1>4
=============================================================================
