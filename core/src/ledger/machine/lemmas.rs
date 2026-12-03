//! Facts about sequences and pick maps that the machine's steps use.

// The parent's imports, state and specifications.
use super::*;

verus! {

pub(super) proof fn lemma_push_contains<A>(s: Seq<A>, a: A, x: A)
    ensures
        s.push(a).contains(x) <==> (s.contains(x) || x == a),
{
    if s.push(a).contains(x) {
        let k = choose|k: int| 0 <= k < s.push(a).len() && s.push(a)[k] == x;
        if k < s.len() {
            assert(s[k] == x);
        }
    }
    if s.contains(x) {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
        assert(s.push(a)[k] == x);
    }
    if x == a {
        assert(s.push(a)[s.len() as int] == x);
    }
}

pub(super) proof fn lemma_push_no_duplicates<A>(s: Seq<A>, a: A)
    requires
        s.no_duplicates(),
        !s.contains(a),
    ensures
        s.push(a).no_duplicates(),
{
    assert forall|i: int, j: int| 0 <= i < j < s.push(a).len() implies s.push(a)[i] != s.push(
        a,
    )[j] by {
        if j == s.len() {
            assert(s[i] == s.push(a)[i]);
        }
    }
}

/// The domain of a pick map is the candidates picked.
pub proof fn lemma_pick_map_dom(picks: Seq<(ObjectId, ObjectId)>)
    ensures
        forall|r: ObjectId|
            #[trigger] pick_map(picks).contains_key(r) <==> picks.map_values(
                |p: (ObjectId, ObjectId)| p.0,
            ).contains(r),
    decreases picks.len(),
{
    if picks.len() > 0 {
        let prefix_picks = picks.drop_last();
        lemma_pick_map_dom(prefix_picks);
        let firsts = picks.map_values(|p: (ObjectId, ObjectId)| p.0);
        let prefix = prefix_picks.map_values(|p: (ObjectId, ObjectId)| p.0);
        let last = picks.last().0;
        assert(firsts =~= prefix.push(last));
        assert forall|r: ObjectId|
            #[trigger] pick_map(picks).contains_key(r) <==> firsts.contains(r) by {
            assert(pick_map(picks) == pick_map(prefix_picks).insert(last, picks.last().1));
            assert(pick_map(prefix_picks).contains_key(r) <==> prefix.contains(r));
            if firsts.contains(r) {
                let k = choose|k: int| 0 <= k < firsts.len() && firsts[k] == r;
                if k < prefix.len() {
                    assert(prefix[k] == r);
                } else {
                    assert(r == last);
                }
            }
            if prefix.contains(r) {
                let k = choose|k: int| 0 <= k < prefix.len() && prefix[k] == r;
                assert(firsts[k] == r);
            }
            if r == last {
                assert(firsts[prefix.len() as int] == r);
            }
        }
    } else {
        assert(pick_map(picks) =~= Map::empty());
    }
}

} // verus!
