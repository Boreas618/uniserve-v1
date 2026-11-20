//! The cache as completions change it, over the session of `scheduler::tests::bench`:
//! group A's blocks of class `KV` lie in the region numbered 4 (index 0), group B's in
//! region 5 (index 1). Most cases drive a [`Kv`] built alone; the last ones drive it
//! through a scheduler on a real queue pair, where the scheduler's responses to copies take
//! part.

use std::num::NonZeroU32;
use std::sync::atomic::Ordering;

use crate::batch::cache::CacheGroupKind;
use proto::config::{KvCacheConfig, SchedulerConfig};
use storage::Key;
use storage::runtime::{self, Cause, Completion, OwnerId, Tier};

use super::super::super::tests::{A, B, Bench, KV, OWNER_A, PRODUCT, attached, bench, key};
use super::super::super::{Request, WorkerGroup};
use super::super::tests::kv;
use super::super::{Cached, DEVICE, HOST, Kv, REMOTE};

/// The KV decisions of the bench's session alone, with request 1 attached to group A under
/// `OWNER_A` as the holder of what they are told.
struct Alone {
    kv: Kv,
    groups: Vec<WorkerGroup>,
    config: SchedulerConfig,
    holder: Request,
}

fn alone() -> Alone {
    let (kv, groups) = kv(4096);
    Alone {
        kv,
        groups,
        config: SchedulerConfig::default(),
        holder: attached(&[(A, OWNER_A, 3)]),
    }
}

impl Alone {
    /// The completion `completion` of `asked`, which acts for the holder while `held`.
    fn learn(&mut self, asked: &runtime::Request, completion: &Completion, held: bool) {
        let holder = held.then_some(&self.holder);
        let groups = &self.groups;
        self.kv.learn((asked, None), holder, completion, groups);
    }

    /// `commit`, submitted and stamped by group A's workers, responded to with `Committed`.
    fn commit(&mut self, commit: runtime::Request, held: bool) {
        self.kv.submitted(&commit);
        let mut stamped = commit;
        if let runtime::Request::Commit { after, .. } = &mut stamped {
            after.push((A, 1));
        }
        self.learn(&stamped, &Completion::Committed, held);
    }

    /// A `Listing` of 64-token blocks of class `KV` whose device copies lie in group A, each
    /// with its tiers.
    fn list(&mut self, keys: &[(Key, u8)]) {
        let keys = keys
            .iter()
            .map(|&(key, tiers)| (key, KV, 64, tiers, 1, 0))
            .collect();
        self.kv.submitted(&runtime::Request::List);
        self.learn(
            &runtime::Request::List,
            &Completion::Listing { keys },
            false,
        );
    }

    /// The holder gave up `keys`.
    fn unpin(&mut self, keys: &[Key]) {
        let groups = &self.groups;
        let holder = Some(&mut self.holder);
        self.kv.unpin(holder, keys, groups);
    }

    /// The `Victims` a step installs with nothing else not yet written, and whether it asks
    /// for a `List`.
    fn victims(&mut self) -> (Vec<runtime::Request>, bool) {
        let taking = vec![0; self.kv.region_count()];
        let (config, groups) = (&self.config, &self.groups);
        self.kv.victims((&taking, 0), (false, 0), config, groups)
    }
}

fn victims(keys: &[Key]) -> runtime::Request {
    runtime::Request::Victims {
        region: 4,
        keys: keys.to_vec(),
    }
}

fn commit(at: u32, key: Key) -> runtime::Request {
    runtime::Request::Commit {
        owner: OWNER_A,
        class: KV,
        at,
        key,
        tokens: 64,
        after: Vec::new(),
    }
}

fn pin(keys: &[Key]) -> runtime::Request {
    runtime::Request::Pin {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: keys.to_vec(),
    }
}

fn pinned(blocks: u32, host: u32) -> Completion {
    Completion::Pinned {
        blocks: (0..blocks).map(|block| vec![(4, block + 1, 1)]).collect(),
        host,
    }
}

fn lookup(count: u8) -> Vec<Key> {
    (1..=count).map(key).collect()
}

#[test]
fn a_committed_block_joins_the_order_when_its_last_holder_gives_it_up() {
    let mut alone = alone();

    // The request still holds the block it committed: cached, held, in no order.
    alone.commit(commit(0, key(1)), true);
    assert_eq!(alone.victims(), (Vec::new(), false));

    // Given up, it joins the order, whose head is installed once.
    alone.unpin(&[key(1)]);
    assert_eq!(alone.victims(), (vec![victims(&[key(1)])], false));
    assert_eq!(alone.victims(), (Vec::new(), false));

    // A block committed for a request that left before the response is in the order at once,
    // behind the block given up before it: a commit outlives its owner's `Detach` (BP §9,
    // R6), and the write policy may store the block.
    alone.commit(commit(1, key(2)), false);
    assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));
}

/// A block its request gave up before its `Commit` was responded to enters the eviction order
/// as it was given up, ahead of a block given up after it but committed first.
#[test]
fn a_block_given_up_before_its_commit_is_responded_to_keeps_the_rank_it_was_given_up_with() {
    let mut alone = alone();
    alone.kv.submitted(&commit(0, key(1)));
    alone.unpin(&[key(1)]);
    alone.commit(commit(1, key(2)), true);
    alone.unpin(&[key(2)]);

    let mut responded = commit(0, key(1));
    if let runtime::Request::Commit { after, .. } = &mut responded {
        after.push((A, 1));
    }
    alone.learn(&responded, &Completion::Committed, false);
    assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));
}

/// A request that gives up the blocks it holds puts them in the eviction order the deepest
/// first (SD §4.4).
#[test]
fn a_release_of_many_blocks_joins_the_eviction_order_deepest_first() {
    let mut alone = alone();
    for (at, byte) in [(0, 1), (1, 2), (2, 3)] {
        alone.commit(commit(at, key(byte)), true);
    }
    assert_eq!(alone.victims(), (Vec::new(), false));

    alone.unpin(&[key(1), key(2), key(3)]);
    let head = victims(&[key(3), key(2), key(1)]);
    assert_eq!(alone.victims(), (vec![head], false));
}

/// Blocks an admission pins leave the eviction order (SD §4.4, §4.5), and a block pinned by
/// one more request stays out of it.
#[test]
fn pinned_blocks_leave_the_eviction_order() {
    let mut alone = alone();
    alone.list(&[(key(1), DEVICE), (key(2), DEVICE), (key(3), DEVICE)]);
    let head = victims(&[key(1), key(2), key(3)]);
    assert_eq!(alone.victims(), (vec![head], false));

    alone.learn(&pin(&[key(3), key(1)]), &pinned(2, 0), true);
    alone.learn(&pin(&[key(3)]), &pinned(1, 0), true);
    assert_eq!(alone.victims(), (vec![victims(&[key(2)])], false));
}

/// Blocks a scheduler never used enter its eviction order as its startup `Listing` orders
/// them (the blocks the serving schedulers would evict first first), not by their keys: a
/// scheduler that starts beside a warm cache installs a head that names them in the
/// listing's order.
#[test]
fn listed_blocks_enter_the_eviction_order_as_the_listing_orders_them() {
    let mut alone = alone();
    // One step of 128 tokens takes two blocks of 64 tokens: the head covers two units.
    alone.config.max_num_batched_tokens = 128;
    alone.list(&[(key(3), DEVICE), (key(1), DEVICE), (key(2), DEVICE)]);
    assert_eq!(alone.victims(), (vec![victims(&[key(3), key(1)])], false));
}

#[test]
fn the_order_is_least_recently_used_first_and_available_counts_what_lies_beyond_its_head() {
    let mut alone = alone();
    // One step of 128 tokens takes two blocks of 64 tokens: the head covers two units.
    alone.config.max_num_batched_tokens = 128;
    alone.list(&[(key(1), DEVICE), (key(2), DEVICE), (key(3), DEVICE)]);
    assert_eq!(alone.victims(), (vec![victims(&[key(1), key(2)])], false));

    // The buffer pool's word counts the head; the KV decisions add the block beyond it.
    alone.kv.set_words(0, [5, 0, 0]);
    alone.kv.read_capacity(&[]);
    assert_eq!(alone.kv.available(0), 6);

    // A block pinned and given up again is the most recently used.
    alone.learn(&pin(&[key(1)]), &pinned(1, 0), true);
    alone.unpin(&[key(1)]);
    assert_eq!(alone.victims(), (vec![victims(&[key(2), key(3)])], false));
    alone.kv.read_capacity(&[]);
    assert_eq!(alone.kv.available(0), 6);

    // What the requests not yet responded to take is not available.
    alone.kv.read_capacity(&[(0, 4)]);
    assert_eq!(alone.kv.available(0), 2);
}

/// The head of an order covers one step's tokens in blocks of the class's own size: a step
/// of 128 tokens takes 8 blocks of a cache group of 16-token blocks, whatever block size the
/// deployment states for its widest cache group (SD §4.5).
#[test]
fn the_head_covers_a_steps_tokens_in_blocks_of_the_classs_own_size() {
    let mut alone = alone();
    alone.config.max_num_batched_tokens = 128;
    let capacity = alone.groups[0].capacity_mut();
    capacity.kv_cache = Some(KvCacheConfig {
        block_size: NonZeroU32::new(64),
        ..KvCacheConfig::default()
    });
    capacity.cache_groups = vec![(CacheGroupKind::Full, 16)];

    let listed: Vec<(Key, u8)> = lookup(10).into_iter().map(|key| (key, DEVICE)).collect();
    alone.list(&listed);
    assert_eq!(alone.victims(), (vec![victims(&lookup(8))], false));
}

#[test]
fn pins_evictions_and_refusals_correct_what_cache_expects() {
    let mut alone = alone();
    let both = DEVICE | HOST;
    alone.list(&[
        (key(1), DEVICE),
        (key(2), both),
        (key(3), DEVICE),
        (key(4), DEVICE),
        (key(5), DEVICE),
    ]);
    let keys = lookup(6);
    assert_eq!(
        alone.kv.expected_hit(&keys, A),
        [DEVICE, both, DEVICE, DEVICE, DEVICE, 0]
    );
    assert_eq!(alone.kv.expected_hit(&keys, B), [0, HOST, 0, 0, 0, 0]);

    // One key of three pinned: the other two are not valid in the group, and the first of
    // them has a host copy, the second none.
    alone.learn(&pin(&keys[..3]), &pinned(1, 1), true);
    assert_eq!(
        alone.kv.expected_hit(&keys, A),
        [DEVICE, HOST, 0, DEVICE, DEVICE, 0]
    );

    // A key an allocation evicted, and a clone's source the buffer pool does not hold.
    let allocate = runtime::Request::Allocate {
        owner: OWNER_A,
        class: KV,
        at: 1,
        count: 1,
        units: 0,
    };
    let allocated = Completion::Allocated {
        runs: vec![(4, 2, 1)],
        evicted: vec![key(4)],
    };
    alone.learn(&allocate, &allocated, true);
    let clone = runtime::Request::Clone {
        owner: OWNER_A,
        class: KV,
        at: 2,
        key: key(5),
    };
    alone.learn(&clone, &Completion::Refused { cause: Cause::Key }, true);
    assert_eq!(alone.kv.expected_hit(&keys, A), [DEVICE, HOST, 0, 0, 0, 0]);
    let groups = &alone.groups;
    assert!(
        alone.kv.victim(Cached::id(&key(1)), 0, groups).is_none(),
        "it is held"
    );
    assert!(
        alone.kv.victim(Cached::id(&key(2)), 0, groups).is_none(),
        "on the host alone"
    );

    // Keys left on no tier are gone.
    for byte in [3, 4, 5] {
        assert!(
            alone.kv.class_of(&key(byte)).is_none(),
            "key {byte} is gone"
        );
    }
}

/// Evictable units the eviction order cannot account for, beyond what the responses not read
/// yet may have made shared, ask for one `List`, and no more while it is without a response.
#[test]
fn evictable_units_the_order_cannot_account_for_ask_for_one_list() {
    let mut alone = alone();
    alone.list(&[(key(1), DEVICE)]);

    // Three unpinned units in the region, of which the scheduler knows one.
    alone.kv.set_words(0, [0, 0, 3]);
    let taking = vec![0; alone.kv.region_count()];
    let (config, groups) = (&alone.config, &alone.groups);
    let pending = alone.kv.victims((&taking, 2), (false, 0), config, groups);
    assert_eq!(
        pending,
        (vec![victims(&[key(1)])], false),
        "two may be pending"
    );

    assert_eq!(alone.victims(), (Vec::new(), true));
    alone.kv.submitted(&runtime::Request::List);
    assert_eq!(alone.victims(), (Vec::new(), false), "one is asked");
}

/// A pin holds a key's device block; its host copy stays in the host region's order, which
/// the buffer pool's `evictable` word of that region counts: no `List` is asked for it.
#[test]
fn a_pinned_blocks_host_copy_stays_in_the_host_regions_order() {
    let mut alone = alone();
    // The region numbered 6 (index 2) stands for the host region of class `KV`, its blocks
    // one unit.
    alone.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
    alone.kv.classes_mut()[usize::from(PRODUCT)].units = 1;
    alone.list(&[(key(1), DEVICE | HOST)]);
    let host_victims = runtime::Request::Victims {
        region: 6,
        keys: vec![key(1)],
    };
    assert_eq!(
        alone.victims(),
        (vec![victims(&[key(1)]), host_victims], false)
    );

    // A request pins the device block; the host copy is still evictable there, and the
    // device region's order loses the block: every evictable unit is accounted for.
    alone.kv.set_words(2, [0, 0, 1]);
    alone.learn(&pin(&[key(1)]), &pinned(1, 0), true);
    assert_eq!(alone.victims(), (vec![victims(&[])], false));
}

#[test]
fn a_listing_states_the_whole_cache() {
    let mut alone = alone();
    alone.list(&[(key(1), DEVICE), (key(2), DEVICE | HOST)]);
    alone.list(&[(key(2), DEVICE), (key(3), HOST)]);
    assert_eq!(alone.kv.expected_hit(&lookup(3), A), [0, DEVICE, HOST]);

    // The first listing's block that the second does not name is gone.
    assert!(alone.kv.class_of(&key(1)).is_none());
    assert_eq!(alone.kv.class_of(&key(3)), Some(KV));
}

/// A block whose host copy the host tier evicted while its device copy stayed is not offered
/// to the host again: storing it would evict the next least recently used host copy, itself
/// a device block offered again in turn, for as long as the device holds more of the class's
/// blocks than its host region (SD §4.4 "The write policy").
#[test]
fn a_block_the_host_tier_evicted_is_not_offered_again_while_on_the_device() {
    let mut alone = alone();
    // The region numbered 6 (index 2) is the host region of class `KV`, its blocks one unit.
    alone.kv.regions_mut()[2].1.tier = Tier::Host;
    alone.kv.classes_mut()[usize::from(KV)].host = Some((2, 1));
    alone.list(&[(key(1), DEVICE | HOST), (key(2), DEVICE)]);
    assert!(alone.kv.unhosted().is_empty(), "a listing offers nothing");

    // Key 2's store took the host unit of key 1's copy.
    let store = runtime::Request::Store {
        group: A,
        keys: vec![key(2)],
        tier: Tier::Host,
    };
    let copy = Completion::Copy {
        group: A,
        keys: vec![key(2)],
        from: vec![(4, 2, 1)],
        to: vec![(6, 1, 1)],
        evicted: vec![key(1)],
        encodings: None,
        parts: Vec::new(),
    };
    alone.learn(&store, &copy, false);

    assert_eq!(alone.kv.expected_hit(&lookup(1), A), [DEVICE]);
    assert!(alone.kv.unhosted().is_empty());
}

/// The remote store's response names the keys it stored, and a prefetch brings the leading
/// keys the source found to the host.
#[test]
fn a_remote_store_and_a_prefetch_place_the_keys_they_name() {
    let mut alone = alone();
    alone.list(&[(key(1), DEVICE)]);
    let remote = runtime::Request::Store {
        group: A,
        keys: vec![key(1)],
        tier: Tier::Remote,
    };
    let stored = Completion::Stored { keys: vec![key(1)] };
    alone.learn(&remote, &stored, false);
    let prefetch = runtime::Request::Prefetch {
        group: A,
        class: KV,
        units: 0,
        keys: vec![key(4), key(5), key(6)],
        deadline: 0,
    };
    let prefetched = Completion::Prefetched {
        found: 2,
        evicted: Vec::new(),
    };
    alone.learn(&prefetch, &prefetched, false);
    assert_eq!(
        alone.kv.expected_hit(&lookup(6), A),
        [DEVICE | REMOTE, 0, 0, HOST, HOST, 0]
    );
}

/// The request `Bench::attach` adds.
const ID: proto::request::RequestId = proto::request::RequestId(1);

type Output = (
    runtime::RequestId,
    Option<OwnerId>,
    runtime::Request,
    Completion,
);

/// Writes `request`, which takes no stamp, responds to it with `completion`, and returns what the
/// scheduler applies.
fn exchange(bench: &mut Bench, request: runtime::Request, completion: &Completion) -> Vec<Output> {
    bench.scheduler.submit(request);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    assert_eq!(taken.len(), 1, "one request was written");
    bench.complete(taken[0].0, completion);
    bench.responses()
}

/// A copy's request is applied as the keys its copy covers, and the response to its `Finish`,
/// stamped by the copy's group, places them for the scheduler's owner; the scheduler reads
/// the capacity words the buffer pool writes for the KV decisions.
#[test]
fn a_copy_names_the_keys_it_covers_and_the_response_to_its_finish_places_them() {
    let mut bench = bench(4096);
    bench.attach(&[(A, OWNER_A, 3)]);

    // A load of three keys whose copy covers two: the request applied names those two.
    let load = |count| runtime::Request::Load {
        owner: OWNER_A,
        class: KV,
        at: 0,
        keys: lookup(count),
    };
    let copy = Completion::Copy {
        group: A,
        keys: lookup(2),
        from: vec![(9, 0, 1), (9, 1, 1)],
        to: vec![(4, 2, 1), (4, 3, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    let responses = exchange(&mut bench, load(3), &copy);
    assert_eq!(responses[0].2, load(2));

    let mut finish = runtime::Request::Finish {
        copy: responses[0].0,
        ok: true,
        after: Vec::new(),
    };
    if let runtime::Request::Finish { after, .. } = &mut finish {
        after.push((A, 1));
    }
    bench.scheduler.stamped(vec![finish]);
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    assert_eq!(taken.len(), 1, "the stamped request was written");
    bench.complete(taken[0].0, &Completion::Loaded);
    let responses = bench.responses();
    assert_eq!(responses[0].2, load(2));
    let kv = &bench.scheduler.kv;
    assert_eq!(kv.expected_hit(&lookup(3), A), [DEVICE, DEVICE, 0]);
    let groups = &bench.scheduler.groups;
    assert!(
        kv.victim(Cached::id(&key(1)), 0, groups).is_none(),
        "loaded for the request"
    );
    bench.scheduler.unpin(ID, &lookup(2));
    let kv = &bench.scheduler.kv;
    let groups = &bench.scheduler.groups;
    assert!(kv.victim(Cached::id(&key(1)), 0, groups).is_some());

    // The buffer pool's `available` word of region 4 is register 2; the two blocks given up
    // lie beyond the head the scheduler installed.
    bench.pool.register(2).store(7, Ordering::Release);
    bench.scheduler.read_capacity();
    assert_eq!(bench.scheduler.kv.available(0), 9);
}
