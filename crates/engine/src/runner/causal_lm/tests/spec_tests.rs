use super::*;

#[test]
fn a_generation_of_other_graph_options_switches_the_runner_to_its_buckets_whole() {
    use testkit::LONG;

    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config(false)).unwrap(),
    ));
    let (worker, serving) = serving_worker(&cache);
    let before = served(&worker);
    let ended = |submission: crate::error::Result<crate::worker::completion::Submission>| {
        submission.unwrap().wait_timeout(LONG)
    };

    // The buckets drop the decode bucket of four rows and the prefill of eighty tokens, and
    // gains a decode bucket of eight rows; a scored row reports one candidate fewer.
    let options = crate::runner::GraphOptions {
        buckets: Buckets::causal_lm(&[2, 8], &[8], true),
        candidates: CANDIDATES - 1,
        drafts: 0,
        package: None,
    };
    let after: Vec<Bucket> = Buckets::causal_lm(&[2, 8], &[8], true)
        .iter()
        .copied()
        .collect();
    reshaped(&worker, &serving, 2, &options);

    // Prepared and captured, the shape serves nothing until the switch.
    assert_eq!(served(&worker), before);
    assert!(matches!(ended(worker.switch(2)), Some(Status::Success(_))));
    assert_eq!(served(&worker), after);

    // A rollback serves the kept shape again, whole.
    assert!(matches!(
        ended(worker.rollback(2)),
        Some(Status::Success(_))
    ));
    assert_eq!(served(&worker), before);

    // Prepared again and committed, the shape serves on, and a later generation of the same
    // options captures its buckets again as any kernel generation does.
    reshaped(&worker, &serving, 3, &options);
    assert!(matches!(ended(worker.switch(3)), Some(Status::Success(_))));
    assert!(matches!(ended(worker.commit(3)), Some(Status::Success(_))));
    assert_eq!(served(&worker), after);
    let served_keys = worker
        .call("reading the served keys", |runners| {
            Ok(runners[0].graphs().keys())
        })
        .unwrap();
    let next = holding(None, 4, &served_keys, &unlaunched_kernel());
    assert!(matches!(
        ended(worker.prepare(next, None)),
        Some(Status::Success(_))
    ));
    let order = worker.order(4).unwrap();
    let examined: Vec<Bucket> = {
        let mut buckets: Vec<Bucket> = order.into_iter().map(|(_, bucket)| bucket).collect();
        buckets.sort();
        buckets
    };
    assert_eq!(examined, after);
    worker.close().unwrap();
}

#[test]
fn options_the_runner_cannot_serve_in_place_prepare_nothing() {
    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config(false)).unwrap(),
    ));
    let (worker, _) = serving_worker(&cache);

    // A runner over a cache that lays out no draft cache verifies no drafts.
    let drafting = crate::runner::GraphOptions {
        buckets: Buckets::causal_lm(&[2, 4], &[8, 80], true),
        candidates: CANDIDATES,
        drafts: 2,
        package: None,
    };
    let model = crate::runner::model::Model::Text(Arc::new(Tiny::drafting(false)));
    let refused = worker
        .measure(&drafting, Some(model))
        .unwrap_err()
        .to_string();
    assert!(refused.contains("lays no draft cache out"), "{refused}");
    worker.close().unwrap();
}

/// A runner that speculates nothing over a cache that lays the draft cache out: the draft cache
/// is lent to it, kept for a shape that verifies drafts.
fn unspeculating() -> CausalLmRunner {
    let config = CausalLmConfig {
        draft_pool: Some(POOL),
        ..config()
    };
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
    );
    let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);

    let mut runner = CausalLmRunner::new(
        Arc::new(Tiny::new(false)),
        config,
        graphs,
        None,
        vec![group(PAGES, pooled)],
        None,
    )
    .unwrap();
    runner.set_draft_cache(draft_cache()).unwrap();
    runner
}

/// A generation whose drafts start speculating serves verifications with the model it loaded
/// for them, over the draft cache the runner kept, from its switch on; one whose drafts stop
/// serves decodes again. Each refuses the serving model where it loads no drafter.
#[test]
fn a_generation_of_drafts_from_or_to_none_switches_between_decodes_and_verifications() {
    let graph_buckets = Buckets::causal_lm(&[2, 4], &[8, 80], true);
    let options = |drafts: u32| crate::runner::GraphOptions {
        buckets: graph_buckets.clone(),
        candidates: CANDIDATES,
        drafts,
        package: None,
    };
    let kernels = Arc::new(crate::modules::kernels::generation(2));

    // Drafts need the drafter: the serving model loaded none.
    let mut runner = unspeculating();
    let refused = runner.measure(&options(DRAFTS), None).err().unwrap();
    assert!(refused.to_string().contains("no drafter"), "{refused}");

    let drafter: Arc<dyn TextModel> = Arc::new(Tiny::drafting(false));
    let drafter_model = crate::runner::model::Model::Text(Arc::clone(&drafter));
    let measured = runner
        .measure(&options(DRAFTS), Some(&drafter_model))
        .unwrap()
        .unwrap();
    assert!(measured.storage > 0, "a verifying shape keeps its outputs");
    let values = CausalLmRunner::input_bytes(&speculating_config(), &*drafter).unwrap();
    assert!(
        runner
            .reshape(
                2,
                (&options(DRAFTS), Some(&drafter_model)),
                Arc::clone(&kernels),
                (None, values),
            )
            .unwrap()
    );
    assert_eq!(
        runner.reshaped_phases(),
        [Phase::Prefill, Phase::Verify, Phase::Refill]
    );
    assert_eq!(runner.phases(), [Phase::Prefill, Phase::Decode]);

    assert!(runner.switch_shape(2).unwrap());
    assert_eq!(
        runner.phases(),
        [Phase::Prefill, Phase::Verify, Phase::Refill]
    );
    assert!(
        runner
            .buckets()
            .iter()
            .any(|bucket| crate::runner::causal_lm::verifies(bucket.variant))
    );

    // Rolled back, the runner decodes again with the serving model.
    assert!(runner.rollback_shape(2).unwrap());
    assert_eq!(runner.phases(), [Phase::Prefill, Phase::Decode]);
    assert!(
        !runner
            .buckets()
            .iter()
            .any(|bucket| crate::runner::causal_lm::verifies(bucket.variant))
    );

    // A speculating runner's generation of no drafts decodes with the model that released the
    // drafter, and its commit releases the verifying shape.
    let mut speculating = speculating(false);
    let released: Arc<dyn TextModel> = Arc::new(Tiny::new(false));
    let released_model = crate::runner::model::Model::Text(Arc::clone(&released));
    let values = CausalLmRunner::input_bytes(&config(), &*released).unwrap();
    assert!(
        speculating
            .reshape(
                3,
                (&options(0), Some(&released_model)),
                kernels,
                (None, values)
            )
            .unwrap()
    );
    assert!(speculating.switch_shape(3).unwrap());
    assert_eq!(
        speculating.phases(),
        [Phase::Prefill, Phase::Decode, Phase::Refill]
    );
    assert!(speculating.commit_shape(3).unwrap());
    assert_eq!(
        speculating.phases(),
        [Phase::Prefill, Phase::Decode, Phase::Refill]
    );
}

#[test]
fn a_runner_over_the_rank_s_cache_and_state_profiles_and_captures_every_bucket() {
    // A model that attends over the cache alone, and one that keeps a recurrent state in it.
    let plain = KvCacheMemory::meta(cache_config(false)).unwrap();
    assert_eq!(over(&plain).graphs().buckets().len(), 12);

    let cache = KvCacheMemory::meta(cache_config(true)).unwrap();
    assert_eq!(over(&cache).graphs().buckets().len(), 12);

    // A cache of other request slots than the runner's is not the runner's.
    let mut fewer = cache_config(false);
    fewer.slots = SLOTS - 1;
    let fewer = KvCacheMemory::meta(fewer).unwrap();
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&self::config(), &Tiny::new(false)).unwrap(),
    );
    let model = Arc::new(Tiny::new(false));
    assert!(CausalLmRunner::over(model, self::config(), graphs, None, &fewer).is_err());
}

/// The regions a test cache's memory is numbered by: its units and the host pages of each of its
/// groups.
fn regions(cache: &KvCacheMemory) -> CacheRegions {
    let groups = cache.layout().group_count();

    CacheRegions {
        units: UNITS,
        host: (0..groups).map(|group| Some(4 + group as u8)).collect(),
    }
}

/// A runner over the rank's `cache`, with the hook that issues its page work on it.
fn wired(cache: &Arc<Mutex<KvCacheMemory>>) -> CausalLmRunner {
    let mut runner = over(&lock(cache));
    runner.set_page_work(wiring::page_work(Arc::clone(cache), None));
    runner
}

#[test]
fn the_tables_changes_are_written_into_the_pooled_rows_a_forward_gathers() {
    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config(false)).unwrap(),
    ));
    let mut runner = wired(&cache);

    // Every row of the pooled table names the padding unit before a request holds a block.
    let width = TABLE_WIDTH;
    assert!(
        lock(&cache)
            .host_table(0)
            .unwrap()
            .iter()
            .all(|unit| *unit == 0)
    );

    // The last slot and the first get blocks from the buffer pool; the worker hands the
    // runner the table's changes before the batch that reads them.
    let mut tables = held(&[]);
    for (slot, units) in [(SLOTS, [3, 5]), (1, [7, 8])] {
        attach(&mut tables, slot);
        allocate(
            &mut tables,
            slot,
            0,
            0,
            &[(UNITS, units[0], 1), (UNITS, units[1], 1)],
        );
    }
    runner.write_tables(&tables.take_changes()).unwrap();

    {
        let cache = lock(&cache);
        let table = cache.host_table(0).unwrap();

        // Slot `s` owns row `s - 1`, the row the runner's forward gathers for it, and the
        // padding row past the last slot's still names the padding unit.
        assert_eq!(table[..width], [7, 8, 0, 0]);
        assert_eq!(table[(SLOTS as usize - 1) * width..][..width], [3, 5, 0, 0]);
        assert_eq!(table[SLOTS as usize * width..], [0; TABLE_WIDTH]);
    }

    // Entries that leave name the padding unit again.
    tables
        .apply(&Request::Release {
            owner: OwnerId(u64::from(SLOTS)),
            class: 0,
            at: 0,
            count: 1,
            after: vec![],
        })
        .unwrap();
    runner.write_tables(&tables.take_changes()).unwrap();
    let row = lock(&cache).host_table(0).unwrap()[(SLOTS as usize - 1) * width..][..width].to_vec();
    assert_eq!(row, [0, 5, 0, 0]);

    // A change the cache refuses fails, and writes nothing: a unit past the pool.
    let mut outside = held(&[]);
    attach(&mut outside, 2);
    allocate(&mut outside, 2, 0, 0, &[(UNITS, PAGES as u32, 1)]);
    let refused = runner.write_tables(&outside.take_changes()).unwrap_err();
    assert!(matches!(refused, Error::Invalid(_)), "{refused}");
    assert!(
        lock(&cache).host_table(0).unwrap()[width..2 * width]
            .iter()
            .all(|unit| *unit == 0)
    );
}

#[test]
fn a_copy_between_two_runs_is_issued_on_the_cache_and_ends_with_the_batch() {
    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config(false)).unwrap(),
    ));
    let mut runner = wired(&cache);
    let clone = |runs: Vec<(Run, Run)>| BlockCopy {
        request: storage::runtime::RequestId(5),
        runs,
        encodings: None,
    };

    // A copy names its runs by the regions the buffer pool numbered: before they are stated,
    // none is issued.
    let units = clone(vec![((UNITS, 3, 1), (UNITS, 4, 1))]);
    let unstated = runner.copy(std::slice::from_ref(&units)).unwrap_err();
    assert!(matches!(unstated, Error::State(_)), "{unstated}");

    let stated = regions(&lock(&cache));
    lock(&cache).set_regions(stated).unwrap();
    runner.copy(&[units, clone(Vec::new())]).unwrap();

    // A copy from memory that is no cache's, or into the padding unit, is refused whole.
    let foreign = clone(vec![((9, 3, 1), (UNITS, 4, 1))]);
    assert!(runner.copy(&[foreign]).is_err());
    let padding = clone(vec![((UNITS, 3, 1), (UNITS, 0, 1))]);
    assert!(runner.copy(&[padding]).is_err());

    // A batch's end waits for the copies taken with it, also when the step failed.
    let tables = held(&[1, 2]);
    let refused = runner
        .execute(&decode(&[1, 2], &[0.0, 0.0]), &tables)
        .unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");
}

#[test]
fn a_batch_with_no_rows_writes_the_tables_and_runs_the_copies_without_a_forward() {
    use testkit::LONG;

    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config(false)).unwrap(),
    ));
    let stated = regions(&lock(&cache));
    lock(&cache).set_regions(stated).unwrap();

    // The worker of the one rank of group 0, over the runner wired to the rank's cache. Its
    // graphs hold no device, so any forward the batch ran would fail it.
    let group = GroupId(0);
    let sequences = Sequences::new(group, 1, Vec::new());
    let tables = BlockTables::new(group, &[UNITS], &[(UNITS, 1024)]);
    let worker = Worker::spawn(
        None,
        vec![Box::new(wired(&cache))],
        Arc::new(crate::modules::kernels::generation(0)),
        tables,
        Arc::clone(&sequences),
        0,
    )
    .unwrap();
    let map = |id: u64, request: Request, completion: Completion| {
        let mapped = worker
            .map(1, storage::runtime::RequestId(id), request, completion)
            .unwrap();
        assert!(matches!(
            mapped.wait_timeout(LONG),
            Some(Status::Success(_))
        ));
    };

    // Slot 1's owner is given two blocks, and its clone of a cached block into a third is
    // queued.
    let owner = OwnerId(1);
    map(
        1,
        Request::Attach { owner, group },
        Completion::Attached { slot: 1 },
    );
    let allocate = Request::Allocate {
        owner,
        class: 0,
        at: 0,
        count: 2,
        units: 0,
    };
    let allocated = Completion::Allocated {
        runs: vec![(UNITS, 7, 1), (UNITS, 8, 1)],
        evicted: vec![],
    };
    map(2, allocate, allocated);
    let clone = Request::Clone {
        owner,
        class: 0,
        at: 2,
        key: Key([3; 32]),
    };
    let copy = Completion::Copy {
        group,
        keys: vec![Key([3; 32])],
        from: vec![(UNITS, 3, 1)],
        to: vec![(UNITS, 9, 1)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    map(3, clone, copy);

    // The batch takes its number, writes the changes into the slot's pooled row, starts the
    // clone and ends it, and names no call.
    let empty = Batch {
        id: BatchId(1),
        group,
        phase: Phase::Decode,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: BatchShape::decode(0, Variant::DecodeGreedy),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };
    let submission = worker.submit(1, empty).unwrap();
    let Some(Status::Success((output, requests))) = submission.wait_timeout(LONG) else {
        panic!("the batch with no rows is served");
    };

    assert!(output.calls.is_empty());
    let cloned = Request::Finish {
        copy: storage::runtime::RequestId(3),
        ok: true,
        after: vec![(group, 1)],
    };
    assert_eq!(requests, [cloned]);
    assert_eq!(sequences.completed(), 1);
    assert_eq!(
        lock(&cache).host_table(0).unwrap()[..TABLE_WIDTH],
        [7, 8, 0, 0]
    );
}

/// A row's recurrent state is its request's blocks: the batch restores a checkpoint into the live
/// block before the forward, resolved to the two blocks' first units through the tables, and a
/// row reads and writes its live block and keeps a checkpoint in a block its tables hold
/// writable; a batch that names a block the tables do not hold so is refused before anything of
/// it is launched.
#[test]
fn a_state_checkpoint_is_read_and_written_at_the_run_its_position_names() {
    let config = cache_config(true);
    let state_class = config.layout.state_group().unwrap() as u8;
    let cache = Arc::new(Mutex::new(KvCacheMemory::meta(config).unwrap()));
    let mut runner = wired(&cache);

    // Slot 1 holds a checkpoint at position 2 of its state table and its live block; slot 2 its
    // live block and the block of the checkpoint its row keeps, at position 0.
    let live = crate::batch::cache::LIVE;
    let mut tables = held(&[1, 2]);
    allocate(&mut tables, 1, state_class, 2, &[(UNITS, 26, 1)]);
    allocate(&mut tables, 1, state_class, live, &[(UNITS, 27, 1)]);
    allocate(&mut tables, 2, state_class, live, &[(UNITS, 28, 1)]);
    allocate(&mut tables, 2, state_class, 0, &[(UNITS, 29, 1)]);

    // The restore copies slot 1's checkpoint into its live block, and slot 2's row keeps its
    // checkpoint after the page's last token; every block lies in the tables, so the step
    // reaches the replay, which graphs that hold no device refuse.
    let mut batch = prefill(Variant::PrefillWrite);
    batch.columns.rows.calls[0].slot = 1;
    batch.columns.rows.calls[1].slot = 2;
    batch.columns.slots = vec![1, 2];
    batch.columns.commit = commit(&[(1, mode::CACHE, -1), (2, mode::CACHE, -1)]);
    batch.columns.rows.logits_rows = vec![-1, -1];
    batch.columns.checkpoints = vec![0, PAGE as i32];
    batch.columns.state_copies = vec![StateCopy {
        slot: 1,
        position: 2,
    }];
    let reached = runner.execute(&batch, &tables).unwrap_err();
    assert!(matches!(reached, Error::State(_)), "{reached}");
    let copies = wiring::state_copies(&lock(&cache), &batch, &tables).unwrap();
    assert_eq!(copies, [(26, 27)]);

    // A checkpoint at a position without an entry is refused before anything is launched.
    let mut missing = batch.clone();
    missing.columns.state_copies[0].position = 3;
    let message = runner.execute(&missing, &tables).unwrap_err().to_string();
    assert!(
        message.contains("position 3") && message.contains("holds no entry"),
        "{message}"
    );

    // A checkpoint a commit made read-only is written by no row: the batch is refused.
    commit_entry(&mut tables, 2, state_class, 0);
    let message = runner.execute(&batch, &tables).unwrap_err().to_string();
    assert!(message.contains("writable checkpoint"), "{message}");
}

#[test]
fn a_paired_forward_computes_over_the_scratch_pages_the_cache_opened() {
    let mut cache = KvCacheMemory::meta(cache_config(false)).unwrap();
    let tables = held(&[1, SLOTS]);

    // A cache with no scratch pages lends none, and a set of other pages than the runner's
    // config states is refused.
    let mut unlent = over(&cache);
    assert!(unlent.lend_scratch(&cache).is_err());
    assert!(matches!(
        unlent.prepare_shadow_inputs(&decode(&[1, 2], &[0.0, 0.0]), &tables),
        Err(Error::Unsupported(_))
    ));
    let mut other = KvCacheMemory::meta(cache_config(false)).unwrap();
    other.open_scratch(SCRATCH_PAGES + 1, None).unwrap();
    assert!(unlent.lend_scratch(&other).is_err());

    // The set the rows of a batch share.
    cache.open_scratch(SCRATCH_PAGES, None).unwrap();
    let mut runner = over(&cache);
    let bucket = runner
        .prepare_shadow_inputs(&decode(&[1, SLOTS as i32], &[0.0, 0.0]), &tables)
        .unwrap();
    assert_eq!(bucket, Bucket::decode(2, Variant::DecodeGreedy));

    // The forward over the scratch planes makes the serving forward's launches.
    let serving = operators(&runner, &bucket);
    let context = ops::Context::meta(None);
    context.record_launches();
    {
        let _guard = context.enter();
        runner.forward(&bucket).unwrap();
    }
    let paired: Vec<String> = context
        .take_launches()
        .into_iter()
        .map(|(operator, ..)| operator.into_owned())
        .collect();
    assert_eq!(paired, serving);
}

// ---- Speculation --------------------------------------------------------------------------------

use crate::batch::DraftWork;

use crate::runner::causal_lm::output::verification_output;
use crate::runner::causal_lm::speculation::{self, DraftPool};
/// The drafts a verification of the speculating test runner holds at most.
pub(super) const DRAFTS: u32 = 2;

/// The draft pool of the test runner: draft pages of sixteen tokens, each two runs of eight,
/// over sixteen units, in cache group one.
const POOL: DraftPool = DraftPool {
    group: 1,
    span: 2,
    page: 8,
    units: 16,
};

/// The test config with two drafts a verification.
fn speculating_config() -> CausalLmConfig {
    CausalLmConfig {
        drafts: DRAFTS,
        draft_pool: Some(POOL),
        ..config()
    }
}

/// The draft cache of the test drafter: one layer over the pool's runs.
fn draft_cache() -> Blocks {
    let pages = (POOL.span * POOL.units) as usize;
    let plane = || meta((1, pages, POOL.page as usize, HEADS, DIM), DType::BF16);
    let flags = || meta((1, pages, 1, 1, 1), DType::U8);

    Blocks {
        tables: meta((1, 1), DType::U32),
        block_size: POOL.page,
        planes: [plane(), plane()],
        flags: [flags(), flags()],
        scales: None,
        index_keys: None,
        workspace: meta(1 << 16, DType::U8),
    }
}

/// A speculating runner of [`Tiny`] with its drafter, over graphs that hold no device.
pub(super) fn speculating(stateful: bool) -> CausalLmRunner {
    let config = if stateful {
        stated(speculating_config())
    } else {
        speculating_config()
    };
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
    );

    let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);
    let state = stateful.then(|| vec![vec![meta((PAGES, HIDDEN), DType::BF16)]]);

    let mut runner = CausalLmRunner::new(
        Arc::new(Tiny::drafting(stateful)),
        config,
        graphs,
        None,
        vec![group(PAGES, pooled)],
        state,
    )
    .unwrap();
    runner.set_draft_cache(draft_cache()).unwrap();
    runner
}

/// A verification batch of two calls, stated as the scheduler states it, in a decode's shape:
/// slot 2's committed token 5 and the drafts 6 and 7 from position 10, and slot 4's committed
/// token 8 and the draft 9 from position 20. The first call proposes two drafts and the
/// second one, and the first counts its tokens in its penalties.
fn verification(temperature: f32) -> Batch {
    let call = |slot: u32, row: u32| Row {
        slot,
        kind: Phase::Verify,
        cache_group: 0,
        rows: row..row + 1,
    };

    let mut table = commit(&[(2, mode::VERIFY, 0), (4, mode::VERIFY, 1)]);
    table[column::LOGICAL * 2..][..2].copy_from_slice(&[10, 20]);
    table[column::SAMPLING * 2..][..2].copy_from_slice(&[3, 5]);
    table[column::VISIBLE * 2..][..2].copy_from_slice(&[10, 20]);
    table[column::PENALTIES * 2] = 1;

    let columns = Columns {
        rows: Rows {
            calls: vec![call(2, 0), call(4, 1)],
            positions: vec![10, 11, 12, 20, 21],
            cache_positions: vec![10, 11, 12, 20, 21],
            seq_lens: vec![13, 22],
            query_offsets: vec![0, 3, 5],
            logits_rows: vec![0, 1],
        },
        input_ids: vec![5, 6, 7, 8, 9],
        slots: vec![2, 4],
        parameters: [request(temperature), request(temperature)].concat(),
        draws: vec![
            DrawAddress {
                key: 100,
                position: 13,
            },
            DrawAddress {
                key: 101,
                position: 22,
            },
        ],
        commit: table,
        page_size: PAGE,
        max_kv_len: MAX_KV_LEN,
        drafts: vec![
            DraftWork {
                proposals: 2,
                ..DraftWork::default()
            },
            DraftWork {
                proposals: 1,
                ..DraftWork::default()
            },
        ],
        ..Columns::default()
    };

    let variant = if temperature == 0.0 {
        Variant::DecodeGreedy
    } else {
        Variant::DecodeSampled
    };
    batch(BatchShape::prefill(2, 5, variant), columns)
}

/// The layout of the speculating test runner's input tensors, and a block of its bytes that
/// holds something else.
fn speculating_block() -> (Layout, Vec<u8>) {
    let buckets = config().buckets.with_drafts(DRAFTS);
    let layout = Layout::of(buckets.iter(), DRAFTS, (POOL.width(MAX_KV_LEN), HISTORY, 0)).unwrap();
    let block = vec![0xA5_u8; layout.bytes() as usize];

    (layout, block)
}

#[test]
fn a_speculating_runner_states_verification_and_drafter_buckets() {
    let runner = speculating(false);
    let buckets = runner.buckets();

    // The eight prefill buckets, a verification bucket for each decode size and selection,
    // and the drafter's bucket behind each prefill and verification size.
    assert_eq!(buckets.len(), 8 + 4 + 4);
    assert!(buckets.windows(2).all(|pair| pair[0] > pair[1]));
    assert!(!buckets.iter().any(|bucket| bucket.variant.is_decode()));

    // A verification of `rows` rows holds a committed token and two drafts a row.
    for rows in [2, 4] {
        for variant in [Variant::VerifyGreedy, Variant::VerifySampled] {
            let bucket = Bucket::verify(rows, DRAFTS, variant);

            assert_eq!(bucket.tokens, 3 * rows);
            assert!(buckets.contains(&bucket), "{bucket}");
        }
        assert!(buckets.contains(&Bucket::draft(rows, 3 * rows)));
    }
    for tokens in [8, 80] {
        assert!(buckets.contains(&Bucket::draft(4, tokens)));
    }

    // A set that verifies no draft is the set itself.
    let plain = config().buckets;
    assert_eq!(
        plain.with_drafts(0).iter().collect::<Vec<_>>(),
        plain.iter().collect::<Vec<_>>()
    );

    // The kept outputs and the input tensors are functions of the config.
    let config = speculating_config();
    let kept = CausalLmRunner::kept_bytes(&config, &Tiny::drafting(false)).unwrap();
    assert!(kept >= (80 * HIDDEN * 2) as u64);
    assert_eq!(
        CausalLmRunner::kept_bytes(&self::config(), &Tiny::drafting(false)).unwrap(),
        0
    );
    assert!(
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap()
            > CausalLmRunner::input_bytes(&self::config(), &Tiny::new(false)).unwrap()
    );
}

#[test]
fn the_verification_and_drafter_buckets_are_profiled_and_captured() {
    let runner = speculating(false);
    runner.graphs().profile_run(&runner).unwrap();

    let reduce = <ops::reduce::Reduce as ops::Op>::NAME;
    let drafts = DRAFTS as usize;

    for bucket in runner.buckets() {
        let launches = operators(&runner, &bucket);

        match bucket.variant {
            Variant::VerifyGreedy | Variant::VerifySampled => {
                // One forward over every token, one selection, one commit.
                for operator in ["kv_write", "paged_attention", "slot_commit"] {
                    assert_eq!(count(&launches, operator), 1, "{operator} in {bucket}");
                }
                let greedy = usize::from(bucket.variant.greedy());
                assert_eq!(count(&launches, "greedy_sample"), greedy, "{bucket}");
                assert_eq!(count(&launches, "logits_shape"), 1 - greedy, "{bucket}");
                assert_eq!(
                    count(&launches, "sampling_from_logits"),
                    1 - greedy,
                    "{bucket}"
                );

                // The agreed lengths are one reduction over the rows' runs.
                assert_eq!(count(&launches, reduce), 1, "{bucket}");
            }
            Variant::Draft => {
                // The entries and one chained step write and read the draft cache, and each
                // step proposes; the drafter selects nothing through the sampler and commits
                // nothing.
                for operator in ["kv_write", "paged_attention", "argmax"] {
                    assert_eq!(count(&launches, operator), drafts, "{operator} in {bucket}");
                }
                for operator in ["logits_shape", "slot_commit"] {
                    assert_eq!(count(&launches, operator), 0, "{operator} in {bucket}");
                }
            }
            _ => {}
        }
    }

    // A verification's tokens attend as decode rows; the drafter's entries attend as a
    // prompt's rows and its chained steps as decode rows: the program each attention's module
    // compiles is the decode one or the prefill one. A launch entry names its modules' keys after
    // its path and its kernel's identity (`ops::call`).
    let phases = |bucket: &Bucket| -> Vec<bool> {
        let table = runner.graphs().launch_table(bucket).unwrap();

        table
            .iter()
            .filter(|(operator, _, _)| *operator == "paged_attention")
            .map(|(_, entry, _)| {
                entry.split(' ').skip(2).any(|word| {
                    let module = compile::Key::parse(word).unwrap();
                    let request = ops::compute::request(&module).unwrap();
                    matches!(request.source, compile::Source::Triton { kernel, .. }
                        if kernel.contains("decode"))
                })
            })
            .collect()
    };
    assert_eq!(
        phases(&Bucket::verify(4, DRAFTS, Variant::VerifySampled)),
        [true]
    );
    assert_eq!(phases(&Bucket::draft(4, 12)), [false, true]);

    // Every bucket is captured with its profile run's launches.
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
    let mut ascending = runner.buckets();
    ascending.reverse();
    assert_eq!(runner.graphs().buckets(), ascending);

    // The model's one host value is copied by the forwards that run it; the drafter's makes
    // no copy.
    let copies = |bucket: &Bucket| runner.graphs().input_copies(bucket).unwrap().len();
    assert_eq!(copies(&Bucket::verify(2, DRAFTS, Variant::VerifyGreedy)), 1);
    assert_eq!(copies(&Bucket::draft(2, 6)), 0);
}

#[test]
fn a_verification_of_a_model_that_keeps_a_recurrent_state_settles_its_live_block() {
    let index = <ops::index::Index as ops::Op>::NAME;
    let rows = <ops::rows::Rows as ops::Op>::NAME;
    let bucket = Bucket::verify(4, DRAFTS, Variant::VerifyGreedy);

    let plain = speculating(false);
    plain.graphs().profile_run(&plain).unwrap();
    let stateful = speculating(true);
    stateful.graphs().profile_run(&stateful).unwrap();

    // The state is settled by a selection of the frames of each sequence's last accepted
    // token's block, then for the one field a gather of those frames and their placement into
    // the sequence's live block, which a model without a state does not launch.
    let launched = |runner: &CausalLmRunner, operator| count(&operators(runner, &bucket), operator);
    assert_eq!(launched(&stateful, index), launched(&plain, index) + 2);
    assert_eq!(launched(&stateful, rows), launched(&plain, rows) + 1);

    for bucket in stateful.buckets() {
        crate::runner::graphs::tests::warm(&stateful, &bucket).unwrap();
    }
}

#[test]
fn a_verification_batch_is_one_row_per_token_and_one_sequence_per_call() {
    let batch = verification(0.7);
    let bucket = Bucket::verify(4, DRAFTS, Variant::VerifySampled);
    let (layout, mut block) = speculating_block();

    let mapping = mapping(&batch, &held(&[2, 4]));
    speculation::fill_verification(
        &layout,
        SLOTS,
        VOCABULARY as u32,
        &batch.columns,
        &speculation::token_rows(&batch.columns),
        &bucket,
        &mapping,
        &mut block,
    )
    .unwrap();

    let u32s = |column, elements| read::<u32>(&layout, &block, column, elements);
    let i32s = |column, elements| read::<i32>(&layout, &block, column, elements);
    let none = NO_SLOT;

    // ---- Each token is the decode step at its position ----

    assert_eq!(u32s(Column::InputIds, 6), [5, 6, 7, 8, 9, 0]);
    assert_eq!(i32s(Column::Positions, 6), [10, 11, 12, 20, 21, 0]);

    // Each token writes the cache slot its request's entry names at its cache position.
    assert_eq!(
        u32s(Column::SlotMapping, 6),
        [
            written(2, 10),
            written(2, 11),
            written(2, 12),
            written(4, 20),
            written(4, 21),
            none
        ]
    );
    assert_eq!(u32s(Column::SeqLens, 6), [11, 12, 13, 21, 22, 0]);
    assert_eq!(
        u32s(Column::QueryOffsets, 13),
        [0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5]
    );
    assert_eq!(u32s(Column::LogitsRows, 6), [0, 1, 2, 3, 4, 0]);

    // A token reads its request's pages and samples on its request's slot.
    assert_eq!(u32s(Column::Slots, 6), [1, 1, 1, 3, 3, none]);
    assert_eq!(u32s(Column::TableRows, 6), [1, 1, 1, 3, 3, SLOTS]);
    assert_eq!(u32s(Column::CallSlots, 3), [1, 3, SLOTS]);

    // A token draws at the position after it in its request's stream.
    let draws = read::<f32>(&layout, &block, Column::Draws, 6);
    let expected = [
        sampling_uniform(100, 11, 0, 0),
        sampling_uniform(100, 12, 0, 0),
        sampling_uniform(100, 13, 0, 0),
        sampling_uniform(101, 21, 0, 0),
        sampling_uniform(101, 22, 0, 0),
    ];
    assert_eq!(draws[..5], expected);
    assert_eq!(draws[5], 0.0);

    // ---- Each call is one sequence of the recurrent state ----

    assert_eq!(u32s(Column::StateOffsets, 5), [0, 3, 5, 5, 5]);
    assert_eq!(u32s(Column::StateLens, 4), [13, 22, 0, 0]);
    assert_eq!(u32s(Column::StateSlots, 4), [1, 3, none, none]);
    assert_eq!(u32s(Column::Firsts, 4), [0, 3, 0, 0]);

    // ---- The drafts ----

    // A token's sample is compared with the token after it, and its penalties count the
    // drafts before it.
    assert_eq!(u32s(Column::Drafts, 6), [6, 7, none, 9, none, none]);
    assert_eq!(
        u32s(Column::Extras, 12),
        [none, none, 6, none, 6, 7, none, none, 9, none, none, none]
    );

    // A row's window ends at its last token, whose sample no draft follows.
    assert_eq!(
        u32s(Column::Windows, 12),
        [0, 1, 2, 3, 4, 4, none, none, none, none, none, none]
    );
    assert_eq!(
        u32s(Column::DraftTokens, 8),
        [6, 7, 9, none, none, none, none, none]
    );
    assert_eq!(u32s(Column::DraftSteps, 8), [0, 1, 0, 1, 0, 1, 0, 1]);

    // ---- The commit: a row per call, then a count row per draft ----

    let rows = layout.rows();
    let table = i32s(Column::Commit, COMMIT_FIELDS * rows);
    let field = |field: usize, row: usize| table[field * rows + row];

    assert_eq!((field(column::SLOT, 0), field(column::TASK, 0)), (1, 0));
    assert_eq!((field(column::SLOT, 1), field(column::TASK, 1)), (3, 1));
    assert_eq!(field(column::MODE, 1), mode::VERIFY as i32);
    assert_eq!(field(column::VISIBLE, 1), 20);

    // The counts of the bucket's four rows start behind them: two for the first call, which
    // counts its tokens, and one for the second, which does not.
    for (task, slot, counts) in [(4, 1, 1), (5, 1, 1), (6, 3, 0)] {
        assert_eq!(field(column::SLOT, task), slot);
        assert_eq!(field(column::MODE, task), mode::COUNT as i32);
        assert_eq!(field(column::TASK, task), task as i32);
        assert_eq!(field(column::PENALTIES, task), counts);
    }
    for inert in [2, 3, 7, 8, 11] {
        assert_eq!(
            (field(column::SLOT, inert), field(column::TASK, inert)),
            (-1, -1)
        );
    }
}

#[test]
fn the_drafter_s_columns_follow_a_verification_and_a_prompt() {
    let (layout, mut block) = speculating_block();
    let none = NO_SLOT;

    // ---- Behind a verification ----

    // Slot 2 holds the draft pages 0 and 1 in units 3 and 5; slot 4 holds none.
    let batch = verification(0.0);
    let tables = [(0, vec![3, 5], vec![3, 5]), (0, Vec::new(), Vec::new())];
    let bucket = Bucket::draft(4, 12);
    speculation::fill_drafter(
        &layout,
        &POOL,
        VOCABULARY as u32,
        &batch.columns,
        &tables,
        &bucket,
        &mut block,
    )
    .unwrap();

    {
        let u32s = |column, elements| read::<u32>(&layout, &block, column, elements);
        let stride = layout.rows();

        // An entry reads the token its own sampling row chose, and is written while its
        // offset is within the length its verification agreed.
        assert_eq!(u32s(Column::NextRows, 6), [0, 1, 2, 3, 4, none]);
        assert_eq!(u32s(Column::NextIds, 6), [0; 6]);
        assert_eq!(u32s(Column::EntryRows, 6), [0, 0, 0, 1, 1, none]);
        assert_eq!(u32s(Column::EntrySteps, 6), [0, 1, 2, 0, 1, 1]);

        // Position 10 is run 1 of draft page 0, in unit 3: page 16 + 3, offset 2. A slot
        // that holds no draft page writes nothing.
        assert_eq!(
            u32s(Column::DraftSlots, 6),
            [19 * 8 + 2, 19 * 8 + 3, 19 * 8 + 4, none, none, none]
        );
        assert_eq!(u32s(Column::NoSlots, 12), [none; 12]);
        assert_eq!(u32s(Column::TokenCap, 12), [VOCABULARY as u32 - 1; 12]);

        // A drafter row is a call's tokens, and reads the keys up to its last one.
        assert_eq!(u32s(Column::StateOffsets, 5), [0, 3, 5, 5, 5]);
        assert_eq!(u32s(Column::DraftLens, 4), [13, 22, 0, 0]);

        // A row's table names run `c` of the draft page in unit `u` as page `c · 16 + u`,
        // and the padding unit's pages where it holds none.
        assert_eq!(
            u32s(Column::DraftTables, 16),
            [3, 19, 5, 21, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16]
        );

        // The first proposal continues from the entry the agreed length names, from the
        // row's first token on.
        assert_eq!(u32s(Column::LastEntries, 4), [0, 3, 0, 0]);
        assert_eq!(u32s(Column::ProposalRows, 4), [0, 1, none, none]);

        // The chained step evaluates the position after the row's first, moved on the
        // device by the length it agreed.
        let positions = read::<i32>(&layout, &block, Column::ChainPositions, 2 * stride);
        assert_eq!(positions[stride..][..4], [11, 21, 0, 0]);
        let lens = u32s(Column::ChainLens, 2 * stride);
        assert_eq!(lens[stride..][..4], [12, 22, 0, 0]);

        // Positions 11 to 13 of slot 2, then cells that hold no slot.
        let slots = u32s(Column::ChainSlots, 12);
        assert_eq!(
            slots[..6],
            [19 * 8 + 3, 19 * 8 + 4, 19 * 8 + 5, none, none, none]
        );
        assert_eq!(slots[6..], [none; 6]);

        // The first call proposes two drafts, so its chained step writes its slot; the
        // second proposes one and a row the batch does not hold none, and both read a cell
        // that holds no slot.
        let index = u32s(Column::ChainIndex, 2 * stride);
        assert_eq!(index[stride..][..4], [0, 6 + 3, 12 + 3, 18 + 3]);

        assert_eq!(u32s(Column::ChainOffsets, 5), [0, 1, 2, 2, 2]);
        assert_eq!(u32s(Column::LiveRows, 1), [2]);
    }

    // ---- Behind a prompt ----

    // Slot 2's three tokens end its prompt and sample; slot 4's two end none, and its call
    // states the token after them.
    let mut batch = prefill(Variant::PrefillGreedy);
    batch.columns.drafts = vec![
        DraftWork {
            proposals: 2,
            ..DraftWork::default()
        },
        DraftWork {
            lookahead: Some(33),
            ..DraftWork::default()
        },
    ];
    let bucket = Bucket::draft(4, 8);
    speculation::fill_drafter(
        &layout,
        &POOL,
        VOCABULARY as u32,
        &batch.columns,
        &tables,
        &bucket,
        &mut block,
    )
    .unwrap();

    {
        let u32s = |column, elements| read::<u32>(&layout, &block, column, elements);
        let stride = layout.rows();

        // An entry reads the prompt's next token; the last one of a row that samples reads
        // the row's token on the device, and the last one of a row that does not its call's
        // lookahead.
        assert_eq!(u32s(Column::NextIds, 6), [6, 7, 0, 9, 33, 0]);
        assert_eq!(u32s(Column::NextRows, 6), [none, none, 0, none, none, none]);
        assert_eq!(u32s(Column::EntryRows, 6), [none; 6]);
        assert_eq!(u32s(Column::EntrySteps, 6), [0, 0, 0, 0, 0, 1]);
        assert_eq!(u32s(Column::DraftSlots, 3), [3 * 8, 3 * 8 + 1, 3 * 8 + 2]);

        // A prompt's proposals continue from its last entry, which the batch states.
        assert_eq!(u32s(Column::LastEntries, 4), [2, 4, 0, 0]);
        assert_eq!(u32s(Column::ProposalRows, 4), [none; 4]);
        assert_eq!(u32s(Column::DraftLens, 4), [3, 2, 0, 0]);

        let positions = read::<i32>(&layout, &block, Column::ChainPositions, 2 * stride);
        assert_eq!(positions[stride..][..4], [3, 2, 0, 0]);
        let index = u32s(Column::ChainIndex, 2 * stride);
        assert_eq!(index[stride..][..4], [0, 6 + 3, 12 + 3, 18 + 3]);
    }

    // A row whose last token's successor nobody states has no entry there.
    batch.columns.drafts.clear();
    speculation::fill_drafter(
        &layout,
        &POOL,
        VOCABULARY as u32,
        &batch.columns,
        &tables,
        &bucket,
        &mut block,
    )
    .unwrap();

    assert_eq!(
        read::<u32>(&layout, &block, Column::EntrySteps, 6),
        [0, 0, 0, 0, 1, 1]
    );
    assert_eq!(read::<u32>(&layout, &block, Column::LastEntries, 2), [2, 3]);
}

#[test]
fn a_verification_agrees_the_drafts_its_samples_equal_up_to_the_first_that_differs() {
    let cpu = Device::Cpu;
    let none = NO_SLOT;

    // Four verifications, packed: three drafts of which two agree; two drafts that both
    // agree; two drafts of which the first differs; and a committed token alone.
    let chosen = [7_u32, 8, 4, 5, 7, 8, 3, 1, 8, 3, 5];
    let drafts = [7_u32, 8, 9, none, 7, 8, none, 7, 8, none, none];
    let windows = [0_u32, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 10, 10];
    let firsts = [0_u32, 4, 7, 10];

    let (agreed, last) = speculation::accept(
        &Tensor::from_slice(&chosen, 11, &cpu).unwrap(),
        &Tensor::from_slice(&drafts, 11, &cpu).unwrap(),
        &Tensor::from_slice(&windows, (4, 4), &cpu).unwrap(),
        &Tensor::from_slice(&firsts, 4, &cpu).unwrap(),
    )
    .unwrap();

    // A verification commits its agreed drafts and the sample after them: three, three, one
    // and one tokens.
    assert_eq!(agreed.to_vec1::<u32>().unwrap(), [2, 2, 0, 0]);
    assert_eq!(last.to_vec1::<u32>().unwrap(), [2, 6, 7, 10]);

    // A row the batch does not hold agrees nothing.
    let (agreed, last) = speculation::accept(
        &Tensor::from_slice(&[0_u32, 0], 2, &cpu).unwrap(),
        &Tensor::from_slice(&[none, none], 2, &cpu).unwrap(),
        &Tensor::from_slice(&[none; 4], (2, 2), &cpu).unwrap(),
        &Tensor::from_slice(&[0_u32, 0], 2, &cpu).unwrap(),
    )
    .unwrap();
    assert_eq!(agreed.to_vec1::<u32>().unwrap(), [0, 0]);
    assert_eq!(last.to_vec1::<u32>().unwrap(), [0, 0]);
}

#[test]
fn a_verification_s_call_reports_its_accepted_prefix_and_its_proposals() {
    let batch = verification(0.0);
    let bucket = Bucket::verify(4, DRAFTS, Variant::VerifyGreedy);

    // The tokens sampled after each of the batch's five tokens, their scores, each call's
    // positions after the commit, and the agreed lengths: both of the first call's drafts,
    // and none of the second's one.
    let mut tokens = vec![6_u32, 7, 40, 30, 31];
    tokens.resize(12, 0);
    let mut logprobs = vec![-0.1_f32, -0.2, -0.3, -0.4, -0.5];
    logprobs.resize(12, 0.0);

    let outputs = |tokens: &[u32]| {
        vec![
            tensor(tokens, 12),
            tensor(&logprobs, 12),
            tensor(&[1_i32; 12], 12),
            tensor(&[13_i32, 21, 0, 0], 4),
            tensor(&[6_i32, 6, 0, 0], 4),
            tensor(&[2_u32, 0, 0, 0], 4),
        ]
    };
    let completion = |tokens: &[u32]| {
        verification_output(
            &batch.columns,
            &bucket,
            VOCABULARY as u32,
            0,
            &outputs(tokens),
        )
        .unwrap()
    };
    let mut calls = completion(&tokens);

    // The first call commits its two drafts and the sample after them; the second its
    // first sample alone, as a decode at its position would.
    assert_eq!(calls[0].tokens, [6, 7, 40]);
    assert_eq!(calls[0].token_logprobs.len(), 3);
    assert_eq!(calls[0].token_logprobs[2], [entry(40, -0.3, 1)]);
    assert_eq!(
        (calls[0].cache_computed_len, calls[0].cache_visible_len),
        (13, 6)
    );
    assert_eq!(calls[1].tokens, [30]);
    assert_eq!(calls[1].token_logprobs, [vec![entry(30, -0.4, 1)]]);
    assert_eq!(calls[1].cache_computed_len, 21);

    // Each chained step proposes for every row. A call takes as many as it asked for, up
    // to the first that is no token.
    let proposals = [
        tensor(&[50_u32, 60, 0, 0], 4),
        tensor(&[51_u32, 61, 0, 0], 4),
    ];
    speculation::propose(&batch, VOCABULARY as u32, &proposals, &mut calls).unwrap();
    assert_eq!(calls[0].draft_token_ids, [50, 51]);
    assert_eq!(calls[1].draft_token_ids, [60]);

    let ended = [
        tensor(&[VOCABULARY as u32, 60, 0, 0], 4),
        tensor(&[51_u32, 61, 0, 0], 4),
    ];
    let mut calls = completion(&tokens);
    speculation::propose(&batch, VOCABULARY as u32, &ended, &mut calls).unwrap();
    assert!(calls[0].draft_token_ids.is_empty());

    // A call one of whose samples is no token fails alone and proposes nothing.
    tokens[1] = VOCABULARY as u32;
    let mut calls = completion(&tokens);
    speculation::propose(&batch, VOCABULARY as u32, &proposals, &mut calls).unwrap();
    assert_eq!(calls[0].status, CallStatus::Error);
    assert_eq!(calls[0].error_code, Some(ErrorCode::NumericalFault));
    assert!(calls[0].tokens.is_empty() && calls[0].draft_token_ids.is_empty());
    assert_eq!(calls[1].tokens, [30]);

    // A prompt's call proposes from the row its last entry is in: the first samples the
    // token after its prompt, and the second states no token after its own.
    let prompt = prefill(Variant::PrefillGreedy);
    let mut prompt = Batch {
        columns: Columns {
            drafts: vec![
                DraftWork {
                    proposals: 1,
                    ..DraftWork::default()
                };
                2
            ],
            ..prompt.columns.clone()
        },
        ..prompt
    };
    prompt.columns.rows.query_offsets = vec![0, 3, 4];
    prompt.columns.rows.positions.truncate(4);
    prompt.columns.rows.cache_positions.truncate(4);
    prompt.columns.input_ids.truncate(4);

    let mut calls = vec![performed(vec![11], 0, 0, 0), performed(Vec::new(), 0, 0, 0)];
    speculation::propose(&prompt, VOCABULARY as u32, &proposals, &mut calls).unwrap();
    assert_eq!(calls[0].draft_token_ids, [50]);
    assert!(calls[1].draft_token_ids.is_empty());
}

#[test]
fn a_speculating_runner_serves_a_verification_from_its_verification_bucket() {
    let mut runner = speculating(false);
    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }

    // A batch in a decode's shape whose calls verify takes the verification bucket of its
    // selection, the smallest that holds its calls.
    let tables = held(&[1, 2, 3, 4]);
    let bucket = runner.prepare_inputs(&verification(0.0), &tables).unwrap();
    assert_eq!(bucket, Bucket::verify(2, DRAFTS, Variant::VerifyGreedy));
    let bucket = runner.prepare_inputs(&verification(0.7), &tables).unwrap();
    assert_eq!(bucket, Bucket::verify(2, DRAFTS, Variant::VerifySampled));

    // A decode is a verification of no draft.
    let mut decoded = decode(&[1, 2, 3], &[0.0; 3]);
    decoded.columns.input_ids = vec![4, 5, 6];
    let bucket = runner.prepare_inputs(&decoded, &tables).unwrap();
    assert_eq!(bucket, Bucket::verify(4, DRAFTS, Variant::VerifyGreedy));

    // A prompt is served from its prefill bucket.
    let bucket = runner
        .prepare_inputs(&prefill(Variant::PrefillGreedy), &tables)
        .unwrap();
    assert_eq!(bucket, Bucket::prefill(4, 8, Variant::PrefillGreedy));

    // More drafts than the deployment verifies, and prompt rows beside verifications.
    let mut long = verification(0.0);
    long.columns.rows.calls.truncate(1);
    long.columns.rows.seq_lens = vec![15];
    long.columns.rows.query_offsets = vec![0, 5];
    long.columns.rows.logits_rows.truncate(1);
    long.columns.slots.truncate(1);
    long.columns.parameters.truncate(PARAMETER_COLUMNS as usize);
    long.columns.draws.truncate(1);
    long.columns.commit = commit(&[(2, mode::VERIFY, 0)]);
    long.columns.drafts.truncate(1);
    long.requests.truncate(1);
    let message = runner
        .prepare_inputs(&long, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("carries 4 drafts"), "{message}");

    let mut mixed = verification(0.0);
    mixed.columns.rows.calls[1].kind = Phase::Prefill;
    let message = runner
        .prepare_inputs(&mixed, &tables)
        .unwrap_err()
        .to_string();
    assert!(message.contains("mixes prompt rows"), "{message}");

    // A verification is paired over its requests' own blocks, before the step that serves it:
    // its columns are the step's, with a commit table that commits nothing.
    let bucket = runner
        .prepare_shadow_inputs(&verification(0.0), &tables)
        .unwrap();
    assert!(crate::runner::causal_lm::verifies(bucket.variant));
    assert!(runner.verification.get());
    let rows = runner.layout.rows();
    let table = read::<i32>(
        &runner.layout,
        &runner.inputs,
        Column::Commit,
        COMMIT_FIELDS * rows,
    );
    assert!(
        table[column::SLOT * rows..][..rows]
            .iter()
            .all(|slot| *slot == -1)
    );
    assert!(
        table[column::TASK * rows..][..rows]
            .iter()
            .all(|task| *task == -1)
    );

    // Graphs that hold no device replay nothing: the step is refused at its replay, after
    // both graphs' columns were padded.
    let refused = runner.execute(&verification(0.0), &tables).unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");
}

#[test]
fn speculation_is_refused_where_the_runner_does_not_serve_it() {
    // A config that states drafts for a model that loaded no drafter, or without the draft
    // pool of its cache.
    let build = |model: Tiny, config: CausalLmConfig| {
        let graphs = Graphs::meta(
            Arc::new(crate::modules::kernels::generation(0)),
            CausalLmRunner::input_bytes(&config, &model)?,
        );
        let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);

        CausalLmRunner::new(
            Arc::new(model),
            config,
            graphs,
            None,
            vec![group(PAGES, pooled)],
            None,
        )
    };
    let refused = build(Tiny::new(false), speculating_config()).err().unwrap();
    assert!(
        refused.to_string().contains("loaded no drafter"),
        "{refused}"
    );

    let unpooled = CausalLmConfig {
        draft_pool: None,
        ..speculating_config()
    };
    assert!(matches!(
        build(Tiny::drafting(false), unpooled),
        Err(Error::Invalid(_))
    ));

    // A runner whose config states no drafts is lent no draft cache.
    assert!(runner(false).set_draft_cache(draft_cache()).is_err());

    // Experts split across ranks.
    let groups = host_groups(2);
    let (inbox, _outbox) = crossbeam_channel::unbounded();
    let refused = speculating(false)
        .join_union(member(&groups[0], 0, deliver(inbox)))
        .unwrap_err();
    assert!(matches!(refused, Error::Unsupported(_)), "{refused}");

    // A refill of the draft cache of a model that keeps a recurrent state.
    let refused = speculating(true)
        .prepare_inputs(&refill(), &held(&[2, 4]))
        .unwrap_err();
    assert!(matches!(refused, Error::Unsupported(_)), "{refused}");
}

/// A prompt batch that refills slot 2's draft cache from its first position.
fn refill() -> Batch {
    let mut refill = prefill(Variant::PrefillWrite);
    refill.columns.rows.logits_rows = vec![-1, -1];
    refill.columns.commit = commit(&[(2, mode::CACHE, -1), (4, mode::CACHE, -1)]);
    refill.columns.checkpoints = vec![0, 0];
    refill.columns.drafts = vec![
        DraftWork {
            refill: Some(0),
            lookahead: Some(9),
            ..DraftWork::default()
        },
        DraftWork::default(),
    ];
    refill
}

#[test]
fn a_draft_page_is_read_as_runs_of_the_pool_s_pages() {
    // Draft pages of 512 tokens in eight runs of 64, in a pool of 100 units.
    let pool = DraftPool {
        group: 1,
        span: 8,
        page: 64,
        units: 100,
    };
    assert_eq!(pool.width(2048), 32);

    // A table from draft page 2 that holds unit 7 there and none for page 3.
    let units = [7, 0];

    // Position 1100 is draft page 2, run 1, offset 12: run 1 of unit 7 is page 107.
    assert_eq!(pool.slot(2, &units, 1100), 107 * 64 + 12);

    // Page 3 holds no unit, and neither does a page before the table's first: nothing is
    // written there.
    assert_eq!(pool.slot(2, &units, 1600), NO_SLOT);
    assert_eq!(pool.slot(2, &units, 10), NO_SLOT);

    // A row names each run of a draft page it holds, and the padding unit's elsewhere.
    let mut row = Vec::new();
    pool.row(2, &units, 18, &mut row);
    assert_eq!(row[16..18], [7, 100 + 7]);
    assert_eq!(row[..2], [0, 100]);

    // A slot's draft pages are its entries of the draft group's class: those from its first
    // on, a page between two entries holding none, and the drafter writes only the writable
    // ones.
    let mut tables = held(&[]);
    attach(&mut tables, 2);
    let class = pool.group as u8;
    allocate(&mut tables, 2, class, 2, &[(UNITS, 7, 1)]);
    allocate(&mut tables, 2, class, 4, &[(UNITS, 9, 1)]);
    assert_eq!(
        pool.table(&tables, 2).unwrap(),
        (2, vec![7, 0, 9], vec![7, 0, 9])
    );
    assert_eq!(pool.table(&tables, 3).unwrap(), (0, Vec::new(), Vec::new()));

    commit_entry(&mut tables, 2, class, 2);
    let (first, read, writable) = pool.table(&tables, 2).unwrap();
    assert_eq!((first, &read[..]), (2, &[7, 0, 9][..]));
    assert_eq!(writable, [0, 0, 9]);
    assert_eq!(pool.slot(first, &writable, 1100), NO_SLOT);
    assert_eq!(pool.slot(first, &read, 1100), 107 * 64 + 12);
}

#[test]
fn a_speculating_runner_is_built_over_the_rank_s_draft_group_and_state_blocks() {
    let (heads, dim) = (HEADS as u32, DIM as u32);
    let dtype = proto::request::PrefixCacheDtype::BFloat16;
    let layout = CacheLayout::hybrid(PAGE, 1, heads, dim, dtype, &state_shape())
        .and_then(|layout| layout.with_draft(1, heads, dim))
        .unwrap();
    let cache_config = KvCacheConfig {
        layout: Arc::new(layout),
        ..cache_config(true)
    };

    let cache = Arc::new(Mutex::new(
        KvCacheMemory::meta(cache_config.clone()).unwrap(),
    ));
    let pool = DraftPool::of(&cache_config.layout, cache_config.units).unwrap();
    assert_eq!(pool.units, PAGES as u32);
    assert_eq!(Some(pool.group as usize), cache_config.layout.draft_group());

    let config = CausalLmConfig {
        drafts: DRAFTS,
        draft_pool: Some(pool),
        ..config_over(&cache_config.layout)
    };
    let over = |config: CausalLmConfig| {
        let graphs = Graphs::meta(
            Arc::new(crate::modules::kernels::generation(0)),
            CausalLmRunner::input_bytes(&config, &Tiny::new(false))?,
        );
        let model = Tiny {
            drafter: Some(TinyDrafter::new()),
            ..Tiny::new(true)
        };

        CausalLmRunner::over(Arc::new(model), config, graphs, None, &lock(&cache))
    };

    // The runner is lent the draft group's planes and the state's views of the pool, and
    // captures its verification and drafter buckets over them.
    let mut runner = over(config.clone()).unwrap();
    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
    assert_eq!(runner.graphs().buckets().len(), 16);

    // A config that states another draft pool than the cache's verifies nothing.
    let moved = CausalLmConfig {
        draft_pool: Some(DraftPool {
            units: pool.units + 1,
            ..pool
        }),
        ..config
    };
    assert!(over(moved).is_err());

    // The drafter's rows read their slots' entries of the draft group's class: a batch whose
    // slot holds a draft page and its state blocks (its live block and a block for each token
    // the verification evaluates) reaches the replay with its drafter's table stated.
    let mut tables = held(&[2, 4]);
    let state = cache_config.layout.state_group().unwrap() as u8;
    let live = crate::batch::cache::LIVE;
    let blocks =
        |first: u32| -> Vec<Run> { (first..first + 4).map(|unit| (UNITS, unit, 1)).collect() };
    allocate(&mut tables, 2, state, live, &blocks(1));
    allocate(&mut tables, 4, state, live, &blocks(5));
    allocate(&mut tables, 2, pool.group as u8, 0, &[(UNITS, 30, 1)]);
    let refused = runner.execute(&verification(0.0), &tables).unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");

    // A slot without its live block is refused before anything is launched.
    let refused = runner
        .execute(&verification(0.0), &held(&[2, 4]))
        .unwrap_err();
    assert!(refused.to_string().contains("live block"), "{refused}");
}

// ---- Token ids and verify slots ----------------------------------------------------------------

/// The test model with layers that read token ids, and its drafter when `drafting`.
fn reading(drafting: bool) -> Tiny {
    let model = if drafting {
        Tiny::drafting(false)
    } else {
        Tiny::new(false)
    };

    Tiny {
        reads: true,
        ..model
    }
}

/// A CPU column of `values`.
fn u32_column(values: &[u32]) -> Tensor {
    Tensor::from_slice(values, values.len(), &Device::Cpu).unwrap()
}

/// A context table of the runner's request slots and the padding row, all zero but the rows
/// `started` names: request slot `s` started with the context `[a, b]`, as `Slots::start`
/// writes `NewSlot::context`.
fn context_table(started: &[(u32, [u32; 2])]) -> Vec<[u32; 2]> {
    let mut rows = vec![[0, 0]; SLOTS as usize + 1];
    for (slot, context) in started {
        rows[(*slot - 1) as usize] = *context;
    }
    rows
}

/// The rows of a `[rows, 2]` U32 tensor.
fn pairs(table: &Tensor) -> Vec<[u32; 2]> {
    table
        .to_vec2::<u32>()
        .unwrap()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect()
}

/// The rows of `table` that `slots`, each a row of it, gather, as a forward's contexts:
/// `[slots, 2]` U32.
fn gather(table: &[[u32; 2]], slots: &Tensor) -> Tensor {
    let flat: Vec<u32> = table.iter().flatten().copied().collect();
    let table = Tensor::from_slice(&flat, (table.len(), 2), &Device::Cpu).unwrap();

    table.index_select(slots, 0).unwrap()
}

/// Writes `next`, `[rows, 2]`, into the rows of `table` that `slots`, `[rows]`, name, as the
/// forward's scatter does: a row on no slot writes nothing.
fn scatter(table: &mut [[u32; 2]], slots: &Tensor, next: &Tensor) {
    let slots = slots.to_vec1::<u32>().unwrap();
    for (slot, pair) in slots.into_iter().zip(pairs(next)) {
        if slot != NO_SLOT {
            table[slot as usize] = pair;
        }
    }
}

/// A forward of `batch` in `bucket` over the context table `table`, on the host, through the
/// columns the runner pads it with (`columns`, token ids): returns the context each row is lent
/// (`nn::TokenBatch::token_history`), and leaves in `table` what each row's slot continues
/// from. A decode's token is the one its slot's commit left, which the batch states as well.
fn advance(table: &mut [[u32; 2]], batch: &Batch, bucket: &Bucket) -> Vec<[u32; 2]> {
    let (layout, block) = filled(batch, bucket, &[], None);
    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let column = |column, elements| u32_column(&read::<u32>(&layout, &block, column, elements));

    let contexts = gather(table, &column(Column::SlotRows, rows));
    let index = column(Column::NextContext, 2 * rows)
        .reshape((rows, 2))
        .unwrap();
    let next =
        crate::runner::causal_lm::history_ids(&contexts, &column(Column::InputIds, tokens), &index)
            .unwrap();

    scatter(table, &column(Column::Slots, rows), &next);
    pairs(&contexts)
}

/// A prompt chunk of `ids` on slot 2, at cache positions from `start`: one call of one row.
fn prompt(ids: &[i32], start: i32) -> Batch {
    let positions: Vec<i32> = (start..start + ids.len() as i32).collect();
    let mut batch = chunk(&positions);

    batch.columns.input_ids = ids.to_vec();
    batch
}

#[test]
fn a_model_that_reads_token_ids_is_lent_them_by_every_forward() {
    // The model refuses a forward that withholds the token ids it reads, and one that lends
    // them to a model that reads none: every bucket, the drafter's among them, is profiled and
    // captured.
    for drafting in [false, true] {
        let config = if drafting {
            speculating_config()
        } else {
            config()
        };
        let graphs = Graphs::meta(
            Arc::new(crate::modules::kernels::generation(0)),
            CausalLmRunner::input_bytes(&config, &reading(drafting)).unwrap(),
        );
        let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);

        let mut runner = CausalLmRunner::new(
            Arc::new(reading(drafting)),
            config,
            graphs,
            None,
            vec![group(PAGES, pooled)],
            None,
        )
        .unwrap();
        if drafting {
            runner.set_draft_cache(draft_cache()).unwrap();
        }

        runner.graphs().profile_run(&runner).unwrap();
        for bucket in runner.buckets() {
            crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
        }
    }

    // The slots keep two ids each, and the padding row's, for such a model alone.
    let plain = CausalLmRunner::slot_bytes(&config(), &Tiny::new(false)).unwrap();
    let read = CausalLmRunner::slot_bytes(&config(), &reading(false)).unwrap();
    assert!(read >= plain + 2 * 4 * (u64::from(SLOTS) + 1));
}

/// A slot continues from as many ids as its model reads: a row's last ones, led by its
/// context's later ids when it holds fewer.
#[test]
fn a_slot_continues_from_as_many_ids_as_its_model_reads() {
    const WIDTH: usize = 3;
    let layout = Layout::of(config().buckets.iter(), 0, (0, WIDTH as u32, 0)).unwrap();
    let bucket = Bucket::prefill(4, 8, Variant::PrefillWrite);

    // Slot 2's context is 1 2 3 before each chunk.
    for (ids, expected) in [(vec![7], [2, 3, 7]), (vec![7, 8, 9, 10], [8, 9, 10])] {
        let batch = prompt(&ids, 4);
        let mut block = vec![0xA5_u8; layout.bytes() as usize];
        columns::fill(
            &layout,
            SLOTS,
            VOCABULARY as u32,
            &batch.columns,
            &bucket,
            &[],
            None,
            &mut block,
        )
        .unwrap();

        let rows = bucket.rows as usize;
        let column = |column, elements| u32_column(&read::<u32>(&layout, &block, column, elements));
        let contexts =
            Tensor::from_slice(&[1_u32, 2, 3].repeat(rows), (rows, WIDTH), &Device::Cpu).unwrap();
        let index = column(Column::NextContext, WIDTH * rows)
            .reshape((rows, WIDTH))
            .unwrap();
        let next = crate::runner::causal_lm::history_ids(
            &contexts,
            &column(Column::InputIds, bucket.tokens as usize),
            &index,
        )
        .unwrap();

        assert_eq!(next.to_vec2::<u32>().unwrap()[0], expected, "{ids:?}");
    }
}

#[test]
fn a_slot_s_context_follows_its_request_across_its_prompt_chunks_and_decodes() {
    // Slot 2's request has no token before its prompt, which its start fills with the model's
    // fill id; slot 4's started elsewhere.
    let mut table = context_table(&[(2, [63, 63]), (4, [21, 22])]);
    let bucket = Bucket::prefill(4, 8, Variant::PrefillWrite);

    // Its first chunk, 5 6 7, reads the request's context, and the slot continues from the
    // chunk's last two ids.
    let lent = advance(&mut table, &prompt(&[5, 6, 7], 0), &bucket);
    assert_eq!(lent[0], [63, 63]);
    assert_eq!(table[1], [6, 7]);

    // The second chunk, 8 alone, reads the two ids before it across the chunk boundary, and
    // the slot continues from its context's later id and its token.
    let lent = advance(&mut table, &prompt(&[8], 3), &bucket);
    assert_eq!(lent[0], [6, 7]);
    assert_eq!(table[1], [7, 8]);

    // A decode of 9 continues the same way. A padding row reads the padding row, and writes
    // nothing: every other slot and the padding row keep what they held.
    let mut step = decode(&[2], &[0.0]);
    step.columns.input_ids = vec![9];
    let lent = advance(&mut table, &step, &Bucket::decode(2, Variant::DecodeGreedy));
    assert_eq!(lent, [[7, 8], [0, 0]]);

    let mut expected = vec![[0, 0]; SLOTS as usize + 1];
    expected[1] = [8, 9];
    expected[3] = [21, 22];
    assert_eq!(table, expected);
}

#[test]
fn a_verification_continues_each_slot_from_the_token_its_acceptance_ends_on() {
    // Slot 2 verifies 6 and 7 after its committed token 5, its request's tokens before 5
    // being 3 4; slot 4 verifies 9 after 8, its tokens before being 1 2.
    let batch = verification(0.0);
    let bucket = Bucket::verify(4, DRAFTS, Variant::VerifyGreedy);
    let (layout, mut block) = speculating_block();
    speculation::fill_verification(
        &layout,
        SLOTS,
        VOCABULARY as u32,
        &batch.columns,
        &speculation::token_rows(&batch.columns),
        &bucket,
        &[],
        &mut block,
    )
    .unwrap();

    let (rows, tokens) = (bucket.rows as usize, bucket.tokens as usize);
    let column = |column, elements| u32_column(&read::<u32>(&layout, &block, column, elements));
    let mut table = context_table(&[(2, [3, 4]), (4, [1, 2])]);

    // Each token is a row of its own, which reads the two ids before it in its request.
    let ids = column(Column::InputIds, tokens);
    let gathered = gather(&table, &column(Column::SlotRows, tokens));
    let index = column(Column::TokenContext, 2 * tokens)
        .reshape((tokens, 2))
        .unwrap();
    let before = crate::runner::causal_lm::history_ids(&gathered, &ids, &index).unwrap();

    let mut expected = vec![[3, 4], [4, 5], [5, 6], [1, 2], [2, 8]];
    expected.resize(tokens, [0, 0]);
    assert_eq!(pairs(&before), expected);

    // Slot 2's samples agree with its first draft and not its second, and slot 4's with
    // none: each slot continues after the token its acceptance ends on, 6 and 8.
    let mut chosen = vec![6_u32, 40, 41, 30, 31];
    chosen.resize(tokens, 0);
    let (agreed, last) = speculation::accept(
        &u32_column(&chosen),
        &column(Column::Drafts, tokens),
        &column(Column::Windows, rows * (DRAFTS as usize + 1))
            .reshape((rows, DRAFTS as usize + 1))
            .unwrap(),
        &column(Column::Firsts, rows),
    )
    .unwrap();
    assert_eq!(agreed.to_vec1::<u32>().unwrap()[..2], [1, 0]);

    let next = speculation::continued(&before, &ids, &last).unwrap();
    scatter(&mut table, &column(Column::StateSlots, rows), &next);

    let mut expected = vec![[0, 0]; SLOTS as usize + 1];
    expected[1] = [5, 6];
    expected[3] = [2, 8];
    assert_eq!(table, expected);
}
