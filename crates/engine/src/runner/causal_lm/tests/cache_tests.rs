use super::*;

#[test]
fn a_runner_is_built_over_its_model_s_cache_and_state() {
    let build = |stateful: bool, table: Tensor, state: bool| {
        let config = if state { stated(config()) } else { config() };
        let graphs = Graphs::meta(
            Arc::new(crate::modules::kernels::generation(0)),
            CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
        );
        let state = state.then(|| vec![vec![meta((PAGES, HIDDEN), DType::BF16)]]);

        CausalLmRunner::new(
            Arc::new(Tiny::new(stateful)),
            config,
            graphs,
            None,
            vec![group(PAGES, table)],
            state,
        )
    };
    let pooled = || meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);

    assert!(build(false, pooled(), false).is_ok());
    assert!(build(true, pooled(), true).is_ok());

    // A pooled table without the padding row, and a state the model does not keep or is not
    // lent.
    let unpadded = meta((SLOTS as usize, TABLE_WIDTH), DType::U32);
    assert!(build(false, unpadded, false).is_err());
    assert!(build(false, pooled(), true).is_err());
    assert!(build(true, pooled(), false).is_err());

    // Views lent without the state's class and frames, and views of another element type or
    // narrower than a state of the field.
    let views = |dims: (usize, usize), dtype| Some(vec![vec![meta(dims, dtype)]]);
    let lend = |config: CausalLmConfig, state: Option<StateViews>| {
        let graphs = Graphs::meta(
            Arc::new(crate::modules::kernels::generation(0)),
            CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
        );
        CausalLmRunner::new(
            Arc::new(Tiny::new(true)),
            config,
            graphs,
            None,
            vec![group(PAGES, pooled())],
            state,
        )
    };
    assert!(lend(config(), views((PAGES, HIDDEN), DType::BF16)).is_err());
    assert!(lend(stated(config()), views((PAGES, HIDDEN), DType::F32)).is_err());
    assert!(lend(stated(config()), views((1, HIDDEN - 1), DType::BF16)).is_err());

    // Graphs made for fewer bytes than the input tensors take.
    let config = config();
    let short = Graphs::meta(Arc::new(crate::modules::kernels::generation(0)), 256);
    let pooled = group(PAGES, pooled());
    assert!(
        CausalLmRunner::new(
            Arc::new(Tiny::new(false)),
            config,
            short,
            None,
            vec![pooled],
            None
        )
        .is_err()
    );
}

#[test]
fn a_model_that_keeps_a_recurrent_state_is_lent_it_by_every_forward() {
    let runner = runner(true);

    // The model's forward refuses a batch without its state rows.
    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
}

/// An idle step (a capture's, a rehearsal's or a warm-up's forward) names no state block, even
/// over an input block a serving step filled: its forward reads and writes no request's state.
#[test]
fn an_idle_step_names_no_state_block() {
    for (runner, bucket) in [
        (runner(true), Bucket::decode(2, Variant::DecodeGreedy)),
        (
            speculating(true),
            Bucket::verify(2, DRAFTS, Variant::VerifyGreedy),
        ),
    ] {
        let mut block = vec![0_u8; runner.layout.bytes() as usize];
        runner.idle_inputs(&bucket, &mut block).unwrap();

        let u32s = |column, elements| read::<u32>(&runner.layout, &block, column, elements);
        let frames = runner.config.state_frames as usize;
        assert_eq!(u32s(Column::StateBlocks, 2), [NO_SLOT; 2]);
        assert_eq!(u32s(Column::CheckpointBlocks, 2), [NO_SLOT; 2]);
        assert_eq!(
            u32s(Column::StateFrames, 2 * frames),
            vec![NO_SLOT; 2 * frames]
        );
        if bucket.variant == Variant::VerifyGreedy {
            let tokens = bucket.tokens as usize;
            assert_eq!(u32s(Column::TokenBlocks, tokens), vec![NO_SLOT; tokens]);
        }
    }
}

// ---- Page work ----------------------------------------------------------------------------------

/// `batch` with one recurrent-state restore of slot 1's checkpoint at position 0: page work
/// of the cache's.
pub(super) fn with_page_work(mut batch: Batch) -> Batch {
    batch.columns.state_copies = vec![StateCopy {
        slot: 1,
        position: 0,
    }];
    batch
}

/// Which part of a batch's page work `work` is, as a test records it.
pub(super) fn part(work: &PageWork<'_>) -> &'static str {
    match work {
        PageWork::Tables(_) => "tables",
        PageWork::Copies(_) => "copies",
        PageWork::BeforeReplay(..) => "before replay",
        PageWork::Ended => "ended",
        PageWork::BeforeShadow(..) => "before shadow",
        PageWork::Holds(..) => "holds",
    }
}

#[test]
fn a_batch_s_page_work_is_issued_through_the_hook_around_the_replay() {
    let mut runner = captured();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let tables = held(&[1, 2]);

    let seen = Arc::clone(&calls);
    runner.set_page_work(Box::new(move |work| {
        seen.lock().unwrap().push(part(&work));
        Ok(())
    }));

    // A refused batch issues nothing; the copies taken for it end all the same.
    let mut refused = decode(&[1, 2], &[0.0, 0.0]);
    refused.columns.page_size = 2 * PAGE;
    assert!(runner.execute(&refused, &tables).is_err());
    assert_eq!(*calls.lock().unwrap(), ["ended"]);
    calls.lock().unwrap().clear();

    // The work that precedes the forward is issued once the inputs are prepared and before
    // the replay, which graphs that hold no device refuse; nothing follows a replay that was
    // not issued, but the end.
    let batch = with_page_work(decode(&[1, 2], &[0.0, 0.0]));
    let refused = runner.execute(&batch, &tables).unwrap_err();
    assert!(matches!(refused, Error::State(_)), "{refused}");
    assert_eq!(*calls.lock().unwrap(), ["before replay", "ended"]);
    calls.lock().unwrap().clear();

    // The table's changes and the copies reach the hook as the worker hands them.
    runner.write_tables(&[]).unwrap();
    runner.copy(&[]).unwrap();
    assert_eq!(*calls.lock().unwrap(), ["tables", "copies"]);
}

#[test]
fn a_hook_s_refusal_fails_the_batch_before_its_replay() {
    let mut runner = captured();
    runner.set_page_work(Box::new(|work| match work {
        PageWork::BeforeReplay(..) => Err(Error::Resource("the cache holds no page for the batch")),
        _ => Ok(()),
    }));

    let batch = with_page_work(decode(&[1, 2], &[0.0, 0.0]));
    assert!(matches!(
        runner.execute(&batch, &held(&[1, 2])),
        Err(Error::Resource(_))
    ));
}

#[test]
fn a_runner_with_no_hook_refuses_the_page_work_it_is_given() {
    let mut runner = captured();
    let mut tables = held(&[1, 2]);

    let batch = with_page_work(decode(&[1, 2], &[0.0, 0.0]));
    let message = runner.execute(&batch, &tables).unwrap_err().to_string();
    assert!(message.contains("state copies"), "{message}");

    // Changes of the device block table and copies with runs reach nothing that writes them.
    assert!(runner.write_tables(&tables.take_changes()).is_err());
    let copy = BlockCopy {
        request: storage::runtime::RequestId(3),
        runs: vec![((UNITS, 1, 1), (UNITS, 2, 1))],
        encodings: None,
    };
    assert!(matches!(runner.copy(&[copy]), Err(Error::Unsupported(_))));
}

#[test]
fn a_slot_the_runner_does_not_hold_is_not_started() {
    let mut runner = captured();
    let tables = held(&[1, 2]);
    let new = |slot: u32| NewSlot {
        slot,
        context: vec![0, 0],
        ..NewSlot::default()
    };

    let mut batch = decode(&[1, 2], &[0.0, 0.0]);
    batch.new_slots = vec![new(SLOTS + 1)];
    let message = runner.execute(&batch, &tables).unwrap_err().to_string();
    assert!(message.contains("request slot 7"), "{message}");

    // A new slot of a decode batch starts from its own row of the batch.
    let mut batch = decode(&[1, 2], &[0.0, 0.0]);
    batch.new_slots = vec![new(4)];
    let message = runner.execute(&batch, &tables).unwrap_err().to_string();
    assert!(message.contains("no row in its decode batch"), "{message}");
}

// ---- Paired forwards ----------------------------------------------------------------------------

#[test]
fn the_scratch_page_set_holds_the_largest_bucket_s_tokens_and_a_page_a_row() {
    // The buckets of a deployment of 128 running requests with prefill chunks of 16384 tokens,
    // over pages of 64 tokens: 256 pages of the chunk's tokens and 128 more, one per row.
    let buckets = Buckets::causal_lm(&[1, 2, 4, 8, 16, 32, 64, 128], &[512, 8192, 16384], true);
    assert_eq!(CausalLmRunner::scratch_pages(&buckets, 64, 0), 256 + 128);

    // A partial page of tokens takes a whole one: the tests' eighty tokens of pages of sixteen
    // are five pages, with the four rows' four.
    assert_eq!(
        CausalLmRunner::scratch_pages(&config().buckets, PAGE, 0),
        SCRATCH_PAGES
    );

    // A model that keeps a recurrent state in blocks of three units advances each of the 128
    // rows' states in a block of the set's own.
    assert_eq!(
        CausalLmRunner::scratch_pages(&buckets, 64, 3),
        256 + 128 + 128 * 3
    );
}

#[test]
fn the_scratch_set_hands_its_pages_to_the_rows_in_order() {
    // A decode at position 20, a chunk of three tokens from position 30, a row of nothing, and
    // a row of four keys whose first token writes position 16 and whose second writes nothing.
    let rows = Rows {
        calls: Vec::new(),
        positions: vec![20, 30, 31, 32, 16, 17],
        cache_positions: vec![20, 30, 31, 32, 16, -1],
        seq_lens: vec![21, 33, 0, 4],
        query_offsets: vec![0, 1, 4, 4, 6],
        logits_rows: vec![0, 3, -1, 5],
    };

    // Each row takes the pages of what it reads or writes, the next row from where it ended.
    let spans = columns::scratch_spans(&rows, PAGE).unwrap();
    assert_eq!(spans, [0..2, 2..5, 5..5, 5..7]);

    // A token writes its position's page among its row's: the decode page 1 of its two, the
    // chunk pages 1, 1 and 2 of its three (set pages 3, 3 and 4), the last row page 1 of its
    // two (set page 6), and the unwritten token nothing.
    let mapping =
        columns::scratch_slot_mapping(&rows.cache_positions, &rows.query_offsets, &spans, PAGE)
            .unwrap();
    assert_eq!(
        mapping,
        [
            PAGE + 4,
            3 * PAGE + 14,
            3 * PAGE + 15,
            4 * PAGE,
            6 * PAGE,
            NO_SLOT
        ]
    );

    // A position past its row's pages, a page size of zero, and lengths of other rows than
    // the offsets', are refused; so is a negative length.
    assert!(matches!(
        columns::scratch_slot_mapping(&[32], &[0, 1], std::slice::from_ref(&(0..2)), PAGE),
        Err(Error::Invariant(_))
    ));
    assert!(columns::scratch_spans(&rows, 0).is_err());
    let mut unmatched = rows.clone();
    unmatched.seq_lens.pop();
    assert!(matches!(
        columns::scratch_spans(&unmatched, PAGE),
        Err(Error::Invariant(_))
    ));
    let mut negative = rows;
    negative.seq_lens[2] = -1;
    assert!(matches!(
        columns::scratch_spans(&negative, PAGE),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn a_paired_forward_writes_its_rows_scratch_pages_and_commits_nothing() {
    let batch = prefill(Variant::PrefillOutput);
    let bucket = Bucket::prefill(4, 8, Variant::PrefillOutput);

    // Slot 2's three tokens take page 0 of the set and slot 4's two take page 1.
    let rows = &batch.columns.rows;
    let spans = columns::scratch_spans(rows, PAGE).unwrap();
    assert_eq!(spans, [0..1, 1..2]);
    let scratch =
        columns::scratch_column(&rows.cache_positions, &rows.query_offsets, 8, &spans, PAGE)
            .unwrap();

    // The tokens at cache positions 0, 1 and 2 of the first row write page 0, those at 0 and
    // 1 of the second page 1, and the tokens the batch does not hold write nothing.
    assert_eq!(
        scratch,
        [0, 1, 2, PAGE, PAGE + 1, NO_SLOT, NO_SLOT, NO_SLOT]
    );

    let (layout, block) = filled(&batch, &bucket, &scratch, Some(&spans));
    assert_eq!(
        read::<u32>(&layout, &block, Column::SlotMapping, 8),
        scratch
    );

    // Each row gathers the row of the set's table that begins at its first page, a row past
    // the batch's row zero; each reads its slot's state.
    assert_eq!(
        read::<u32>(&layout, &block, Column::TableRows, 4),
        [0, 1, 0, 0]
    );
    assert_eq!(
        read::<u32>(&layout, &block, Column::SlotRows, 4),
        [1, 3, SLOTS, SLOTS]
    );

    let table = read::<i32>(&layout, &block, Column::Commit, COMMIT_FIELDS * 4);
    assert_eq!(table[column::SLOT * 4..][..4], [-1; 4]);
    assert_eq!(table[column::TASK * 4..][..4], [-1; 4]);
}

/// The scratch set's page table a runner of [`config`] over [`group`]s is lent: a row for every
/// page of the set, as wide as the pooled table, which is narrower than the set.
pub(super) fn scratch_table() -> Tensor {
    meta((SCRATCH_PAGES as usize, TABLE_WIDTH), DType::U32)
}

#[test]
fn a_paired_forward_is_prepared_over_a_scratch_set_the_cache_lends() {
    let mut runner = captured();
    let batch = decode(&[1, 2], &[0.0, 0.0]);
    let tables = held(&[1, 2]);

    // No scratch set was lent.
    assert!(matches!(
        runner.prepare_shadow_inputs(&batch, &tables),
        Err(Error::Unsupported(_))
    ));

    // A set of other pages than the config's, then the config's.
    let other = meta((SCRATCH_PAGES as usize - 1, TABLE_WIDTH), DType::U32);
    assert!(runner.set_scratch(vec![group(8, other)], None).is_err());
    runner
        .set_scratch(vec![group(SCRATCH_PAGES as usize, scratch_table())], None)
        .unwrap();

    let bucket = runner.prepare_shadow_inputs(&batch, &tables).unwrap();
    assert_eq!(bucket, Bucket::decode(2, Variant::DecodeGreedy));

    // The forward over the scratch set makes the launches of the serving forward.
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

/// Generation `number` after `serving` (or the first, without one) holding `kernel` as every
/// module the launch entries `keys` name.
pub(super) fn holding(
    serving: Option<&Generation>,
    number: u64,
    keys: &std::collections::BTreeSet<(std::borrow::Cow<'static, str>, String)>,
    kernel: &Arc<ops::Image>,
) -> Arc<Generation> {
    let modules = crate::runner::graphs::tests::modules(keys, None, kernel);
    let generation = serving.map_or_else(
        || crate::modules::kernels::generation(number),
        |serving| serving.next(number),
    );
    Arc::new(generation.with_modules(modules))
}

#[test]
fn a_shadow_batch_of_a_generation_that_changes_no_function_issues_no_page_work() {
    use testkit::LONG;

    // The rank's cache with the runner's scratch page set, and the generation the runner
    // serves, which holds a kernel for every key it launches.
    let mut cache = KvCacheMemory::meta(cache_config(false)).unwrap();
    cache.open_scratch(SCRATCH_PAGES, None).unwrap();
    let cache = Arc::new(Mutex::new(cache));
    let keys = over(&lock(&cache)).graphs().keys();
    let serving = holding(None, 1, &keys, &unlaunched_kernel());

    // The runner over the cache, each part of a batch's page work recorded before the cache
    // issues it.
    let mut runner = CausalLmRunner::over(
        Arc::new(Tiny::new(false)),
        config(),
        Graphs::meta(
            Arc::clone(&serving),
            CausalLmRunner::input_bytes(&config(), &Tiny::new(false)).unwrap(),
        ),
        None,
        &lock(&cache),
    )
    .unwrap();
    let issued = Arc::new(Mutex::new(Vec::new()));
    let mut cache_work = wiring::page_work(Arc::clone(&cache), None);
    let seen = Arc::clone(&issued);
    runner.set_page_work(Box::new(move |work| {
        seen.lock().unwrap().push(part(&work));
        cache_work(work)
    }));

    let group = GroupId(0);
    let sequences = Sequences::new(group, 1, Vec::new());
    let worker = Worker::spawn(
        None,
        vec![Box::new(runner)],
        Arc::clone(&serving),
        held(&[1, 2, 3]),
        Arc::clone(&sequences),
        0,
    )
    .unwrap();
    let ended = |submission: crate::error::Result<crate::worker::completion::Submission>| {
        submission.unwrap().wait_timeout(LONG)
    };
    assert!(matches!(ended(worker.warm_up()), Some(Status::Success(_))));

    // Generation 2 loads the attention's modules again, and changes no function.
    let attention: std::collections::BTreeSet<_> = keys
        .iter()
        .filter(|(operator, _)| *operator == "paged_attention")
        .cloned()
        .collect();
    let next = holding(Some(&serving), 2, &attention, &unlaunched_kernel());
    assert!(matches!(
        ended(worker.prepare(next, None)),
        Some(Status::Success(_))
    ));

    // A shadow batch of it compares nothing: it ends without a paired forward, issues no page
    // work and leaves nothing uncompared.
    let mut long = decode(&[1, 2, 3], &[0.0, 0.0, 0.0]);
    long.kernels = 2;
    long.columns.rows.positions = vec![63; 3];
    long.columns.rows.cache_positions = vec![63; 3];
    long.columns.rows.seq_lens = vec![MAX_KV_LEN as i32; 3];
    assert!(matches!(
        ended(worker.shadow(1, long.clone())),
        Some(Status::Success(_))
    ));
    assert!(worker.uncompared().is_empty());
    assert!(!issued.lock().unwrap().contains(&"before shadow"));

    // The batch itself is served as every batch is: its page work is issued around the
    // replay, which graphs with no device refuse.
    long.kernels = 1;
    issued.lock().unwrap().clear();
    let served = ended(worker.submit(2, long.clone()));
    let Some(Status::Failed(refused)) = served else {
        panic!("graphs with no device replay nothing: {served:?}");
    };
    assert!(refused.to_string().contains("no device"), "{refused}");
    let work = std::mem::take(&mut *issued.lock().unwrap());
    assert_eq!(work[..2], ["before replay", "ended"], "{work:?}");
    worker.close().unwrap();
}

/// A prompt of a model that keeps a recurrent state is paired over the scratch set: each row
/// reads its state from its request's live block and advances it in a block of the set after the
/// pages of the rows' contexts, and keeps no checkpoint, so no block a serving request reads is
/// written.
#[test]
fn a_prompt_of_a_model_that_keeps_a_recurrent_state_advances_a_block_of_the_scratch_set() {
    let config = cache_config(true);
    let class = config.layout.state_group().unwrap() as u8;
    let mut cache = KvCacheMemory::meta(config).unwrap();
    let pages = config_over(cache.layout()).scratch_pages;
    cache.open_scratch(pages, None).unwrap();
    let mut runner = over(&cache);

    // Slots 2 and 4 hold their live blocks at units 26 and 27.
    let live = crate::batch::cache::LIVE;
    let mut tables = held(&[2, 4]);
    allocate(&mut tables, 2, class, live, &[(UNITS, 26, 1)]);
    allocate(&mut tables, 4, class, live, &[(UNITS, 27, 1)]);

    let batch = prefill(Variant::PrefillOutput);
    let bucket = runner.prepare_shadow_inputs(&batch, &tables).unwrap();
    assert_eq!(bucket, Bucket::prefill(4, 8, Variant::PrefillOutput));

    // The two rows' contexts take the set's pages 0 and 1, and their states the blocks at
    // pages 2 and 3; the bucket's padding rows name none.
    let (layout, block) = (&runner.layout, &runner.inputs);
    assert_eq!(
        read::<u32>(layout, block, Column::StateBlocks, 4),
        [2, 3, NO_SLOT, NO_SLOT]
    );
    assert_eq!(
        read::<u32>(layout, block, Column::LiveFrames, 4),
        [26, 27, NO_SLOT, NO_SLOT]
    );
    assert_eq!(
        read::<u32>(layout, block, Column::CheckpointBlocks, 4),
        [NO_SLOT; 4]
    );

    // The forward copies each row's live state into its block, then makes the serving
    // forward's launches.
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
    assert!(paired.ends_with(&serving), "{paired:?}");
    assert!(paired.len() > serving.len(), "{paired:?}");
}

// ---- The completion -----------------------------------------------------------------------------

/// The CPU tensor of `values` in `shape`.
pub(super) fn tensor<T: WithDType>(values: &[T], shape: impl Into<tensor::Shape>) -> Tensor {
    Tensor::from_slice(values, shape.into(), &Device::Cpu).unwrap()
}

/// The outputs of a greedy forward of two rows that reports two candidates a row: the tokens
/// `tokens`, then their scores, the calls' positions and the rows' candidates.
pub(super) fn greedy_outputs(tokens: [u32; 2]) -> Vec<Tensor> {
    vec![
        tensor(&tokens, 2),
        tensor(&[-0.5_f32, -2.0], 2),
        tensor(&[2_i32, 9], 2),
        tensor(&[41_i32, 71], 2),
        tensor(&[5_i32, 8], 2),
        tensor(&[-0.25_f32, -0.5, -0.75, -1.0], (2, 2)),
        tensor(&[7_u32, 11, 3, 4], (2, 2)),
    ]
}

pub(super) fn entry(token_id: u32, logprob: f32, rank: u32) -> TokenLogprob {
    TokenLogprob {
        token_id,
        logprob,
        rank,
    }
}

#[test]
fn a_call_s_tokens_carry_their_rows_scores_and_its_slot_s_positions() {
    let batch = decode(&[3, 1], &[0.0, 0.0]);
    let bucket = Bucket::decode(2, Variant::DecodeGreedy);

    let output = completion(&batch, &bucket, 64, 2, &greedy_outputs([11, 22])).unwrap();

    // The outputs respond to the batch's requests in its order.
    let mut first = performed(vec![11], 5, 41, 5);
    // The token itself, then its row's candidates, the largest first.
    first.token_logprobs = vec![vec![
        entry(11, -0.5, 2),
        entry(7, -0.25, 1),
        entry(11, -0.5, 2),
    ]];
    assert_eq!(output[0], first);

    assert_eq!(output[1].tokens, [22]);
    assert_eq!(
        (output[1].step_index, output[1].cache_computed_len),
        (8, 71)
    );
    assert_eq!(
        output[1].token_logprobs,
        [vec![
            entry(22, -2.0, 9),
            entry(3, -0.75, 1),
            entry(4, -1.0, 2)
        ]]
    );
}

#[test]
fn a_row_that_samples_nothing_gives_its_call_no_token() {
    // The second call ends no prompt: the forward chose a token for its row all the same.
    let batch = prefill(Variant::PrefillGreedy);
    let bucket = Bucket::prefill(4, 8, Variant::PrefillGreedy);

    let wide = |values: [u32; 2]| [values[0], values[1], 0, 0];
    let outputs = vec![
        tensor(&wide([11, 22]), 4),
        tensor(&[-0.5_f32, -2.0, 0.0, 0.0], 4),
        tensor(&[1_i32, 1, 0, 0], 4),
        tensor(&[3_i32, 2, 0, 0], 4),
        tensor(&[1_i32, 0, 0, 0], 4),
    ];
    let output = completion(&batch, &bucket, 64, 0, &outputs).unwrap();

    assert_eq!(output.len(), 2);
    assert_eq!(output[0].tokens, [11]);
    assert_eq!(output[0].token_logprobs, [vec![entry(11, -0.5, 1)]]);
    assert_eq!(output[1], performed(Vec::new(), 0, 2, 0));
}

#[test]
fn a_call_of_several_rows_reports_one_state_and_its_rows_tokens_in_order() {
    // One call owns both rows, on one slot.
    let mut batch = decode(&[2, 2], &[0.0, 0.0]);
    batch.columns.rows.calls = vec![Row {
        slot: 2,
        kind: Phase::Decode,
        cache_group: 0,
        rows: 0..2,
    }];
    batch.requests = vec![RequestId(9)];
    let bucket = Bucket::decode(2, Variant::DecodeGreedy);

    let output = completion(&batch, &bucket, 64, 2, &greedy_outputs([11, 22])).unwrap();

    assert_eq!(output.len(), 1);
    assert_eq!(output[0].tokens, [11, 22]);
    assert_eq!(output[0].token_logprobs.len(), 2);
    assert_eq!(
        (output[0].step_index, output[0].cache_computed_len),
        (5, 41)
    );

    // A call that runs on no slot reports no state.
    batch.columns.slots = vec![-1, -1];
    let output = completion(&batch, &bucket, 64, 2, &greedy_outputs([11, 22])).unwrap();
    assert_eq!((output[0].step_index, output[0].cache_computed_len), (0, 0));
}

#[test]
fn a_row_that_could_not_be_sampled_fails_its_call_alone() {
    let bucket = Bucket::decode(2, Variant::DecodeGreedy);

    // A greedy row with no numeric logit chose the vocabulary's width.
    let batch = decode(&[3, 1], &[0.0, 0.0]);
    let output = completion(&batch, &bucket, 64, 2, &greedy_outputs([64, 22])).unwrap();

    assert_eq!(output[0].status, CallStatus::Error);
    assert_eq!(output[0].error_code, Some(ErrorCode::NumericalFault));
    assert!(output[0].tokens.is_empty() && output[0].token_logprobs.is_empty());
    assert_eq!(output[1].status, CallStatus::Ok);
    assert_eq!(output[1].tokens, [22]);
    let responded = BatchOutput {
        calls: output,
        ..BatchOutput::default()
    };
    responded.check(&batch).unwrap();

    // A drawn row whose candidates formed no distribution states it by its flag.
    let batch = decode(&[3, 1], &[0.7, 0.7]);
    let bucket = Bucket::decode(2, Variant::DecodeSampled);
    let mut outputs = greedy_outputs([11, 0]);
    outputs.push(tensor(&[1_i32, 0], 2));

    let output = completion(&batch, &bucket, 64, 2, &outputs).unwrap();
    assert_eq!(output[0].tokens, [11]);
    assert_eq!(output[1].status, CallStatus::Error);
}

#[test]
fn a_scoring_bucket_reports_each_named_target_to_the_call_that_holds_its_token() {
    let mut batch = prefill(Variant::PrefillScored);
    batch.columns.targets = vec![6, 7, -1, 9, -1];
    let bucket = Bucket::prefill(4, 8, Variant::PrefillScored);

    // The row outputs, the rows' validity, then the scores of the bucket's eight tokens.
    let prompt_logprobs: Vec<f32> = (0..8).map(|token| -(token as f32)).collect();
    let outputs = vec![
        tensor(&[11_u32, 22, 0, 0], 4),
        tensor(&[-0.5_f32; 4], 4),
        tensor(&[1_i32; 4], 4),
        tensor(&[3_i32, 2, 0, 0], 4),
        tensor(&[1_i32, 0, 0, 0], 4),
        tensor(&[1_i32; 4], 4),
        tensor(&prompt_logprobs, 8),
        tensor(&[4_i32; 8], 8),
    ];
    let output = completion(&batch, &bucket, 64, 0, &outputs).unwrap();

    // The first call holds tokens 0..3, of which two name a target; the second holds 3..5.
    assert_eq!(
        output[0].prompt_logprobs,
        [vec![entry(6, 0.0, 4)], vec![entry(7, -1.0, 4)]]
    );
    assert_eq!(output[1].prompt_logprobs, [vec![entry(9, -3.0, 4)]]);
    assert_eq!(output[0].tokens, [11]);
}

#[test]
fn outputs_that_are_not_the_bucket_s_are_refused() {
    let batch = decode(&[3, 1], &[0.0, 0.0]);
    let bucket = Bucket::decode(2, Variant::DecodeGreedy);

    // Fewer outputs than the variant states: the candidates are missing.
    let mut outputs = greedy_outputs([11, 22]);
    outputs.truncate(5);
    assert!(matches!(
        completion(&batch, &bucket, 64, 2, &outputs),
        Err(Error::Invariant(_))
    ));

    // A row whose logits the batch asked for and no call owns.
    let mut orphan = decode(&[3, 1], &[0.0, 0.0]);
    orphan.columns.rows.calls.pop();
    orphan.requests.pop();
    assert!(matches!(
        completion(&orphan, &bucket, 64, 2, &greedy_outputs([11, 22])),
        Err(Error::Invariant(_))
    ));
}

#[test]
fn the_runner_serves_the_phases_of_its_config() {
    let runner = runner(false);

    assert_eq!(runner.phases(), [Phase::Prefill, Phase::Decode]);
}

// ---- Expert unions ------------------------------------------------------------------------------

/// The most rows a member of the tested union sends in a step: the largest bucket's tokens.
const UNION_ROWS: u32 = 80;

/// The rows per rank of the tested union's middle capture class, the deployment's default, which
/// the union's capacity is too small to capture.
const BESIDE: u32 = proto::config::DEFAULT_BESIDE_ROWS.get();

/// The host groups of a union of `size` members of this process, in member order.
pub(super) fn host_groups(size: usize) -> Vec<Arc<HostGroup>> {
    HostGroup::local(size)
        .unwrap()
        .into_iter()
        .map(Arc::new)
        .collect()
}

/// Member `rank` of a union of two over `group`, whose join batches go to `join`.
pub(super) fn member(group: &Arc<HostGroup>, rank: u32, join: JoinHook) -> Member {
    let shape = TransportShape {
        ranks: 2,
        rank,
        experts: 8,
        hidden: HIDDEN as u32,
        intermediate: 32,
        max_tokens: UNION_ROWS,
        top: 2,
        dtype: DType::BF16,
        device: 0,
        multiprocessors: 148,
        attention_ranks: 0,
    };

    Member::new(Arc::clone(group), shape, Mode::Dispatch, join, BESIDE).unwrap()
}

/// A join hook that hands each join batch to the worker reading `inbox`.
pub(super) fn deliver(inbox: crossbeam_channel::Sender<Batch>) -> JoinHook {
    Arc::new(move |batch| {
        inbox
            .send(batch)
            .map_err(|_| Error::State("the member's worker is gone"))
    })
}

/// A runner of a model that routes experts, as `member` of a union, with every bucket
/// captured.
fn union_runner(member: Member) -> CausalLmRunner {
    let config = config();
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
    );
    let model = Tiny {
        routed: true,
        ..Tiny::new(false)
    };
    let pooled = meta((SLOTS as usize + 1, TABLE_WIDTH), DType::U32);

    let mut runner = CausalLmRunner::new(
        Arc::new(model),
        config,
        graphs,
        None,
        vec![group(PAGES, pooled)],
        None,
    )
    .unwrap();
    runner.join_union(member).unwrap();

    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
    runner
}

#[test]
fn a_union_member_captures_each_bucket_at_the_capacities_its_steps_meet() {
    let stated = config().buckets;
    let classes = experts::classes(&stated, UNION_ROWS, BESIDE);

    // Every bucket and the join at the whole capacity; the buckets a step of a quarter of it
    // holds, at the class of their own tokens or of the largest decode.
    let whole = |bucket: Bucket| classes.contains(&bucket.at_capacity(UNION_ROWS));
    assert!(stated.iter().all(|bucket| whole(*bucket)));
    assert!(whole(Bucket::expert_join()));

    let decode = Bucket::decode(2, Variant::DecodeGreedy);
    let short = Bucket::prefill(4, 8, Variant::PrefillOutput);
    let long = Bucket::prefill(4, 80, Variant::PrefillOutput);
    assert!(classes.contains(&decode.at_capacity(4)));
    assert!(classes.contains(&Bucket::expert_join().at_capacity(4)));
    assert!(classes.contains(&short.at_capacity(8)));
    assert_eq!(
        classes
            .iter()
            .filter(|bucket| bucket.at_capacity(0) == long)
            .count(),
        1
    );
    assert_eq!(classes.iter().len(), 2 * 4 + 2 * 4 + 4 + 2);
}

#[test]
fn the_members_of_a_step_agree_on_the_most_tokens_any_of_them_sends() {
    let groups = host_groups(2);
    let (to_first, first_inbox) = crossbeam_channel::unbounded();
    let (to_second, second_inbox) = crossbeam_channel::unbounded();
    let mut first = member(&groups[0], 0, deliver(to_second));
    let mut second = member(&groups[1], 1, deliver(to_first));
    let (group, phase) = (GroupId(0), Phase::Decode);
    let step = Batch {
        id: BatchId(0),
        group,
        phase,
        kernels: 1,
        schedule: 1,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: crate::batch::Shape::decode(1, Variant::DecodeGreedy),
        requests: Vec::new(),
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    };

    // The first member has a batch of three tokens and the second none: its worker takes
    // the join batch, and both leave the step at the first member's tokens.
    std::thread::scope(|scope| {
        let idle = scope.spawn(|| {
            let join = second_inbox.recv().unwrap();
            assert_eq!(join.shape.variant, Variant::ExpertJoin);
            assert_eq!((join.group, join.phase), (group, phase));
            assert!(join.requests.is_empty());

            second.join(&join).unwrap()
        });

        assert_eq!(first.enter(3, &step).unwrap(), 3);
        assert_eq!(idle.join().unwrap(), Some(3));
    });

    // Both members have a batch: the step holds the larger, and the join each asked of the
    // other finds its step closed.
    std::thread::scope(|scope| {
        let other = scope.spawn(|| second.enter(9, &step).unwrap());

        assert_eq!(first.enter(5, &step).unwrap(), 9);
        assert_eq!(other.join().unwrap(), 9);
    });
    let late = first_inbox.recv().unwrap();
    assert_eq!(first.join(&late).unwrap(), None);
    let late = second_inbox.recv().unwrap();
    assert_eq!(second.join(&late).unwrap(), None);

    // A member enters with tokens of its own, no more than the transport holds, and joins no
    // step past the union's next.
    assert!(matches!(first.enter(0, &step), Err(Error::Invalid(_))));
    assert!(matches!(
        first.enter(UNION_ROWS + 1, &step),
        Err(Error::Invalid(_))
    ));
    let mut ahead = late;
    ahead.id = BatchId(7);
    assert!(matches!(second.join(&ahead), Err(Error::Invariant(_))));
}

#[test]
fn a_member_with_no_batch_is_driven_into_the_step_by_a_join_batch() {
    let groups = host_groups(2);
    let (to_first, _first_inbox) = crossbeam_channel::unbounded();
    let (to_second, second_inbox) = crossbeam_channel::unbounded();
    let mut first = union_runner(member(&groups[0], 0, deliver(to_second)));
    let mut second = union_runner(member(&groups[1], 1, deliver(to_first)));

    // Each bucket at each of its classes and the join at its two, largest first.
    let buckets = first.buckets();
    assert_eq!(buckets.len(), 22);
    assert_eq!(first.graphs().buckets().len(), 22);
    assert!(buckets.contains(&Bucket::expert_join().at_capacity(4)));

    // The join computes the expert layers alone: no output, and no input tensor is read.
    let join = Bucket::expert_join().at_capacity(UNION_ROWS);
    let context = ops::Context::meta(None);
    {
        let _guard = context.enter();
        assert!(first.forward(&join).unwrap().is_empty());
    }
    assert!(first.forward(&Bucket::expert_join()).is_err());

    // The first member's batch blocks in the agreement until the second member's worker
    // takes the join batch. Both then reach the replay of a captured class, which graphs
    // that hold no device refuse.
    let tables = held(&[1, 2, 3]);
    std::thread::scope(|scope| {
        let idle = scope.spawn(|| {
            let join = second_inbox.recv().unwrap();
            second.execute(&join, &held(&[]))
        });

        let served = first.execute(&decode(&[1, 2, 3], &[0.0; 3]), &tables);
        assert!(matches!(served, Err(Error::State(_))), "{served:?}");

        let joined = idle.join().unwrap();
        assert!(matches!(joined, Err(Error::State(_))), "{joined:?}");
    });

    // A member computes no paired forward: its exchange launches wait for the others'.
    assert!(matches!(
        first.prepare_shadow_inputs(&decode(&[1, 2], &[0.0, 0.0]), &tables),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn a_union_is_joined_by_a_runner_whose_model_routes_experts() {
    let groups = host_groups(1);
    let hook: JoinHook = Arc::new(|_| Ok(()));
    let shape = TransportShape {
        ranks: 1,
        rank: 0,
        experts: 8,
        hidden: HIDDEN as u32,
        intermediate: 32,
        max_tokens: UNION_ROWS,
        top: 2,
        dtype: DType::BF16,
        device: 0,
        multiprocessors: 148,
        attention_ranks: 0,
    };

    // The model splits no experts.
    let mut runner = runner(false);
    let alone = Member::new(
        Arc::clone(&groups[0]),
        shape,
        Mode::Dispatch,
        Arc::clone(&hook),
        BESIDE,
    );
    assert!(runner.join_union(alone.unwrap()).is_err());

    // A join batch reaches a runner outside a union.
    let mut join = decode(&[1], &[0.0]);
    join.shape = BatchShape::decode(1, Variant::ExpertJoin);
    assert!(matches!(
        runner.execute(&join, &held(&[1])),
        Err(Error::Invalid(_))
    ));

    // A member that is not the group's.
    let other = TransportShape {
        rank: 1,
        ranks: 2,
        ..shape
    };
    assert!(Member::new(Arc::clone(&groups[0]), other, Mode::Dispatch, hook, BESIDE).is_err());
}

// ---- The runner over the rank's cache and state -------------------------------------------------

/// The recurrent state the stateful test model keeps.
pub(super) fn state_shape() -> Vec<Vec<StateField>> {
    vec![
        vec![StateField {
            name: "state",
            dtype: DType::BF16,
            dims: vec![HIDDEN],
        }];
        1
    ]
}

/// The rank's cache of the test model: one attention layer of the model's heads over
/// [`PAGES`] units, a row of [`TABLE_WIDTH`] pages per request slot, and for a model that
/// keeps a recurrent state its state blocks among the same units.
pub(super) fn cache_config(stateful: bool) -> KvCacheConfig {
    let (heads, dim) = (HEADS as u32, DIM as u32);
    let dtype = proto::request::PrefixCacheDtype::BFloat16;
    let layout = if stateful {
        CacheLayout::hybrid(PAGE, 1, heads, dim, dtype, &state_shape())
    } else {
        CacheLayout::dense(PAGE, 1, heads, dim, dtype).validated()
    };

    KvCacheConfig {
        layout: Arc::new(layout.unwrap()),
        units: PAGES as u32,
        slots: SLOTS,
        width: TABLE_WIDTH as u32,
        segments: None,
        workspace_bytes: 1 << 16,
    }
}

/// The runner config of [`config`] over a cache of `layout`: the class, the frames and the units
/// of its state group, for a layout that keeps one, and a scratch set with a state block for
/// each row of the largest bucket.
pub(super) fn config_over(layout: &CacheLayout) -> CausalLmConfig {
    let frames = layout.state_frames();
    let units = layout.state_units();
    CausalLmConfig {
        scratch_pages: CausalLmRunner::scratch_pages(&config().buckets, PAGE, units),
        state_class: layout.state_group().map(|group| group as u8),
        state_frames: frames,
        state_units: units,
        ..config()
    }
}

/// A runner over `cache`, of a model that keeps a recurrent state when the cache lays one out,
/// with every bucket profiled and captured.
pub(super) fn over(cache: &KvCacheMemory) -> CausalLmRunner {
    let config = config_over(cache.layout());
    let graphs = Graphs::meta(
        Arc::new(crate::modules::kernels::generation(0)),
        CausalLmRunner::input_bytes(&config, &Tiny::new(false)).unwrap(),
    );
    let model = Arc::new(Tiny::new(cache.layout().state_group().is_some()));

    let runner = CausalLmRunner::over(model, config, graphs, None, cache).unwrap();
    runner.graphs().profile_run(&runner).unwrap();
    for bucket in runner.buckets() {
        crate::runner::graphs::tests::warm(&runner, &bucket).unwrap();
    }
    runner
}

/// The worker of one rank over a runner of [`Tiny`] over `cache`, serving generation 1, which
/// holds a kernel for every key the runner launches, with every bucket captured.
pub(super) fn serving_worker(cache: &Arc<Mutex<KvCacheMemory>>) -> (Worker, Arc<Generation>) {
    use testkit::LONG;

    let keys = over(&lock(cache)).graphs().keys();
    let serving = holding(None, 1, &keys, &unlaunched_kernel());
    let mut runner = CausalLmRunner::over(
        Arc::new(Tiny::new(false)),
        config(),
        Graphs::meta(
            Arc::clone(&serving),
            CausalLmRunner::input_bytes(&config(), &Tiny::new(false)).unwrap(),
        ),
        None,
        &lock(cache),
    )
    .unwrap();
    runner.set_page_work(wiring::page_work(Arc::clone(cache), None));

    let sequences = Sequences::new(GroupId(0), 1, Vec::new());
    let worker = Worker::spawn(
        None,
        vec![Box::new(runner)],
        Arc::clone(&serving),
        held(&[1, 2, 3]),
        sequences,
        0,
    )
    .unwrap();
    let warmed = worker.warm_up().unwrap().wait_timeout(LONG);
    assert!(matches!(warmed, Some(Status::Success(_))), "{warmed:?}");
    (worker, serving)
}

/// The buckets the worker's runner serves from, and the candidates of its shape's samplers.
pub(super) fn served(worker: &Worker) -> Vec<Bucket> {
    worker
        .call("reading the served buckets", |runners| {
            Ok(runners[0].graphs().buckets())
        })
        .unwrap()
}

/// Prepares on `worker` generation `number` of `options`, built from `serving` with a kernel
/// for every key the options' shape launches, and waits until every bucket of the shape is
/// installed.
pub(super) fn reshaped(
    worker: &Worker,
    serving: &Generation,
    number: u64,
    options: &crate::runner::GraphOptions,
) {
    use testkit::LONG;

    let measured = worker.measure(options, None).unwrap();
    let shape = measured[0]
        .clone()
        .expect("a causal runner takes graph options");
    let next = holding(Some(serving), number, &shape.keys, &unlaunched_kernel());
    let reshape = Arc::new(crate::worker::Reshape {
        options: options.clone(),
        model: None,
        regions: vec![(None, shape.values)],
        recapture: false,
        compared: (Vec::new(), 0.0),
    });
    let prepared = worker
        .prepare(next, Some(reshape))
        .unwrap()
        .wait_timeout(LONG);
    assert!(matches!(prepared, Some(Status::Success(_))), "{prepared:?}");
    let ready = worker.ready(number, None).wait_timeout(LONG);
    assert!(matches!(ready, Some(Status::Success(_))), "{ready:?}");
}
