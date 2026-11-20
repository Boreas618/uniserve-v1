use std::collections::HashMap;

use crate::batch::{Columns, Extent, Shape};
use crossbeam_channel::Receiver;
use nn::DType;
use nn::capability::{PatchFormat, PixelNorm};
use proto::request::RequestId;
use storage::Key;
use storage::runtime::{self, Completion, GroupId, OwnerId, Request, Tier};

use super::*;
use crate::executor::Route;
use crate::worker::{Sequences, Worker};

/// The worker group, and the regions its ranks map: the slot rows, each of two ranks'
/// product buffer, and the host encoder region.
const GROUP: GroupId = GroupId(4);
const SLOTS: u8 = 0;
const PRODUCTS: [u8; 2] = [1, 3];
const ENCODERS: u8 = 2;
const UNIT_SIZES: [(u8, u64); 4] = [
    (SLOTS, 1),
    (PRODUCTS[0], UNIT_BYTES),
    (PRODUCTS[1], UNIT_BYTES),
    (ENCODERS, 512),
];

/// The classes of the product kinds, and the positions of the request's video units, encoded
/// units (one block per unit) and audio samples in its product table: those of a request of
/// two units without conditions.
const CLASSES: [(Product, u8); 6] = [
    (Product::ConditionPixels, 5),
    (Product::ConditionSamples, 6),
    (Product::VisionPixels, 7),
    (Product::VideoUnits, 8),
    (Product::EncodedUnits, 9),
    (Product::AudioSamples, 10),
];
const VIDEO_AT: u32 = 3;
const ENCODED_AT: [u32; 2] = [6, 7];
const AUDIO_AT: u32 = 8;

/// The request's timeline: 39 frames in units of 17 and 22, at 16 by 16, a round a unit.
const FRAMES: u32 = 39;
const UNITS: [u32; 2] = [17, 22];
const SIDE: u32 = 16;

/// The request, the owner it is on the group, and its slot.
const REQUEST: RequestId = RequestId(7);
const OWNER: OwnerId = OwnerId(1);
const SLOT: u32 = 2;

use testkit::LONG;

fn config(phases: &[Phase]) -> HostConfig {
    let half = PixelNorm {
        mean: [0.5; 3],
        std: [0.5; 3],
    };

    HostConfig {
        phases: phases.to_vec(),
        classes: CLASSES.to_vec(),
        timelines: vec![(FRAMES, UNITS.to_vec())],
        round: RoundConfig {
            ranks: vec![0],
            units: 1,
        },
        track: Some(0),
        frame_rate: 24,
        audio_rate: 32_000,
        format: MediaFormat {
            pixels: half,
            patches: PatchFormat {
                side: 2,
                temporal: 2,
                merge: 2,
                channels: 3,
                norm: half,
                dtype: DType::BF16,
            },
            audio: nn::capability::AudioFormat {
                channels: 2,
                hop: 800,
            },
        },
        threads: NonZeroUsize::MIN,
    }
}

fn kernels() -> Arc<Generation> {
    Arc::new(crate::modules::kernels::generation(0))
}

/// The media memory of rank `rank`, which holds no device: a product buffer of `units` units
/// and the rank's part of the host encoder region.
fn memory(rank: usize, units: u32) -> BufferMemory {
    let index = u32::try_from(rank).unwrap();

    BufferMemory::meta(
        index,
        (PRODUCTS[rank], units),
        (SLOTS, 4),
        0,
        &[(ENCODERS, 512, 8)],
    )
    .unwrap()
}

/// A media host of `phases` over `memory`.
fn host(
    phases: &[Phase],
    memory: BufferMemory,
    pool: &Arc<ThreadPool>,
    media: &Arc<media::MediaRunner>,
) -> MediaHost {
    MediaHost::new(
        config(phases),
        kernels(),
        Arc::new(memory),
        None,
        Arc::clone(pool),
        Arc::clone(media),
    )
    .unwrap()
}

fn pool() -> Arc<ThreadPool> {
    Arc::new(ThreadPool::new("media-test", 8, 1).unwrap())
}

fn runner() -> Arc<media::MediaRunner> {
    Arc::new(media::MediaRunner::new())
}

/// The tables of rank `rank`, holding nothing.
fn tables(rank: usize) -> BlockTables {
    BlockTables::new(GROUP, &[SLOTS, PRODUCTS[rank], ENCODERS], &UNIT_SIZES)
}

/// The request's row of a host batch, naming `results` of which it reads the first `reads`.
fn row(results: Vec<u32>, reads: u32) -> MediaRow {
    MediaRow {
        request: REQUEST,
        slot: SLOT,
        conditioning: Vec::new(),
        media: Vec::new(),
        step: 0,
        steps: 4,
        seed: 1,
        width: SIDE,
        height: SIDE,
        frames: FRAMES,
        rounds: 0,
        unit: 0,
        rank: None,
        image: None,
        results,
        reads,
    }
}

/// Batch `id` of host phase `phase` over `rows`.
fn batch(id: u64, phase: Phase, rows: Vec<MediaRow>) -> Batch {
    Batch {
        id: BatchId(id),
        group: GROUP,
        phase,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape {
            rows: u32::try_from(rows.len()).unwrap(),
            tokens: 0,
            variant: variant(phase).unwrap(),
            extent: Extent::None,
        },
        requests: rows.iter().map(|row| row.request).collect(),
        columns: Columns::default(),
        media: rows,
        new_slots: Vec::new(),
    }
}

/// The bytes of the request's video units block, of each of its encoded units blocks and of
/// its audio samples block, in product buffer units.
fn blocks() -> [u32; 3] {
    let frame = u64::from(SIDE * SIDE * 3);
    let samples = media::audio_samples(FRAMES as usize, 24, 32_000) as u64;

    [
        frames(&UNITS) * frame,
        MediaHost::encoded_bytes(&UNITS, SIDE, SIDE),
        samples * PCM_SAMPLE,
    ]
    .map(|bytes| u32::try_from(bytes.div_ceil(UNIT_BYTES)).unwrap())
}

/// The product buffer units the request's blocks take on a rank, one after another.
fn held() -> u32 {
    let [video, encoded, audio] = blocks();
    video + 2 * encoded + audio
}

/// The completions that attach the request in `SLOT` and give it its video units, encoded
/// units and audio samples blocks one after another from unit 0 of each of `regions`, the
/// product buffers of the ranks of a process, with the requests they respond.
fn admission(regions: &[u8]) -> Vec<(u32, Request, Completion)> {
    let attach = Request::Attach {
        owner: OWNER,
        group: GROUP,
    };
    let mut responses = vec![(SLOT, attach, Completion::Attached { slot: SLOT })];

    let mut first = 0;
    let [video, encoded, audio] = blocks();
    for ((kind, at), units) in [
        ((Product::VideoUnits, VIDEO_AT), video),
        ((Product::EncodedUnits, ENCODED_AT[0]), encoded),
        ((Product::EncodedUnits, ENCODED_AT[1]), encoded),
        ((Product::AudioSamples, AUDIO_AT), audio),
    ] {
        let allocate = Request::Allocate {
            owner: OWNER,
            class: CLASSES.iter().find(|(name, _)| *name == kind).unwrap().1,
            at,
            count: 1,
            units,
        };
        let allocated = Completion::Allocated {
            runs: regions
                .iter()
                .map(|&region| (region, first, units))
                .collect(),
            evicted: Vec::new(),
        };
        responses.push((SLOT, allocate, allocated));
        first += units;
    }
    responses
}

/// Performs `batch` on `host` over `mirrors`, host mirrors of the product buffers by region,
/// as the devices would: what each row reads is taken from them, an encoded unit's row as far
/// as its framed unit reaches, and each output it produced is written to each of its spans.
/// Returns what each row produced.
fn perform(
    host: &mut MediaHost,
    tables: &BlockTables,
    mirrors: &mut HashMap<u8, Vec<u8>>,
    batch: &Batch,
) -> Vec<Produced> {
    let mut produced = Vec::new();

    let transfers = host.transfers(batch, tables).unwrap();
    for (index, (reads, writes)) in transfers.into_iter().enumerate() {
        let mut input = Vec::new();
        for (region, address, bytes) in reads {
            let span = &mirrors[&region][address as usize..(address + bytes) as usize];
            let framed = match batch.phase {
                Phase::Mux => 8 + u64::from_ne_bytes(span[..8].try_into().unwrap()),
                _ => bytes,
            };
            input.extend_from_slice(&span[..framed as usize]);
        }

        let output = host.work(batch, index, input).unwrap().run().unwrap();
        for (spans, bytes) in writes.iter().zip(&output.0) {
            for &(region, address, _) in spans {
                let at = address as usize;
                let mirror = mirrors.get_mut(&region).unwrap();
                mirror[at..at + bytes.len()].copy_from_slice(bytes);
            }
        }
        produced.push(output);
    }
    produced
}

/// The bytes of an artifact a call output carries.
fn claimed(artifact: &MediaOutput) -> Vec<u8> {
    use proto::request::ArtifactMedia as _;

    artifact.0.bytes().to_vec()
}

/// The conditions of an audio reference `bytes` long each.
fn audio_conditions(bytes: &[u64]) -> proto::video::Conditions {
    let conditions = bytes
        .iter()
        .map(|&bytes| proto::video::Condition {
            role: proto::video::ConditionRole::Reference,
            bytes,
            media: proto::video::ConditionMedia::Audio(proto::video::AudioClip {
                sample_rate: 48_000,
                start_sample: 0,
                source_samples: 480,
                samples: 480,
            }),
            vision: None,
            latent_units: Vec::new(),
            audio_rows: 1,
        })
        .collect();
    proto::video::Conditions {
        conditions,
        ..proto::video::Conditions::default()
    }
}

/// A media read takes each condition's bytes from the medium its row carries for it, as long
/// as the condition states; a row of another count of media, or a medium shorter than its
/// condition, is refused.
#[test]
fn a_read_takes_each_condition_s_bytes_from_its_own_medium() {
    let media = [
        Arc::new(proto::MappedMedia::copy(b"first medium").unwrap()),
        Arc::new(proto::MappedMedia::copy(b"second").unwrap()),
    ];

    let bytes = condition_bytes(&audio_conditions(&[5, 6]), &media).unwrap();
    assert_eq!(bytes, [b"first".as_slice(), b"second".as_slice()]);

    assert!(condition_bytes(&audio_conditions(&[5]), &media).is_err());
    assert!(condition_bytes(&audio_conditions(&[5, 7]), &media).is_err());
}

#[test]
fn a_mux_batch_reads_the_encoded_units_its_rows_name_and_assembles_the_artifact() {
    let (pool, media) = (pool(), runner());
    let [video, encoded, _] = blocks();
    let units = held();

    // Rank 0 of a process of two ranks, each backing the request's products.
    let mut memories = [memory(0, units), memory(1, units)];
    BufferMemory::connect(&mut memories).unwrap();
    let [own, _] = memories;
    let mut host = host(
        &[Phase::VideoEncode, Phase::AudioEncode, Phase::Mux],
        own,
        &pool,
        &media,
    );
    let mut tables = tables(0).with_peers(&PRODUCTS);
    for (slot, request, completion) in admission(&PRODUCTS) {
        tables
            .map(slot, runtime::RequestId(1), &request, &completion)
            .unwrap();
    }
    let buffer = vec![0_u8; (u64::from(units) * UNIT_BYTES) as usize];
    let mut mirrors: HashMap<u8, Vec<u8>> = PRODUCTS.map(|region| (region, buffer.clone())).into();

    // The decoded frames in rank 0's run: each unit's frames are one value.
    let frame = (SIDE * SIDE * 3) as usize;
    let decoded = mirrors.get_mut(&PRODUCTS[0]).unwrap();
    decoded[..UNITS[0] as usize * frame].fill(0x40);
    decoded[UNITS[0] as usize * frame..FRAMES as usize * frame].fill(0xa0);

    // Each round's encode writes its unit's encoding into the run of each rank of the unit's
    // own encoded units block, from its first byte.
    let rows = [0, 1].map(|unit| u64::from(video + unit * encoded) * UNIT_BYTES);
    for unit in 0..2 {
        let mut encode = row(vec![VIDEO_AT, ENCODED_AT[unit as usize]], 1);
        encode.unit = unit;
        perform(
            &mut host,
            &tables,
            &mut mirrors,
            &batch(1, Phase::VideoEncode, vec![encode]),
        );

        let at = rows[unit as usize] as usize;
        let length = u64::from_ne_bytes(mirrors[&PRODUCTS[0]][at..at + 8].try_into().unwrap());
        let framed = at..at + 8 + length as usize;
        assert!(length > 0, "unit {unit}'s row holds its encoding");
        assert_eq!(
            mirrors[&PRODUCTS[0]][framed.clone()],
            mirrors[&PRODUCTS[1]][framed],
            "rank 1's run holds unit {unit}'s row as well"
        );
    }

    // The silent track, then a muxing call per round, each reading its unit's block.
    perform(
        &mut host,
        &tables,
        &mut mirrors,
        &batch(2, Phase::AudioEncode, vec![row(vec![AUDIO_AT], 1)]),
    );
    for (round, at) in rows.into_iter().enumerate() {
        let mut hand = row(vec![ENCODED_AT[round]], 1);
        hand.rounds = 1;
        let handing = batch(3, Phase::Mux, vec![hand]);

        let bytes = media::encoded_unit_bytes(UNITS[round], SIDE, SIDE) as u64;
        assert_eq!(
            host.transfers(&handing, &tables).unwrap(),
            [(vec![(PRODUCTS[0], at, bytes)], Vec::new())],
            "round {round} reads its unit's row"
        );
        let produced = perform(&mut host, &tables, &mut mirrors, &handing);
        assert_eq!(produced, [(Vec::new(), None)]);
    }

    // The final call reads nothing and responds with the request's MP4.
    let last = batch(4, Phase::Mux, vec![row(Vec::new(), 0)]);
    assert_eq!(
        host.transfers(&last, &tables).unwrap(),
        [(Vec::new(), Vec::new())]
    );
    let produced = perform(&mut host, &tables, &mut mirrors, &last);
    let artifact = claimed(produced[0].1.as_ref().unwrap());

    assert_eq!(
        &artifact[4..8],
        b"ftyp",
        "an MP4 begins with its file type box"
    );
    for kind in [b"moov", b"mdat"] {
        assert!(artifact.windows(4).any(|box_type| box_type == kind));
    }

    // A round past the timeline's units is refused by name.
    let mut past = row(vec![VIDEO_AT, ENCODED_AT[0]], 1);
    past.unit = 2;
    let refused = host.transfers(&batch(5, Phase::VideoEncode, vec![past]), &tables);
    assert!(refused.unwrap_err().to_string().contains("2 units"));
}

#[test]
fn a_video_encode_reads_each_unit_from_the_run_of_the_rank_that_decoded_it() {
    let (pool, media) = (pool(), runner());

    // The timeline's two units are one round, dealt to ranks 0 and 1 of the process, each
    // of which decoded its unit into its own run of the video units block.
    let mut memories = [0, 1].map(|rank| memory(rank, held()));
    BufferMemory::connect(&mut memories).unwrap();
    let [own, _] = memories;
    let mut config = config(&[Phase::VideoEncode]);
    config.round = RoundConfig {
        ranks: vec![0, 1],
        units: 1,
    };
    let host = MediaHost::new(config, kernels(), Arc::new(own), None, pool, media).unwrap();
    let mut tables = tables(0).with_peers(&PRODUCTS);
    for (slot, request, completion) in admission(&PRODUCTS) {
        tables
            .map(slot, runtime::RequestId(1), &request, &completion)
            .unwrap();
    }

    // Unit 0's frames from rank 0's run, then unit 1's from rank 1's, after unit 0's frames.
    let encode = batch(
        1,
        Phase::VideoEncode,
        vec![row(vec![VIDEO_AT, ENCODED_AT[0], ENCODED_AT[1]], 1)],
    );
    let transfers = host.transfers(&encode, &tables).unwrap();
    let frame = u64::from(SIDE * SIDE * 3);
    let (first, second) = (u64::from(UNITS[0]) * frame, u64::from(UNITS[1]) * frame);
    assert_eq!(
        transfers[0].0,
        [(PRODUCTS[0], 0, first), (PRODUCTS[1], first, second)]
    );
}

#[test]
fn an_audio_encode_reads_the_track_from_the_run_of_the_rank_that_decoded_it() {
    let (pool, media) = (pool(), runner());
    let [video, encoded, _] = blocks();

    // Ranks 0 and 1 of one process both back the request's audio samples block, and rank 1
    // decoded the track into its own run; the muxer's audio encode runs on rank 0.
    let mut memories = [0, 1].map(|rank| memory(rank, held()));
    BufferMemory::connect(&mut memories).unwrap();
    let [own, _] = memories;
    let mut config = config(&[Phase::AudioEncode]);
    config.track = Some(1);
    let host = MediaHost::new(config, kernels(), Arc::new(own), None, pool, media).unwrap();
    let mut tables = tables(0).with_peers(&PRODUCTS);
    for (slot, request, completion) in admission(&PRODUCTS) {
        tables
            .map(slot, runtime::RequestId(1), &request, &completion)
            .unwrap();
    }

    // The video's duration of the track, from rank 1's run of the block.
    let encode = batch(1, Phase::AudioEncode, vec![row(vec![AUDIO_AT], 1)]);
    let transfers = host.transfers(&encode, &tables).unwrap();
    let at = u64::from(video + 2 * encoded) * UNIT_BYTES;
    let samples = media::audio_samples(FRAMES as usize, 24, 32_000) as u64;
    assert_eq!(
        transfers,
        [(vec![(PRODUCTS[1], at, samples * PCM_SAMPLE)], Vec::new())]
    );
}

#[test]
fn a_video_encode_in_each_process_encodes_the_units_its_ranks_decoded_into_their_blocks() {
    let (pool, media) = (pool(), runner());
    let [video, encoded, _] = blocks();
    let units = held();

    // The round's two units are dealt to rank 0, of one process, and rank 1, of another:
    // each process maps the runs of its own rank alone.
    let mut config = config(&[Phase::VideoEncode]);
    config.round = RoundConfig {
        ranks: vec![0, 1],
        units: 1,
    };
    let encode = batch(
        1,
        Phase::VideoEncode,
        vec![row(vec![VIDEO_AT, ENCODED_AT[0], ENCODED_AT[1]], 1)],
    );
    let buffer = vec![0_u8; (u64::from(units) * UNIT_BYTES) as usize];
    let frame = u64::from(SIDE * SIDE * 3);
    let rows = [0, 1].map(|unit| (u64::from(video + unit * encoded) * UNIT_BYTES) as usize);

    for rank in 0..2 {
        let memory = Arc::new(memory(rank, units));
        let (pool, media) = (Arc::clone(&pool), Arc::clone(&media));
        let mut host =
            MediaHost::new(config.clone(), kernels(), memory, None, pool, media).unwrap();
        let mut tables = tables(rank);
        for (slot, request, completion) in admission(&PRODUCTS[rank..=rank]) {
            tables
                .map(slot, runtime::RequestId(1), &request, &completion)
                .unwrap();
        }

        // The process's rank decoded its unit into its own run, after the earlier units'
        // frames.
        let mut mirrors: HashMap<u8, Vec<u8>> = [(PRODUCTS[rank], buffer.clone())].into();
        let before = frames(&UNITS[..rank]) * frame;
        let bytes = u64::from(UNITS[rank]) * frame;
        let decoded = mirrors.get_mut(&PRODUCTS[rank]).unwrap();
        decoded[before as usize..(before + bytes) as usize].fill(0x40);

        // It reads that unit's frames alone, and writes that unit's block alone.
        let transfers = host.transfers(&encode, &tables).unwrap();
        assert_eq!(transfers[0].0, [(PRODUCTS[rank], before, bytes)]);
        let produced = perform(&mut host, &tables, &mut mirrors, &encode);
        assert_eq!(
            produced[0].0.len(),
            1,
            "rank {rank}'s process encodes one unit"
        );

        let mirror = &mirrors[&PRODUCTS[rank]];
        let length = |at: usize| u64::from_ne_bytes(mirror[at..at + 8].try_into().unwrap());
        assert!(
            length(rows[rank]) > 0,
            "unit {rank}'s block holds its encoding"
        );
        assert_eq!(
            length(rows[1 - rank]),
            0,
            "unit {} is the other process's to encode",
            1 - rank
        );
    }
}

/// A runner of the device phase `Decode`, which responds to each request of a batch.
struct Device {
    graphs: Graphs,
}

impl Forward for Device {
    fn buckets(&self) -> Vec<Bucket> {
        Vec::new()
    }

    fn forward(&self, bucket: &Bucket) -> Result<Vec<Tensor>> {
        Err(Error::Unsupported(format!("no forward of {bucket}")))
    }

    fn idle_inputs(&self, _: &Bucket, _: &mut [u8]) -> Result<()> {
        Ok(())
    }

    fn graphs(&self) -> &Graphs {
        &self.graphs
    }
}

impl Runner for Device {
    fn phases(&self) -> &[Phase] {
        &[Phase::Decode]
    }

    fn capturer(&self, graphs: Graphs) -> Result<Box<dyn Forward>> {
        Ok(Box::new(crate::runner::HostForward::new(graphs)))
    }

    fn prepare_inputs(&mut self, batch: &Batch, _: &BlockTables) -> Result<Bucket> {
        Err(Error::Unsupported(format!("no inputs of {}", batch.id.0)))
    }

    fn execute(&mut self, batch: &Batch, _: &BlockTables) -> Result<BatchOutput> {
        Ok(BatchOutput {
            calls: batch.requests.iter().map(|_| performed()).collect(),
            ..BatchOutput::default()
        })
    }
}

/// Host work that waits until its sender is dropped: what holds a pool's thread.
struct Gate(Receiver<()>);

impl HostAction for Gate {
    type Output = ();

    fn run(&self) -> Result<()> {
        let _ = self.0.recv();
        Ok(())
    }
}

/// A route over one worker per runner set given, rank `i` of `GROUP` over `runners[i]`,
/// holding the request's admission.
fn route(runners: Vec<Vec<Box<dyn Runner>>>) -> Route {
    let ranks = runners.len();
    let sequences = Sequences::new(GROUP, ranks, Vec::new());
    let workers: Vec<Arc<Worker>> = runners
        .into_iter()
        .enumerate()
        .map(|(rank, runners)| {
            let worker = Worker::spawn(
                None,
                runners,
                kernels(),
                tables(rank),
                Arc::clone(&sequences),
                rank,
            );
            Arc::new(worker.unwrap())
        })
        .collect();

    let route = Route::new(vec![sequences], workers, Vec::new()).unwrap();
    for (slot, request, completion) in admission(&PRODUCTS[..ranks]) {
        returned(
            route
                .map(GROUP, slot, runtime::RequestId(1), request, completion)
                .unwrap(),
        );
    }
    route
}

/// What `submission`, which succeeds, returned.
fn returned(submission: crate::worker::completion::Submission) -> (BatchOutput, Vec<Request>) {
    match submission.wait_timeout(LONG) {
        Some(Status::Success(returned)) => returned,
        Some(Status::Failed(error)) => panic!("the job failed: {error}"),
        other => panic!("the job did not succeed: {other:?}"),
    }
}

/// Device batch `id` of one request.
fn device(id: u64) -> Batch {
    Batch {
        id: BatchId(id),
        group: GROUP,
        phase: Phase::Decode,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape::decode(1, Variant::DecodeGreedy),
        requests: vec![RequestId(100 + id)],
        columns: Columns::default(),
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

#[test]
fn a_host_batch_takes_its_number_in_order_and_holds_it_while_device_batches_run() {
    let (pool, media) = (pool(), runner());
    let units = held();
    let device_runner = Device {
        graphs: Graphs::meta(kernels(), 0),
    };
    let host = host(&[Phase::AudioEncode], memory(0, units), &pool, &media);
    let route = route(vec![vec![Box::new(device_runner), Box::new(host)]]);

    // The pool's one thread is held, so the host batch's work waits behind it.
    let (release, gate) = crossbeam_channel::bounded::<()>(0);
    let _held = pool.submit(Gate(gate)).unwrap();

    returned(route.submit(device(1)).unwrap());
    let encode = batch(2, Phase::AudioEncode, vec![row(vec![AUDIO_AT], 1)]);
    let host_batch = route.submit(encode).unwrap();
    returned(route.submit(device(3)).unwrap());

    // Batch 3 ran and ended while the host batch's work waited: the group's completed word
    // stays below the host batch, and a release stamped now carries the last number launched.
    assert!(host_batch.status().is_none());
    assert_eq!(route.completed(GROUP).unwrap(), 1);
    let release_block = |after| Request::Release {
        owner: OWNER,
        class: 10,
        at: AUDIO_AT,
        count: 1,
        after,
    };
    let (_, stamped) = returned(route.stamp(GROUP, vec![release_block(Vec::new())]).unwrap());
    assert_eq!(stamped, [release_block(vec![(GROUP, 3)])]);

    // The work runs once the pool's thread is free, and the batch ends with it: the track is
    // encoded from the block the first turn read, though its entry has left the tables.
    drop(release);
    let (output, finished) = returned(host_batch);
    assert_eq!(output.calls.len(), 1);
    assert_eq!(output.calls[0].status, CallStatus::Ok);
    assert!(finished.is_empty());
    assert_eq!(route.completed(GROUP).unwrap(), 3);
}

#[test]
fn a_host_batch_with_no_rows_runs_the_copies_queued_for_its_group() {
    let (pool, media) = (pool(), runner());
    let host = host(&[Phase::Mux], memory(0, 16), &pool, &media);
    let route = route(vec![vec![Box::new(host)]]);

    // A store of an encoder output of two product units to a host block of one 512-byte unit.
    let key = Key([4; 32]);
    let store = Request::Store {
        group: GROUP,
        keys: vec![key],
        tier: Tier::Host,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: vec![key],
        from: vec![(PRODUCTS[0], 4, 2)],
        to: vec![(ENCODERS, 1, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: Vec::new(),
    };
    returned(
        route
            .map(GROUP, 0, runtime::RequestId(10), store, copy)
            .unwrap(),
    );

    // The batch takes number 1 and ends the copy that started with it, responding no call.
    let (output, finished) = returned(route.submit(batch(1, Phase::Mux, Vec::new())).unwrap());
    assert!(output.calls.is_empty());
    assert_eq!(
        finished,
        [Request::Finish {
            copy: runtime::RequestId(10),
            ok: true,
            after: vec![(GROUP, 1)],
        }]
    );
}

#[test]
fn a_host_batch_whose_rows_name_no_rank_runs_once_on_the_first_rank_serving_its_phase() {
    let pool = pool();
    let units = held();
    let assemblies = [runner(), runner()];
    let runners = (0..2)
        .map(|rank| {
            let host = host(
                &[Phase::AudioEncode],
                memory(rank, units),
                &pool,
                &assemblies[rank],
            );
            vec![Box::new(host) as Box<dyn Runner>]
        })
        .collect();
    let route = route(runners);

    let encode = batch(1, Phase::AudioEncode, vec![row(vec![AUDIO_AT], 1)]);
    let (output, _) = returned(route.submit(encode).unwrap());
    assert_eq!(output.calls[0].status, CallStatus::Ok);

    // Rank 0 holds the request's assembly with its track; rank 1 encoded nothing.
    let twice = assemblies[0].set_audio(REQUEST.0, vec![1]).unwrap_err();
    assert!(twice.to_string().contains("twice"), "{twice}");
    let none = assemblies[1].set_audio(REQUEST.0, vec![1]).unwrap_err();
    assert!(none.to_string().contains("no media assembly"), "{none}");
}
