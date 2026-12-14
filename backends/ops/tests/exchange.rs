//! The expert axis's dispatch and combine (`ops::collective::expert_exchange`) over the base's
//! transports on two devices, one rank on each, as threads of one process the way a main process
//! holds its ranks; their host collectives are a barrier and an all-gather between the threads
//! (`ops::moe::exchange::HostGroup`).
//!
//! The alltoall transport runs its whole life: each rank routes rows through a dispatch,
//! stands in for its experts by writing each received row's weighted sum of a per-expert factor
//! into the transport's `combined` view, and compares the combine with that sum computed on the
//! host in FP64, within 2% of the largest value plus `1e-3` (the combine adds at most one BF16
//! partial a rank in FP32 and rounds once to BF16). It meets what a served step meets: a rank
//! with no tokens, a step whose capacity is below the transport's, a live count below the
//! launch's extent (whose rows past the count come back zero), and a suspend and restore that
//! keep the views' addresses, since a captured graph holds them. The DeepEP transport is
//! compiled, created over the same group, states its footprint and is released.
//!
//! The cases need two CUDA devices and compile their modules through the tree's compile
//! environment:
//!
//! ```text
//! cargo test --release -p ops --test exchange -- --test-threads 1
//! ```

// A device case fails at its first refused call, whose message names the call.
#![cfg(test)]

use std::ffi::{c_char, c_void};
use std::path::Path;
use std::sync::{Arc, Barrier, Mutex};

use builder::{Build, Cache, Jobs, Target};
use ops::abi::MESSAGE;
use ops::moe::ExchangeTransport;
use ops::moe::exchange::{
    ExchangeArgs, HostGroup, Lifecycle, Mode, OwnedHostGroup, Transport, TransportShape,
    TransportViews,
};
use ops::{Context, Generation, Image, Operand};
use platform::Background;
use platform::{DeviceAllocation, DeviceId, Stream};
use proto::config::{BuilderConfig, positive};
use tensor::{DType, Device, Tensor};

/// The ranks, one per device, and the exchange's extents: the hidden width, the routes per
/// token, the experts and the transport's rows per rank.
const RANKS: u32 = 2;
const HIDDEN: usize = 2048;
const TOP: usize = 8;
const EXPERTS: usize = 128;
const CAPACITY: usize = 64;

/// The bytes of the region each rank's forwards allocate in.
const REGION: usize = 1 << 28;

/// The trials, each the rows a rank sends and the live count among them: the transport's
/// capacity, a step below it with a live count below its extent, and a step of four rows.
const TRIALS: [(usize, usize); 3] = [(CAPACITY, CAPACITY), (CAPACITY / 2, CAPACITY / 4), (4, 3)];

/// The meeting point of the group's threads: a barrier and one slot of bytes per rank.
struct Channel {
    meeting: Barrier,
    slots: Mutex<Vec<Vec<u8>>>,
}

/// What a rank's `HostGroup` handle points at: the channel and the rank's place in it.
struct Member {
    channel: Arc<Channel>,
    rank: usize,
}

/// `HostGroup::all_gather`: every rank's `bytes` bytes at `mine`, in rank order at `peers`.
unsafe extern "C" fn all_gather(
    handle: *mut c_void,
    mine: *const c_void,
    peers: *mut c_void,
    bytes: i64,
) -> i32 {
    // SAFETY: the handle is the rank's `Member`, alive while its transport is.
    let member = unsafe { &*handle.cast::<Member>() };
    let bytes = bytes as usize;
    // SAFETY: the module hands `bytes` readable bytes at `mine`.
    let own = unsafe { std::slice::from_raw_parts(mine.cast::<u8>(), bytes) }.to_vec();
    member.channel.slots.lock().unwrap()[member.rank] = own;
    member.channel.meeting.wait();
    let slots = member.channel.slots.lock().unwrap().clone();
    for (rank, slot) in slots.iter().enumerate() {
        // SAFETY: the module hands `ranks · bytes` writable bytes at `peers`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                slot.as_ptr(),
                peers.cast::<u8>().add(rank * bytes),
                bytes,
            );
        }
    }
    member.channel.meeting.wait();
    0
}

/// `HostGroup::barrier`: returns once every rank has called it.
unsafe extern "C" fn barrier(handle: *mut c_void) -> i32 {
    // SAFETY: as in `all_gather`.
    let member = unsafe { &*handle.cast::<Member>() };
    member.channel.meeting.wait();
    0
}

/// The compile jobs of the tree's compile environment, for the devices' target.
fn jobs() -> Option<(Jobs, Arc<Build>)> {
    if DeviceId::count().unwrap_or(0) < RANKS as i32 {
        eprintln!("skipped: the exchange needs {RANKS} CUDA devices");
        return None;
    }
    let id = DeviceId(0);
    let target = Target::arch(id.compute_capability().unwrap()).unwrap();
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let scratch = Path::new(env!("CARGO_TARGET_TMPDIR")).join("kernels");
    let cache = Cache::new(Vec::new(), scratch.join("modules")).unwrap();
    let jobs = Jobs::new(
        cache,
        builder::Environment::of(Some(&tree)),
        &BuilderConfig {
            max_jobs: positive(8),
            ..BuilderConfig::default()
        },
        scratch.join("slots"),
        scratch.join("pins"),
        target,
        id.name().unwrap(),
    )
    .unwrap();
    let build = Arc::new(jobs.build().clone());
    Some((jobs, build))
}

/// The shape of rank `rank`'s transport over a group of `attention` leading ranks without
/// experts.
fn shape(rank: u32, attention: u32) -> TransportShape {
    TransportShape {
        ranks: RANKS,
        rank,
        experts: EXPERTS as u32,
        hidden: HIDDEN as u32,
        max_tokens: CAPACITY as u32,
        top: TOP as u32,
        dtype: DType::BF16,
        device: rank as i32,
        multiprocessors: DeviceId(rank as i32).multiprocessors().unwrap(),
        attention_ranks: attention,
    }
}

/// The module the base's transport for groups of `shape` launches, as a profile run reaches it
/// (a meta dispatch), compiled once and loaded on every device: what the generation of each rank
/// holds.
#[expect(
    clippy::disallowed_methods,
    reason = "integration test reads builtin kernel source files from the checkout"
)]
fn generations(
    background: &Background,
    (jobs, build): &(Jobs, Arc<Build>),
    shape: &TransportShape,
) -> Vec<Arc<Generation>> {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packages/kernels/builtin-kernels/kernels");
    let read = |rel: &str| std::fs::read_to_string(kernels.join(rel)).unwrap();
    let files = [
        (
            "exchange/alltoall/build.py",
            read("exchange/alltoall/build.py"),
        ),
        (
            "exchange/alltoall/exchange.cu",
            read("exchange/alltoall/exchange.cu"),
        ),
        ("exchange/deepep/build.py", read("exchange/deepep/build.py")),
        (
            "exchange/deepep/exchange.cu",
            read("exchange/deepep/exchange.cu"),
        ),
    ];
    let sources = Arc::new(ops::compute::Sources::of(
        files
            .iter()
            .map(|(file, text)| ("builtin-kernels", *file, text.as_str())),
    ));
    let base = || {
        Generation::new(1)
            .with_build(Arc::clone(build))
            .with_sources(Arc::clone(&sources))
    };
    let context = Context::meta(None);
    context.set_kernels(Arc::new(base()));
    context.record_launches();
    {
        let _guard = context.enter();
        ops::collective::expert_exchange(shape.args(Mode::Dispatch)).unwrap();
    }
    let launches = context.take_launches();
    let key = launches[0].key.module_keys[0].clone();
    let request = ops::compute::request(&key).unwrap();
    let directory = jobs.ensure(&[request]).unwrap().remove(0);

    (0..RANKS as i32)
        .map(|rank| {
            let device = platform::Device::new(DeviceId(rank)).unwrap();
            let image = ops::compute::load(background, &device, &directory).unwrap();
            Arc::new(base().with_modules([(key.clone(), Arc::new(image))]))
        })
        .collect()
}

/// A rank's device: its stream, its region and the device memory its tensors hold.
struct Rank {
    id: DeviceId,
    stream: Stream,
    region: Arc<DeviceAllocation>,
}

impl Rank {
    fn new(background: &Background, rank: u32) -> Self {
        let id = DeviceId(rank as i32);
        Self {
            id,
            stream: Stream::with_least_priority(id).unwrap(),
            region: Arc::new(DeviceAllocation::linear(background, id, REGION).unwrap()),
        }
    }

    /// `host` copied to device memory the rank keeps, as a tensor of its device.
    fn upload(&self, background: &Background, host: &Tensor) -> Tensor {
        let host = host.contiguous().unwrap();
        let mut bytes = Vec::new();
        host.write_bytes(&mut bytes).unwrap();
        let allocation =
            Arc::new(DeviceAllocation::linear(background, self.id, bytes.len().max(1)).unwrap());
        self.write(
            background,
            &allocation.lease().slice(0, bytes.len() as u64).unwrap(),
            &bytes,
        );
        // The tensor holds the allocation's lease, which keeps it for as long as the tensor.
        ops::retained(
            &allocation.lease(),
            host.dims(),
            host.dtype(),
            &ops::cuda(self.id.0 as usize),
        )
        .unwrap()
    }

    /// `bytes` written into the device memory `to` lends, waited for.
    fn write(&self, background: &Background, to: &platform::Lease, bytes: &[u8]) {
        platform::copy_from_host(background, to, bytes, &self.stream)
            .unwrap()
            .wait()
            .unwrap();
    }

    /// The bytes of `operand`, once the stream has passed what wrote them.
    fn read(&self, background: &Background, operand: &Operand) -> Vec<u8> {
        let length = operand.byte_len().unwrap() as usize;
        let mut bytes = vec![0_u8; length];
        let source = operand
            .lease()
            .unwrap()
            .narrow(operand.address(), length as u64)
            .unwrap();
        platform::copy_to_host(background, &mut bytes, &source, &self.stream).unwrap();
        bytes
    }

    /// Runs `forward` under a launching context of this rank over `generation`, lent
    /// `transport`, as the worker lends the forwards of an expert group's member.
    fn run<T>(
        &self,
        (generation, transport): (&Arc<Generation>, ExchangeTransport),
        forward: impl FnOnce() -> ops::Result<T>,
    ) -> T {
        let context = Context::new(
            self.id.0 as usize,
            self.stream.clone(),
            Arc::clone(generation),
            self.region.lease(),
        );
        context.set_exchange(Some(transport), None);
        let _guard = context.enter();
        let value = forward().unwrap();
        self.stream.synchronize().unwrap();
        value
    }
}

/// A generator of fixed seed (xorshift): uniform values in `[0, 1)`, normals and integers.
struct Draw(u64);

impl Draw {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }

    fn below(&mut self, below: usize) -> usize {
        ((self.uniform() * below as f64) as usize).min(below - 1)
    }
}

/// FP32 values of little-endian bytes.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// `u32` values of little-endian bytes.
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect()
}

/// BF16 values of little-endian bytes, as FP32.
fn halves(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|half| f32::from_bits(u32::from(u16::from_le_bytes(*half)) << 16))
        .collect()
}

/// The BF16 bytes of FP32 values, rounded to nearest even.
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let tensor = Tensor::from_vec(values.to_vec(), values.len(), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let mut bytes = Vec::new();
    tensor.write_bytes(&mut bytes).unwrap();
    bytes
}

/// The lifecycle call of `transport` of `shape` over `group`, as the module's entries read it.
fn lifecycle(transport: &Transport, shape: &TransportShape, group: *const HostGroup) -> Lifecycle {
    Lifecycle {
        transport: transport.handle().handle(),
        group,
        ranks: i64::from(shape.ranks),
        rank: i64::from(shape.rank),
        experts: i64::from(shape.experts),
        hidden: i64::from(shape.hidden),
        max_tokens: i64::from(shape.max_tokens),
        top: i64::from(shape.top),
        dtype: ops::abi::code(shape.dtype).unwrap(),
        device: i64::from(shape.device),
        capacity: 0,
        attention_ranks: i64::from(shape.attention_ranks),
        private_storage: std::ptr::null_mut(),
        private_bytes: 0,
        error: [0; MESSAGE],
    }
}

/// One rank's alltoall lifecycle: create, the trials, suspend, restore, release.
fn alltoall_rank(
    background: &Background,
    rank: u32,
    generation: Arc<Generation>,
    channel: Arc<Channel>,
) {
    let device = Rank::new(background, rank);
    let shape = shape(rank, 0);
    let module = Transport::module(&generation, &shape).unwrap();
    let mut member = Box::new(Member {
        channel,
        rank: rank as usize,
    });
    let abi = HostGroup {
        handle: std::ptr::from_mut(member.as_mut()).cast(),
        communicator: std::ptr::null_mut(),
        ranks: i64::from(RANKS),
        rank: i64::from(rank),
        device: i64::from(rank),
        all_gather,
        barrier,
        error: [0 as c_char; MESSAGE],
    };
    // SAFETY: `member` is boxed at a stable heap address and owned by `OwnedHostGroup`.
    let group = unsafe { OwnedHostGroup::new(abi, member) };

    let mut transport = Transport::create(
        background,
        Arc::clone(&module),
        group,
        shape,
        &device.stream,
    )
    .unwrap();
    let views: TransportViews = transport.views().unwrap();
    let local = EXPERTS / RANKS as usize;
    let factor: Vec<f32> = (1..=EXPERTS)
        .map(|expert| expert as f32 / EXPERTS as f32)
        .collect();

    for (trial, (extent, live)) in TRIALS.into_iter().enumerate() {
        // Ranks send different counts, and the last rank nothing on the first trial: the step's
        // capacity is the largest count, and a rank with no tokens still joins.
        let silent = trial == 0 && rank == RANKS - 1;
        let tokens = if silent { 0 } else { extent };
        let count = if silent {
            0
        } else {
            live.saturating_sub(rank as usize).max(1)
        };
        let rows = tokens.max(1);
        let mut draw = Draw::new(1000 * trial as u64 + u64::from(rank));
        let hidden: Vec<f32> = (0..rows * HIDDEN).map(|_| draw.normal() as f32).collect();
        let mut routes = Vec::with_capacity(rows * TOP);
        for _ in 0..rows {
            let mut picked: Vec<u32> = Vec::with_capacity(TOP);
            while picked.len() < TOP {
                let expert = draw.below(EXPERTS) as u32;
                if !picked.contains(&expert) {
                    picked.push(expert);
                }
            }
            routes.extend(picked);
        }
        let weights: Vec<f32> = (0..rows * TOP).map(|_| draw.uniform() as f32).collect();

        let hidden_host = Tensor::from_vec(hidden, (rows, HIDDEN), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let exact_hidden = halves(&{
            let mut bytes = Vec::new();
            hidden_host.write_bytes(&mut bytes).unwrap();
            bytes
        });
        let state = device.upload(background, &hidden_host);
        let ids = device.upload(
            background,
            &Tensor::from_vec(routes.clone(), (rows, TOP), &Device::Cpu).unwrap(),
        );
        let route_weights = device.upload(
            background,
            &Tensor::from_vec(weights.clone(), (rows, TOP), &Device::Cpu).unwrap(),
        );
        let live_word = device.upload(
            background,
            &Tensor::from_vec(vec![count as u32], 1, &Device::Cpu).unwrap(),
        );
        let out = device.upload(
            background,
            &Tensor::from_vec(vec![f32::NAN; rows * HIDDEN], (rows, HIDDEN), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap(),
        );

        transport.step(live.max(1) as u32, &device.stream).unwrap();
        let operand = |tensor: &Tensor| ops::operand(tensor).unwrap();
        let args = |mode| ExchangeArgs {
            tokens: tokens as u32,
            state: operand(&state).narrow(0, 0, tokens as u64).unwrap(),
            ids: operand(&ids).narrow(0, 0, tokens as u64).unwrap(),
            weights: operand(&route_weights).narrow(0, 0, tokens as u64).unwrap(),
            live: Some(operand(&live_word)),
            out: operand(&out).narrow(0, 0, tokens as u64).unwrap(),
            ..shape.args(mode)
        };
        let dispatch = ExchangeArgs {
            out: Operand::unread(),
            ..args(Mode::Dispatch)
        };
        let lent = (&generation, transport.handle());
        device.run(lent, || ops::collective::expert_exchange(dispatch));

        // Stand in for the experts: each received row sums weight · factor over the routes to
        // this rank's experts, times the row.
        let received = words(&device.read(background, &views.live))[0] as usize;
        let states = halves(&device.read(background, &views.states));
        let received_ids = words(&device.read(background, &views.ids));
        let received_weights = floats(&device.read(background, &views.weights));
        let mut combined = vec![0.0_f32; received * HIDDEN];
        for row in 0..received {
            let mut taken = 0.0_f32;
            for slot in 0..TOP {
                let expert = received_ids[row * TOP + slot] as usize;
                if expert / local == rank as usize && expert < EXPERTS {
                    taken += received_weights[row * TOP + slot] * factor[expert];
                }
            }
            for column in 0..HIDDEN {
                combined[row * HIDDEN + column] = states[row * HIDDEN + column] * taken;
            }
        }
        if received > 0 {
            let bytes = bf16_bytes(&combined);
            let to = views
                .combined
                .lease()
                .unwrap()
                .narrow(views.combined.address(), bytes.len() as u64)
                .unwrap();
            device.write(background, &to, &bytes);
        }
        let combine = ExchangeArgs {
            state: Operand::unread(),
            ids: Operand::unread(),
            weights: Operand::unread(),
            ..args(Mode::Combine)
        };
        device.run(lent, || ops::collective::expert_exchange(combine));

        if tokens > 0 {
            let got = halves(&device.read(background, &operand(&out)));
            let mut expected = vec![0.0_f64; count * HIDDEN];
            for row in 0..count {
                let sum: f64 = (0..TOP)
                    .map(|slot| {
                        f64::from(weights[row * TOP + slot])
                            * f64::from(factor[routes[row * TOP + slot] as usize])
                    })
                    .sum();
                for column in 0..HIDDEN {
                    expected[row * HIDDEN + column] =
                        f64::from(exact_hidden[row * HIDDEN + column]) * sum;
                }
            }
            let peak = expected
                .iter()
                .fold(0.0_f64, |peak, value| peak.max(value.abs()));
            let bound = 0.02 * peak + 1e-3;
            for (at, want) in expected.iter().enumerate() {
                let error = (f64::from(got[at]) - want).abs();
                assert!(
                    !error.is_nan() && error <= bound,
                    "rank {rank} trial {trial}: element {at}: {} for {want}",
                    got[at]
                );
            }
            assert!(
                got[count * HIDDEN..tokens * HIDDEN]
                    .iter()
                    .all(|value| *value == 0.0),
                "rank {rank} trial {trial}: a row past the live count {count} of {tokens} is not zero"
            );
        }
    }

    // A transport that cannot suspend refuses the call and keeps its storage; one that suspends
    // keeps the views' addresses through the restore, since a captured graph holds them.
    let before = (views.states.address(), views.combined.address());
    let mut call = lifecycle(&transport, &shape, transport.host_group());
    type Entry = unsafe extern "C" fn(*mut Lifecycle, *mut c_void) -> i32;
    // SAFETY: the symbols are the module's lifecycle entries, of the signature the header states.
    let (suspend, restore) = unsafe {
        (
            module
                .native_symbol::<Entry>("hlse_expert_exchange_suspend")
                .unwrap(),
            module
                .native_symbol::<Entry>("hlse_expert_exchange_restore")
                .unwrap(),
        )
    };
    // SAFETY: the call has the header's layout and the transport is live; nothing launches.
    let suspended = device
        .stream
        .with_context(|| unsafe { suspend(&mut call, std::ptr::null_mut()) })
        .unwrap();
    if suspended == 0 {
        // SAFETY: as above; `hlse_expert_exchange_restore` clears its storage on the caller's
        // non-null CUDA stream.
        let restored = device
            .stream
            .with_context(|| unsafe { restore(&mut call, device.stream.raw() as *mut c_void) })
            .unwrap();
        assert_eq!(
            restored,
            0,
            "rank {rank}: {:?}",
            ops::abi::message(&call.error)
        );
        let after = transport.views().unwrap();
        assert_eq!(
            (after.states.address(), after.combined.address()),
            before,
            "rank {rank}: restore moved the views, which a captured graph addresses"
        );
    }
    // The views lease the transport's memory: they go before its release, as a graph's leases do.
    drop(views);
    transport.release(background).unwrap();
}

/// Runs `body` for every rank on a thread of its own, each with the group's channel and its own
/// capability: the ranks create, drive and release their transports as their workers' background
/// work does.
#[expect(
    clippy::disallowed_types,
    reason = "integration test spawns one thread per simulated rank"
)]
fn on_every_rank(body: impl Fn(&Background, u32, Arc<Channel>) + Send + Sync + 'static) {
    let channel = Arc::new(Channel {
        meeting: Barrier::new(RANKS as usize),
        slots: Mutex::new(vec![Vec::new(); RANKS as usize]),
    });
    let body = Arc::new(body);
    let threads: Vec<_> = (0..RANKS)
        .map(|rank| {
            let (channel, body) = (Arc::clone(&channel), Arc::clone(&body));
            platform::background::spawn(
                std::thread::Builder::new(),
                platform::Admission::Immediate,
                move |background| body(background, rank, channel),
            )
            .expect("the operating system starts a thread")
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn two_ranks_dispatch_combine_suspend_and_restore_over_alltoall() {
    platform::background::run(platform::Admission::Immediate, |background| {
        let Some(setup) = jobs() else {
            return;
        };
        let generations = Arc::new(generations(background, &setup, &shape(0, 0)));
        on_every_rank(move |background, rank, channel| {
            alltoall_rank(
                background,
                rank,
                Arc::clone(&generations[rank as usize]),
                channel,
            );
        });
    })
}

/// Creates the transport of a group with `attention` leading ranks without experts on every
/// rank, states its footprint, and releases it.
fn created_and_released(background: &Background, attention: u32) {
    let Some(setup) = jobs() else {
        return;
    };
    let generations = Arc::new(generations(background, &setup, &shape(0, attention)));
    on_every_rank(move |background, rank, channel| {
        let device = Rank::new(background, rank);
        let shape = shape(rank, attention);
        let generation = &generations[rank as usize];
        let module: Arc<Image> = Transport::module(generation, &shape).unwrap();
        let footprint = Transport::footprint(&module, &shape).unwrap();
        assert!(footprint > 0, "rank {rank}: a transport of no bytes");

        let mut member = Box::new(Member {
            channel,
            rank: rank as usize,
        });
        let abi = HostGroup {
            handle: std::ptr::from_mut(member.as_mut()).cast(),
            communicator: std::ptr::null_mut(),
            ranks: i64::from(RANKS),
            rank: i64::from(rank),
            device: i64::from(rank),
            all_gather,
            barrier,
            error: [0 as c_char; MESSAGE],
        };
        // SAFETY: `member` is boxed at a stable heap address and owned by `OwnedHostGroup`.
        let group = unsafe { OwnedHostGroup::new(abi, member) };
        let transport =
            Transport::create(background, module, group, shape, &device.stream).unwrap();
        let views = transport.views().unwrap();
        assert_ne!(
            views.states.address(),
            0,
            "rank {rank}: the transport laid out no rows"
        );
        // The views lease the transport's memory: they go before its release.
        drop(views);
        transport.release(background).unwrap();
    });
}

#[test]
fn a_deepep_transport_over_an_attention_rank_is_created_and_released() {
    platform::background::run(platform::Admission::Immediate, |background| {
        created_and_released(background, 1);
    })
}
