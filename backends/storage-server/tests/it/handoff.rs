//! Handoffs between replicas whose KV pages lie in GPU storage: the decode replica's import fills
//! blocks of its own from the pages the prefill replica lent, resharded by head range from the
//! prefill rank, which holds both heads, into the two decode ranks, which hold one each. A read
//! runs on the decode host's Transfer Server: device to device on one host, and through NIXL
//! (or NVLink fabric when the host's GPUs support it) or Mooncake Transfer Engine from another
//! server's GPU storage.

#[cfg(test)]
pub(crate) mod device {
    use std::path::Path;

    use ::storage::protocol::Location;
    use ::storage::runtime::{Completion, Lender, OwnerId, Request};
    use ::storage::{Claim, Claimant, Sharing};
    use platform::{Background, DeviceAllocation, DeviceId};

    use crate::server::{
        Running, engine_head, key, memfd, peer_head, scope, tensor, transfer_child,
        transfer_child_of, whole,
    };
    use crate::sessions::{
        HEADS, KV, PART, PREFILL, STATE, STATE_BYTES, Scheduler, arena, attach, attach_decode,
        hybrid_kv_layout, hybrid_layout, imported_units, kv_bytes, kv_runs, layout, lend_pages,
        lend_two_pages, place_kv, rank, state_byte, unit, write_pages,
    };
    use crate::transfer::device::{Created, device_bytes, gpus, publish_device, record, upload};
    use crate::transfer::{Paths, calibration, read, transfer_pid};
    use hlse::kv::Transport;

    /// A server whose Transfer Server copies on every GPU the driver shows and crosses to other
    /// servers' storage over each of `crossing`, at the rates the calibration step timed for it,
    /// and whose settings list `crossing` as its handoff transports, which an import across
    /// servers must take; with `reachable`, other hosts reach it at that address of this host,
    /// which names its node. The servers' records go to the case's output, filtered by
    /// `RUST_LOG`, or warnings and errors without it: a pool request that fails is answered
    /// `Failed` alone, and the server's warning states why.
    fn gpu_server(crossing: &[Transport], reachable: Option<&str>) -> Running {
        let filter = tracing_subscriber::EnvFilter::try_from_default_env()
            .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .try_init();
        let nixl = crossing.contains(&Transport::Nixl);
        // Match production `Calibration::required`: when NIXL transfers run under the default
        // `Transports::Selected` policy on fabric-capable GPUs, calibrate `--fabric` alongside
        // `--reads` so every path `select_remote_path` can pick is measured upfront.
        let fabric = nixl
            && storage_server::transfer::RemoteHardware::detect()
                .unwrap()
                .fabric_enabled();
        let paths = Paths {
            gpus: true,
            reads: nixl,
            fabric,
            mooncake: crossing.contains(&Transport::Mooncake),
        };
        let settings = ::storage::Settings {
            server: ::storage::ServerSettings {
                handoff_transports: crossing.to_vec(),
                ..::storage::ServerSettings::default()
            },
            connector: None,
        };
        let server = match reachable {
            Some(node) => {
                let children = transfer_child_of(node, &settings.server, calibration(paths));
                Running::reachable(settings, Some(children), node)
            }
            None => {
                let children = Some(transfer_child(&settings.server, calibration(paths)));
                Running::with_settings_and_children(settings, children)
            }
        };
        transfer_pid(&server.socket, None);
        server
    }

    /// A rank of `group` whose units lie in GPU storage on `gpu`, holding `heads` heads from
    /// `offset`, placed in its group's `memory` as part `part`; with its mapping of the storage
    /// the server created for it.
    struct DeviceRank {
        _client: ::storage::Client,
        storage: Created,
    }

    /// Places rank `number` of `group` on `gpu` at the server on `socket`.
    fn device_rank(
        background: &Background,
        socket: &Path,
        claim: Claim,
        (group, number, memory, part): (&str, u32, &str, u32),
        gpu: DeviceId,
        (offset, heads): (u32, u32),
    ) -> DeviceRank {
        let mut client = rank(socket, group, number, claim);
        // A retained allocation is a whole number of the device's multiples of the allocation
        // granularity; the units lie at its start.
        let granularity = DeviceAllocation::granularity(background, gpu).unwrap();
        let bytes = (kv_bytes() as usize).div_ceil(granularity) * granularity;
        let name = 40 + number as u8 + if group == "decode" { 10 } else { 0 };
        let storage = publish_device(
            background,
            &mut client,
            vec![whole(
                tensor(key(name), "kv", 0, 0, Sharing::Private),
                bytes as u64,
            )],
            &[(record(gpu, bytes), &vec![0; bytes])],
        )
        .remove(0);
        let location = Location::Device {
            gpu: gpu.uuid().unwrap().0,
        };
        place_kv(
            &mut client,
            (group, memory, part),
            key(name),
            (offset, heads),
            location,
        );
        DeviceRank {
            _client: client,
            storage,
        }
    }

    /// The bytes a rank of `heads` heads from `offset` holds once pages were written into
    /// `units` ([`write_pages`]).
    fn pages(units: &[u32], (offset, heads): (u32, u32)) -> Vec<u8> {
        let file = memfd(&vec![0; kv_bytes() as usize]);
        write_pages(&file, units, (offset, heads));
        read(&file, 0, kv_bytes() as usize)
    }

    /// Whether the decode ranks' GPU storage holds the two pages in `units`, each rank its own
    /// head, with the planes' flags set.
    fn assert_imported(background: &Background, decode: &[&DeviceRank], units: &[u32]) {
        for (head, rank) in decode.iter().enumerate() {
            let held = device_bytes(background, rank.storage.device());
            assert_eq!(
                held[..kv_bytes() as usize],
                pages(units, (head as u32, 1)),
                "decode rank {head} holds its head of both pages"
            );
        }
    }

    /// The import of the two lent pages into owner 2's positions 0 and 1, over `transport`
    /// between two hosts.
    fn import(lender: Lender, transport: Transport) -> Request {
        let code = match transport {
            Transport::Nixl => ::storage::runtime::TransportCode(0),
            Transport::Mooncake => ::storage::runtime::TransportCode(1),
        };
        Request::Import {
            owner: OwnerId(2),
            tables: vec![(KV, 0, 2)],
            lender,
            follow: false,
            transport: code,
            trace: 0,
        }
    }

    /// Two replicas of one engine on one server: the prefill rank on the first GPU, the two
    /// decode ranks on the next two. The decode scheduler imports the two pages the prefill
    /// scheduler lent on this host's Transfer Server.
    fn on_one_host(background: &Background) {
        import_on_one_host(background, &gpu_server(&[], None));
    }

    /// The scenario of [`on_one_host`] on `server`, whose Transfer Server copies on the GPUs the
    /// driver shows; the trace's case replays it (`super::super::trace`). The import ends the
    /// lend: another import of it fails at once.
    pub(crate) fn import_on_one_host(background: &Background, server: &Running) {
        let [first, second, third] = gpus::<3>();
        let claim = peer_head(&server.socket)
            .claim(
                Claimant::Head,
                0,
                vec![scope("prefill", 0), scope("decode", 1), scope("decode", 2)],
                Vec::new(),
            )
            .unwrap();
        let prefill = device_rank(
            background,
            &server.socket,
            claim,
            ("prefill", 0, "gpu0", 0),
            first,
            (0, HEADS),
        );
        let decode = [
            device_rank(
                background,
                &server.socket,
                claim,
                ("decode", 1, "gpu1", 0),
                second,
                (0, 1),
            ),
            device_rank(
                background,
                &server.socket,
                claim,
                ("decode", 2, "gpu1", 1),
                third,
                (1, 1),
            ),
        ];

        let mut engine = engine_head(&server.socket, 0, claim);
        let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
        let mut schedulers = Scheduler::all(&opened, descriptors);
        let lender = lend_two_pages(&mut schedulers, &opened, |units| {
            upload(
                background,
                prefill.storage.device(),
                &pages(units, (0, HEADS)),
            );
        });
        let units = imported_units(schedulers[1].ask(import(lender.clone(), Transport::Nixl)));
        assert_imported(background, &[&decode[0], &decode[1]], &units);

        let mut again = import(lender, Transport::Nixl);
        if let Request::Import { tables, .. } = &mut again {
            *tables = vec![(KV, 2, 2)];
        }
        assert_eq!(schedulers[1].ask(again), Completion::Failed);
    }

    #[test]
    #[ignore = "[hw:gpu4] requires three CUDA devices whose copy engines address each other"]
    fn an_import_reads_lent_pages_from_one_gpu_into_two_and_reshards_them() {
        platform::background::run(platform::Admission::Immediate, |background| {
            on_one_host(background);
        });
    }

    /// A rank of `group` on `gpu` holding a hybrid model's units (`hybrid_kv_layout`): its head
    /// `part` of the attention pages and its own bytes of each recurrent-state block, placed in
    /// its group's `memory` as part `part`.
    fn hybrid_rank(
        background: &Background,
        socket: &Path,
        claim: Claim,
        (group, number, memory, part): (&str, u32, &str, u32),
        gpu: DeviceId,
    ) -> DeviceRank {
        let mut client = rank(socket, group, number, claim);
        let granularity = DeviceAllocation::granularity(background, gpu).unwrap();
        let bytes = (kv_bytes() as usize).div_ceil(granularity) * granularity;
        let name = 60 + number as u8 + if group == "decode" { 10 } else { 0 };
        let storage = publish_device(
            background,
            &mut client,
            vec![whole(
                tensor(key(name), "kv", 0, 0, Sharing::Private),
                bytes as u64,
            )],
            &[(record(gpu, bytes), &vec![0; bytes])],
        )
        .remove(0);
        let location = Location::Device {
            gpu: gpu.uuid().unwrap().0,
        };
        client
            .place(
                arena(group, 0),
                memory.into(),
                part,
                kv_runs(key(name), location),
                Some(hybrid_kv_layout(part, 1)),
            )
            .unwrap();
        DeviceRank {
            _client: client,
            storage,
        }
    }

    /// A hybrid model's handoff imports the lent recurrent-state block beside the attention
    /// pages, both in the KV region, through one copy manifest: the pages by their heads, and the
    /// state block, the rank's own bytes, from the lender's rank of each part into the importer's
    /// rank of the same part. Each replica holds two parts of one head each, on a GPU of its own.
    #[test]
    #[ignore = "[hw:gpu4] requires four CUDA devices whose copy engines address each other"]
    fn an_import_copies_a_lent_recurrent_state_block_from_the_rank_of_its_part() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let [first, second, third, fourth] = gpus::<4>();
            let server = gpu_server(&[], None);
            let claim = peer_head(&server.socket)
                .claim(
                    Claimant::Head,
                    0,
                    vec![
                        scope("prefill", 0),
                        scope("prefill", 3),
                        scope("decode", 1),
                        scope("decode", 2),
                    ],
                    Vec::new(),
                )
                .unwrap();
            let lenders = [
                hybrid_rank(
                    background,
                    &server.socket,
                    claim,
                    ("prefill", 0, "gpu0", 0),
                    first,
                ),
                hybrid_rank(
                    background,
                    &server.socket,
                    claim,
                    ("prefill", 3, "gpu0", 1),
                    second,
                ),
            ];
            let importers = [
                hybrid_rank(
                    background,
                    &server.socket,
                    claim,
                    ("decode", 1, "gpu1", 0),
                    third,
                ),
                hybrid_rank(
                    background,
                    &server.socket,
                    claim,
                    ("decode", 2, "gpu1", 1),
                    fourth,
                ),
            ];

            let mut engine = engine_head(&server.socket, 0, claim);
            let (opened, descriptors) = engine.open_pool(hybrid_layout(0)).unwrap();
            let mut schedulers = Scheduler::all(&opened, descriptors);
            schedulers[0].contexts(vec![KV, STATE]);

            // The prefill's owner holds two pages and the state block, which its ranks wrote, each
            // part of the block its own bytes, and lends them.
            attach(&mut schedulers[0], 1, PREFILL);
            let placed = schedulers[0]
                .grow(1, PREFILL, 1, 128)
                .expect("the arena has room");
            let pages: Vec<u32> = placed
                .iter()
                .filter(|(of, ..)| *of == KV)
                .flat_map(|(.., pages)| pages.iter().map(unit))
                .collect();
            // The state's live page, at position 0 (the grow also places the checkpoints of the
            // block boundaries it crosses, which the import does not bring).
            let states: Vec<u32> = placed
                .iter()
                .filter(|(of, at, _)| *of == STATE && *at == 0)
                .flat_map(|(.., pages)| pages.iter().map(unit))
                .collect();
            let [state] = states[..] else {
                panic!("the state's live page is one page: {states:?}");
            };
            let block = |part: u32| -> Vec<u8> {
                (0..STATE_BYTES)
                    .map(|byte| state_byte(part, byte))
                    .collect()
            };
            // A rank's bytes: its head of the pages, and its part of the state block in its unit.
            let held = |part: u32, units: &[u32], state: u32| -> Vec<u8> {
                let file = memfd(&vec![0; kv_bytes() as usize]);
                write_pages(&file, units, (part, 1));
                let mut bytes = read(&file, 0, kv_bytes() as usize);
                let at = (u64::from(state) * PART) as usize;
                bytes[at..at + STATE_BYTES as usize].copy_from_slice(&block(part));
                bytes
            };
            for (part, lender) in (0..).zip(&lenders) {
                upload(
                    background,
                    lender.storage.device(),
                    &held(part, &pages, state),
                );
            }
            let lend = Request::Lend {
                owner: OwnerId(1),
                lease: 60_000_000_000,
                after: Vec::new(),
            };
            assert_eq!(schedulers[0].ask(lend), Completion::Done);
            let lender = Lender {
                endpoint: None,
                session: opened.session,
                owner: OwnerId(1),
            };
            attach_decode(&mut schedulers[1]);

            let import = Request::Import {
                owner: OwnerId(2),
                tables: vec![(KV, 0, 2), (STATE, 0, 1)],
                lender,
                follow: false,
                transport: ::storage::runtime::transport_code(Transport::Nixl),
                trace: 0,
            };
            let Completion::Imported { pages } = schedulers[1].ask(import) else {
                panic!("the import failed");
            };
            let imported = pages
                .iter()
                .find(|page| page.bytes == STATE_BYTES)
                .map(unit)
                .expect("the import holds the state block");
            let kv: Vec<u32> = pages
                .iter()
                .filter(|page| page.bytes == PART)
                .map(unit)
                .collect();
            for (part, importer) in (0..).zip(&importers) {
                let bytes = device_bytes(background, importer.storage.device());
                assert_eq!(
                    bytes[..kv_bytes() as usize],
                    held(part, &kv, imported),
                    "decode part {part} holds its head of the pages and the lender's part {part} of \
                     the block"
                );
            }
        });
    }

    /// The prefill replica's engine and rank on one server, its rank on the first GPU; the decode
    /// replica's engine and its two ranks on another, on the next two GPUs. The decode server's
    /// Transfer Server reads the prefill server's GPU storage over `transport`.
    fn across_servers(background: &Background, transport: Transport) {
        let [first, second, third] = gpus::<3>();
        let lending = gpu_server(&[transport], None);
        let importing = gpu_server(&[transport], None);
        let lending_claim = peer_head(&lending.socket)
            .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
            .unwrap();
        let importing_claim = peer_head(&importing.socket)
            .claim(
                Claimant::Head,
                0,
                vec![scope("decode", 1), scope("decode", 2)],
                Vec::new(),
            )
            .unwrap();
        let prefill = device_rank(
            background,
            &lending.socket,
            lending_claim,
            ("prefill", 0, "gpu0", 0),
            first,
            (0, HEADS),
        );
        let decode = [
            device_rank(
                background,
                &importing.socket,
                importing_claim,
                ("decode", 1, "gpu1", 0),
                second,
                (0, 1),
            ),
            device_rank(
                background,
                &importing.socket,
                importing_claim,
                ("decode", 2, "gpu1", 1),
                third,
                (1, 1),
            ),
        ];

        let mut lending_engine = engine_head(&lending.socket, 0, lending_claim);
        let (lending_opened, descriptors) = lending_engine.open_pool(layout(0)).unwrap();
        let mut lending_schedulers = Scheduler::all(&lending_opened, descriptors);
        let mut importing_engine = engine_head(&importing.socket, 0, importing_claim);
        let (importing_opened, descriptors) = importing_engine.open_pool(layout(0)).unwrap();
        let mut importing_schedulers = Scheduler::all(&importing_opened, descriptors);

        let mut both = [lending_schedulers.remove(0), importing_schedulers.remove(1)];
        let mut lender = lend_two_pages(&mut both, &lending_opened, |units| {
            upload(
                background,
                prefill.storage.device(),
                &pages(units, (0, HEADS)),
            );
        });
        lender.endpoint = Some(lending.tcp.clone());
        let [_lending_scheduler, mut decode_scheduler] = both;
        let units = imported_units(decode_scheduler.ask(import(lender, transport)));
        assert_imported(background, &[&decode[0], &decode[1]], &units);
        assert!(matches!(
            decode_scheduler.ask(Request::Release {
                owner: OwnerId(2),
                class: KV,
                at: 0,
                count: 2,
                after: Vec::new(),
            }),
            Completion::Done
        ));
    }

    #[test]
    #[ignore = "[hw:gpu4] requires three CUDA devices, the NIXL package and a usable RDMA port"]
    fn an_import_reads_a_lend_in_another_server_s_gpu_through_nixl() {
        platform::background::run(platform::Admission::Immediate, |background| {
            across_servers(background, Transport::Nixl);
        });
    }

    #[test]
    #[ignore = "[hw:gpu4] requires three CUDA devices, Mooncake Transfer Engine and a usable RDMA port"]
    fn an_import_reads_a_lend_in_another_server_s_gpu_through_the_transfer_engine() {
        platform::background::run(platform::Admission::Immediate, |background| {
            across_servers(background, Transport::Mooncake);
        });
    }

    /// The environment variable that names the second host of the cases across two hosts: any
    /// ssh destination (an alias from `~/.ssh/config`, a host name, or an address) that mounts
    /// this repository at the same path and has the GPUs, RDMA ports, and transport package the
    /// case names. Each host's server states the address the other reaches it at, whatever the
    /// two hosts' names ([`toward_peer`], the lending half's ssh connection).
    const PEER_HOST: &str = "HLSE_PEER_HOST";

    /// The environment variable [`lending_host`] sets on the second host so
    /// [`the_lending_half_of_a_handoff_across_hosts`] calibrates only the transport the running
    /// case exercises (allowing NIXL-only hosts to pass NIXL cases without Mooncake installed).
    const PEER_TRANSPORT: &str = "HLSE_HANDOFF_TRANSPORT";

    fn transport_name(transport: Transport) -> &'static str {
        match transport {
            Transport::Nixl => "nixl",
            Transport::Mooncake => "mooncake",
        }
    }

    fn peer_transports() -> Vec<Transport> {
        match std::env::var(PEER_TRANSPORT) {
            Ok(name) if name == "nixl" => vec![Transport::Nixl],
            Ok(name) if name == "mooncake" => vec![Transport::Mooncake],
            Ok(other) => panic!("unknown {PEER_TRANSPORT} value {other:?}"),
            Err(std::env::VarError::NotPresent) => vec![Transport::Nixl, Transport::Mooncake],
            Err(error) => panic!("reading {PEER_TRANSPORT}: {error}"),
        }
    }

    /// The second host's half of the handoff cases across two hosts ([`across_hosts`]), which
    /// they run there as this case of this test executable: a server other hosts reach, whose
    /// prefill rank on the first GPU lends two pages, calibrated for the transport stated in
    /// [`PEER_TRANSPORT`] (or both transports when unset). It states the lend on its standard
    /// output, `lent ENDPOINT SESSION OWNER`, and holds it until its standard input ends.
    #[test]
    #[ignore = "[hw:helper] the second host's half of the handoff cases across two hosts, invoked by an_import_reads_a_lend_on_another_host_through_nixl"]
    fn the_lending_half_of_a_handoff_across_hosts() {
        platform::background::run(platform::Admission::Immediate, |background| {
            use std::io::{Read as _, Write as _};

            let [first] = gpus::<1>();
            // This host as the first host reached it, its ssh connection's server address.
            let connection = std::env::var("SSH_CONNECTION")
                .expect("the lending half runs over the first host's ssh connection");
            let this_host = connection
                .split_whitespace()
                .nth(2)
                .expect("an ssh connection states its server's address")
                .to_owned();
            let transports = peer_transports();
            let lending = gpu_server(&transports, Some(&this_host));
            let claim = peer_head(&lending.socket)
                .claim(Claimant::Head, 0, vec![scope("prefill", 0)], Vec::new())
                .unwrap();
            let prefill = device_rank(
                background,
                &lending.socket,
                claim,
                ("prefill", 0, "gpu0", 0),
                first,
                (0, HEADS),
            );
            let mut engine = engine_head(&lending.socket, 0, claim);
            let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
            let mut schedulers = Scheduler::all(&opened, descriptors);
            let lender = lend_pages(&mut schedulers[0], &opened, |units| {
                upload(
                    background,
                    prefill.storage.device(),
                    &pages(units, (0, HEADS)),
                );
            });

            let mut out = std::io::stdout().lock();
            writeln!(
                out,
                "lent {} {} {}",
                lending.tcp, lender.session, lender.owner.0
            )
            .unwrap();
            out.flush().unwrap();
            drop(out);
            let mut rest = Vec::new();
            std::io::stdin().read_to_end(&mut rest).unwrap();
        });
    }

    /// The second host's half, run there over ssh, which ends with its standard input.
    struct LendingHost {
        child: std::process::Child,
    }

    impl Drop for LendingHost {
        fn drop(&mut self) {
            drop(self.child.stdin.take());
            if self.child.wait().is_err() {
                let _ = self.child.kill();
            }
        }
    }

    /// The address of this host the second host ([`PEER_HOST`], any ssh destination including
    /// `~/.ssh/config` aliases) reaches it at: the client address recorded in `SSH_CONNECTION`
    /// when ssh connects to `PEER_HOST`.
    fn toward_peer() -> String {
        use std::process::Command;

        let peer =
            std::env::var(PEER_HOST).unwrap_or_else(|_| panic!("{PEER_HOST} names no second host"));
        let output = Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "LogLevel=ERROR",
                &peer,
                "printenv",
                "SSH_CONNECTION",
            ])
            .output()
            .unwrap_or_else(|error| panic!("running ssh to {peer} failed: {error}"));
        assert!(
            output.status.success(),
            "ssh to {peer} failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let connection = String::from_utf8(output.stdout)
            .unwrap_or_else(|error| panic!("SSH_CONNECTION from {peer} is not UTF-8: {error}"));
        connection
            .split_whitespace()
            .next()
            .unwrap_or_else(|| panic!("{peer} returned an empty SSH_CONNECTION: {connection:?}"))
            .to_owned()
    }

    /// Starts [`the_lending_half_of_a_handoff_across_hosts`] on the second host ([`PEER_HOST`])
    /// configured for `transport` and returns it with the lend it states.
    fn lending_host(transport: Transport) -> (LendingHost, Lender) {
        use std::io::BufRead as _;
        use std::process::{Command, Stdio};

        let peer =
            std::env::var(PEER_HOST).unwrap_or_else(|_| panic!("{PEER_HOST} names no second host"));
        let executable = std::env::current_exe().unwrap();
        let directory = std::env::current_dir().unwrap();
        let remote = format!(
            "cd {} && {PEER_TRANSPORT}={} {} handoff::device::the_lending_half_of_a_handoff_across_hosts \
             --exact --ignored --nocapture --test-threads 1",
            directory.display(),
            transport_name(transport),
            executable.display()
        );
        let mut child = Command::new("ssh")
            .args(["-o", "BatchMode=yes", &peer, &remote])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let stdout = child.stdout.take().unwrap();
        let host = LendingHost { child };
        for line in std::io::BufReader::new(stdout).lines() {
            let line = line.unwrap();
            // The test harness states the case's name on the same line before the case's own
            // output.
            let Some((_, lent)) = line.split_once("lent ") else {
                continue;
            };
            let [endpoint, session, owner] = lent.split(' ').collect::<Vec<_>>()[..] else {
                panic!("{peer} stated the lend as {line:?}");
            };
            let lender = Lender {
                endpoint: Some(endpoint.to_owned()),
                session: session.parse().unwrap(),
                owner: OwnerId(owner.parse().unwrap()),
            };
            return (host, lender);
        }
        panic!("the lending half on {peer} ended before it lent");
    }

    /// The decode replica's engine and its two ranks on this host's first two GPUs; the prefill
    /// replica's engine and rank on the second host ([`lending_host`]). This host's Transfer
    /// Server reads the second host's GPU storage over `transport` through their RDMA ports.
    fn across_hosts(background: &Background, transport: Transport) {
        let [first, second] = gpus::<2>();
        let importing = gpu_server(&[transport], Some(&toward_peer()));
        let claim = peer_head(&importing.socket)
            .claim(
                Claimant::Head,
                0,
                vec![scope("decode", 1), scope("decode", 2)],
                Vec::new(),
            )
            .unwrap();
        let decode = [
            device_rank(
                background,
                &importing.socket,
                claim,
                ("decode", 1, "gpu1", 0),
                first,
                (0, 1),
            ),
            device_rank(
                background,
                &importing.socket,
                claim,
                ("decode", 2, "gpu1", 1),
                second,
                (1, 1),
            ),
        ];
        let mut engine = engine_head(&importing.socket, 0, claim);
        let (opened, descriptors) = engine.open_pool(layout(0)).unwrap();
        let mut decode_scheduler = Scheduler::all(&opened, descriptors).remove(1);
        attach_decode(&mut decode_scheduler);

        let (lending, lender) = lending_host(transport);
        let started = std::time::Instant::now();
        let units = imported_units(decode_scheduler.ask(import(lender, transport)));
        eprintln!("{transport:?} read across hosts in {:?}", started.elapsed());
        assert_imported(background, &[&decode[0], &decode[1]], &units);
        drop(lending);
    }

    #[test]
    #[ignore = "[hw:mnnvl-2node] requires a second host (HLSE_PEER_HOST), two CUDA devices on each, NIXL and RDMA ports"]
    fn an_import_reads_a_lend_on_another_host_through_nixl() {
        platform::background::run(platform::Admission::Immediate, |background| {
            across_hosts(background, Transport::Nixl);
        });
    }

    #[test]
    #[ignore = "[hw:mnnvl-2node] requires a second host (HLSE_PEER_HOST), two CUDA devices on each, Mooncake Transfer Engine and RDMA ports"]
    fn an_import_reads_a_lend_on_another_host_through_the_transfer_engine() {
        platform::background::run(platform::Admission::Immediate, |background| {
            across_hosts(background, Transport::Mooncake);
        });
    }
}
