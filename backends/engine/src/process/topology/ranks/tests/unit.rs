mod buckets_unit {
    use crate::process::topology::ranks::model::tier_refusal;

    /// A deployment whose stated token tier is longer than its model is refused before weights,
    /// and the refusal names all three figures: the option, the size it states and the bound.
    #[test]
    fn a_stated_prefill_tier_above_the_model_is_refused_naming_all_three_figures() {
        let refusal = tier_refusal(&[256, 512, 1024], 512)
            .expect("a stated prefill tier above the model was accepted");

        assert!(
            refusal.contains("cuda_graph_config.prefill_token_sizes"),
            "the option is not named: {refusal}"
        );
        assert!(
            refusal.contains("states 1024"),
            "the stated figure is not named: {refusal}"
        );
        assert!(
            refusal.contains("above the 512 that max_model_len admits"),
            "the captured figure or its key is not named: {refusal}"
        );
    }

    /// A deployment whose stated decode tiers exceed its request bound still starts: that bound
    /// sizes a batch, nothing checks a policy against it, and the limit moves in place.
    #[test]
    fn a_stated_decode_tier_above_the_request_bound_is_not_refused() {
        assert_eq!(
            tier_refusal(&[], 4096),
            None,
            "an empty prefill tier list was refused"
        );
        // And a zero in stated buckets is a size of nothing, not a refusal.
        assert_eq!(
            tier_refusal(&[0, 4, 512], 512),
            None,
            "a zero in stated prefill buckets was refused"
        );
    }
}

mod profile_share_unit {
    use std::sync::Arc;

    use crate::process::topology::ranks::load::{LeadGuard, ProfileShare};

    #[test]
    fn profile_share_broadcasts_to_followers_and_wakes_on_early_lead_drop() {
        let share = Arc::new(ProfileShare::<String>::new());
        let followers: Vec<_> = (0..3)
            .map(|_| {
                let share = Arc::clone(&share);
                std::thread::spawn(move || share.wait())
            })
            .collect();
        let guard = LeadGuard::new(Arc::clone(&share));
        guard.complete("shared-profile".to_owned());
        for handle in followers {
            assert_eq!(handle.join().unwrap().as_deref(), Ok("shared-profile"));
        }

        // Dropping LeadGuard without calling complete must wake waiting followers with an error.
        let aborted = Arc::new(ProfileShare::<String>::new());
        let waiting = {
            let aborted = Arc::clone(&aborted);
            std::thread::spawn(move || aborted.wait())
        };
        let guard = LeadGuard::new(Arc::clone(&aborted));
        drop(guard);
        assert!(waiting.join().unwrap().is_err());
    }
}

mod selection_roots_unit {
    use std::path::Path;

    use crate::parallel::HostGroup;
    use crate::process::topology::ranks::load::{SelectionRoots, share_selections};

    /// Runs [`share_selections`] on a group of two members of this process, each stating itself
    /// a process of its own on one host with `writable[member]` as its writable root; returns
    /// each member's outcome, its error's message on a refusal.
    fn share(writable: [&Path; 2]) -> Vec<Result<(), String>> {
        let members = HostGroup::local(2).unwrap();
        std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|member| {
                    let own = SelectionRoots {
                        host: "host".to_owned(),
                        process: 100 + member.rank() as u32,
                        roots: Some((Vec::new(), writable[member.rank()].to_path_buf())),
                    };
                    scope.spawn(move || {
                        share_selections(&member, own).map_err(|error| format!("{error:#}"))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }

    /// Processes that record in one directory start: each sees the file member 0 created there.
    #[test]
    fn processes_sharing_one_root_start() {
        let root = tempfile::tempdir().unwrap();

        assert_eq!(share([root.path(), root.path()]), vec![Ok(()), Ok(())]);
    }

    /// Processes that record in different directories would each keep their own first choice, so
    /// every member refuses the group, naming every member's root.
    #[test]
    fn processes_with_different_roots_are_refused_naming_each_root() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();

        for outcome in share([first.path(), second.path()]) {
            let refusal = outcome.expect_err("processes with different roots started");
            for root in [first.path(), second.path()] {
                assert!(
                    refusal.contains(&root.display().to_string()),
                    "{} is not named: {refusal}",
                    root.display()
                );
            }
        }
    }

    /// Processes without selection roots (including member 0) broadcast an empty mark name rather
    /// than failing the broadcast collective, and every member reports the refusal naming all
    /// members.
    #[test]
    fn processes_without_selection_roots_are_refused_naming_each_member() {
        let members = HostGroup::local(2).unwrap();
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|member| {
                    let own = SelectionRoots {
                        host: "host".to_owned(),
                        process: 200 + member.rank() as u32,
                        roots: None,
                    };
                    scope.spawn(move || {
                        share_selections(&member, own).map_err(|error| format!("{error:#}"))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        });

        for outcome in outcomes {
            let refusal = outcome.expect_err("processes without selection roots started");
            assert!(
                refusal.contains("no selection roots"),
                "missing root refusal reason: {refusal}"
            );
            assert!(
                !refusal.contains("the broadcast root must supply its value"),
                "broadcast root must send empty slice when member 0 has no root: {refusal}"
            );
        }
    }
}

mod widest_unit {
    use std::num::{NonZeroU32, NonZeroUsize};

    use proto::config::{CudaGraphConfig, EngineConfig};

    use crate::process::topology::ranks::model::{graph_buckets, widest_buckets};
    use crate::runner::buckets::Buckets;

    /// The deployment of `testkit::serving::launch` (four request slots, a longest sequence of
    /// 64, decodes of one and two rows, prefills of 16 and 32 tokens) with a step budget of
    /// `budget` tokens.
    fn config(budget: Option<usize>) -> EngineConfig {
        let mut config = testkit::serving::launch().engine_config;
        config.max_num_batched_tokens = budget.and_then(NonZeroUsize::new);
        config
    }

    fn ladder(sizes: &[u32]) -> Option<Vec<NonZeroU32>> {
        Some(
            sizes
                .iter()
                .filter_map(|size| NonZeroU32::new(*size))
                .collect(),
        )
    }

    /// The buckets `config`'s runner plans under decodes of `decode` rows and prefills of
    /// `prefill` tokens, each verification carrying `drafts` drafts.
    fn planned(config: &EngineConfig, decode: &[u32], prefill: &[u32], drafts: u32) -> Buckets {
        let options = config.graph_options();
        let cuda_graph = CudaGraphConfig {
            decode_batch_sizes: ladder(decode),
            prefill_token_sizes: ladder(prefill),
        };
        graph_buckets(
            config,
            &cuda_graph,
            drafts,
            &options.builtins,
            options.package.as_deref(),
        )
        .unwrap()
    }

    /// The runner's region is sized at the start for the widest step the deployment's options
    /// allow, so every bucket a kernel generation within those options captures (other decode
    /// and prefill ladders, at the epoch's speculative width) is no wider, in rows or tokens,
    /// than a widest bucket of its function: its forward's peak fits the region the start
    /// profiled, and the generation plans and captures in it rather than asking for room.
    #[test]
    fn every_bucket_a_generation_within_the_options_captures_fits_the_widest() {
        let drafts = 2;
        for budget in [None, Some(48)] {
            let config = config(budget);
            let serving = planned(&config, &[1, 2], &[16, 32], drafts);
            let options = config.graph_options();
            let widest = widest_buckets(
                &config,
                &serving,
                drafts,
                &options.builtins,
                options.package.as_deref(),
                None,
            )
            .unwrap();

            // An unstated budget is the widest prefill tier the serving buckets capture.
            let tokens = budget.map_or(32, |budget| u32::try_from(budget).unwrap());
            let rows = u32::try_from(config.max_running_requests.get()).unwrap();
            assert!(
                widest
                    .iter()
                    .any(|bucket| bucket.is_prefill() && bucket.tokens == tokens),
                "no widest prefill of the {tokens}-token budget: {widest:?}"
            );
            assert!(
                widest
                    .iter()
                    .any(|bucket| !bucket.is_prefill() && bucket.rows == rows),
                "no widest step of the {rows} running requests: {widest:?}"
            );

            let generations: [(&[u32], &[u32]); 3] = [
                (&[1, 2, 3, 4], &[8, 16, 32]),
                (&[4], &[tokens]),
                (&[1], &[16]),
            ];
            for (decode, prefill) in generations {
                for bucket in planned(&config, decode, prefill, drafts).iter() {
                    assert!(
                        widest.iter().any(|wide| wide.function == bucket.function
                            && wide.rows >= bucket.rows
                            && wide.tokens >= bucket.tokens),
                        "under budget {budget:?}, the bucket {bucket:?} of decodes {decode:?} \
                         and prefills {prefill:?} is wider than every widest bucket {widest:?}"
                    );
                }
            }
        }
    }

    /// Under an expert union whose serving prefill chunk (`512`) is narrower than the deployment's
    /// `max_num_batched_tokens` (`16384`), `widest_peaks` must size the meta union member from the
    /// widened `ModelRunner` (`exchange_capacity() == 16384`) rather than the serving runner
    /// (`exchange_capacity() == 512`), so `widest.runner(..., member) -> join_union` accepts the
    /// widest buckets instead of rejecting `512 < 16384`.
    #[test]
    fn widest_peaks_shapes_expert_union_member_for_widest_buckets_when_chunk_is_smaller() {
        use std::sync::{Arc, OnceLock};

        use ops::family::ExpertShape;
        use platform::DeviceId;
        use weights::DType;

        use crate::parallel::HostGroup;
        use crate::process::topology::ranks::ModelRunner;
        use crate::process::topology::ranks::load::{Members, join_hook, widest_runner};

        let mut launch = testkit::serving::launch();
        launch.engine_config.model.max_model_len = 16_384;
        launch.engine_config.max_num_batched_tokens = NonZeroUsize::new(16_384);
        launch.engine_config.cuda_graph = CudaGraphConfig {
            decode_batch_sizes: ladder(&[1, 2, 4]),
            prefill_token_sizes: ladder(&[512]),
        };
        launch.engine_config.scheduler.chunked_prefill_size = NonZeroUsize::new(512);
        launch.engine_config.scheduler.max_num_batched_tokens = 16_384;
        launch.engine_config.parallel.data_parallel_size = NonZeroUsize::new(2).unwrap();
        launch.engine_config.moe.expert_parallel = true;

        let mut group0 = launch.engine_config.parallel.worker_groups[0].clone();
        group0.id.0 = "dp-0".to_owned();
        let mut group1 = group0.clone();
        group1.id.0 = "dp-1".to_owned();
        launch.engine_config.parallel.worker_groups = vec![group0, group1];
        launch.devices = vec![0, 1];
        launch.world_size = 2;

        let model_runner = ModelRunner::of(&launch, None).unwrap();
        let rank_runners = model_runner.ranks().unwrap();
        assert_eq!(rank_runners.len(), 2);
        let rank_runner = &rank_runners[0];

        assert_eq!(rank_runner.exchange_capacity(), 512);
        let widest = widest_runner(rank_runner)
            .expect("chunk 512 < max_num_batched_tokens 16384 must construct a widest runner");
        assert_eq!(widest.exchange_capacity(), 16_384);
        assert!(
            widest_runner(&widest).is_none(),
            "a runner already holding its widest buckets needs no separate widest profile"
        );
        let (_, widest_tokens) = widest.buckets().bounds();
        assert_eq!(widest_tokens, 16_384);

        let experts = ExpertShape {
            experts: 8,
            hidden: 64,
            intermediate: 128,
            top: 2,
        };
        let groups = HostGroup::local(2).unwrap();
        let group = Arc::new(groups.into_iter().next().unwrap());
        let targets: Members = Arc::new(OnceLock::new());

        // Building the union member on the serving runner produces capacity 512 < 16384, which
        // `join_union` rejects when profiling `widest`.
        let serving_member = rank_runner
            .union_member_for(
                (DeviceId(0), 148),
                Some(experts),
                DType::BF16,
                Arc::clone(&group),
                join_hook(Arc::clone(&group), Arc::clone(&targets), 0),
            )
            .unwrap()
            .expect("expert-union rank constructs a union member");
        assert_eq!(serving_member.capacity(), 512);
        assert!(serving_member.capacity() < widest_tokens);

        // Building the union member on `widest` (as `widest_peaks` now does) matches the widest
        // buckets' 16384-token bound so `join_union` succeeds.
        let widest_member = widest
            .union_member_for(
                (DeviceId(0), 148),
                Some(experts),
                DType::BF16,
                Arc::clone(&group),
                join_hook(group, targets, 0),
            )
            .unwrap()
            .expect("widest expert-union runner constructs a union member");
        assert_eq!(widest_member.capacity(), 16_384);
        assert!(widest_member.capacity() >= widest_tokens);
    }

    /// A tensor-parallel serving group (`TP=2` attention) beside dedicated `role = "experts"`
    /// workers in one in-process expert union places attention ranks with their exact TP split and
    /// tensor communicator while dedicated expert ranks hold `world_size = 1`, `tensor = (1, 0)`,
    /// and participate in host consensus with `member = None`; pure single-rank unions (`DEP`)
    /// still produce `parallel_groups() == None`.
    #[test]
    fn tensor_parallel_attention_coexists_with_dedicated_expert_union() {
        use proto::config::{
            BlockConfig, DeviceKind, WorkerGroupConfig, WorkerGroupId, WorkerGroupRole, WorkerRank,
        };

        use crate::process::topology::ranks::ModelRunner;

        let mut launch = testkit::serving::launch();
        let host = launch.host.clone();
        launch.engine_config.parallel.tensor_parallel_size = NonZeroUsize::new(2).unwrap();
        launch.engine_config.parallel.data_parallel_size = NonZeroUsize::new(1).unwrap();
        launch.engine_config.moe.expert_parallel = true;
        launch.engine_config.parallel.worker_groups = vec![
            WorkerGroupConfig {
                id: WorkerGroupId("attention".to_owned()),
                role: WorkerGroupRole::Model,
                copies: 1,
                ranks: vec![
                    WorkerRank {
                        host: host.clone(),
                        device: DeviceKind::Cuda.rank_device(0),
                    },
                    WorkerRank {
                        host: host.clone(),
                        device: DeviceKind::Cuda.rank_device(1),
                    },
                ],
                blocks: [(
                    proto::config::DEFAULT_BLOCK.to_owned(),
                    BlockConfig {
                        tensor_parallel_size: 2,
                        ..BlockConfig::parallel(vec![0, 1])
                    },
                )]
                .into_iter()
                .collect(),
                queue_depth: 2,
                mem_fraction_static: None,
            },
            WorkerGroupConfig {
                id: WorkerGroupId("experts".to_owned()),
                role: WorkerGroupRole::Experts,
                copies: 1,
                ranks: vec![
                    WorkerRank {
                        host: host.clone(),
                        device: DeviceKind::Cuda.rank_device(2),
                    },
                    WorkerRank {
                        host: host.clone(),
                        device: DeviceKind::Cuda.rank_device(3),
                    },
                ],
                blocks: Default::default(),
                queue_depth: 2,
                mem_fraction_static: None,
            },
        ];
        launch.devices = vec![0, 1, 2, 3];
        launch.world_size = 4;

        let model_runner = ModelRunner::of(&launch, None).unwrap();
        let runners = model_runner
            .ranks()
            .expect("TP=2 + dedicated experts resolves");
        assert_eq!(runners.len(), 4);

        // Ranks 0..2: TP=2 attention ranks participating in the tensor communicator and union 0..2.
        for (i, runner) in runners[..2].iter().enumerate() {
            assert_eq!(runner.world_size(), 2);
            assert_eq!(runner.union(), Some((4, i as u32)));
            let split = runner.text_split().unwrap();
            assert_eq!((split.tensor.parts, split.tensor.index), (2, i as u32));
            assert_eq!((split.experts.parts, split.experts.index), (2, 0));
            let pg = runner
                .parallel_groups()
                .unwrap()
                .expect("TP attention ranks form a tensor communicator");
            assert_eq!(pg.groups, vec![vec![0, 1]]);
            assert_eq!(pg.member, Some((0, i)));
        }

        // Ranks 2..4: dedicated expert ranks (`world_size = 1`, `tensor = (1, 0)`, `member = None`).
        for (i, runner) in runners[2..].iter().enumerate() {
            assert_eq!(runner.world_size(), 1);
            assert_eq!(runner.union(), Some((4, (i + 2) as u32)));
            let split = runner.text_split().unwrap();
            assert_eq!((split.tensor.parts, split.tensor.index), (1, 0));
            assert_eq!((split.experts.parts, split.experts.index), (2, i as u32));
            let pg = runner
                .parallel_groups()
                .unwrap()
                .expect("dedicated expert ranks join host communicator consensus");
            assert_eq!(pg.groups, vec![vec![0, 1]]);
            assert_eq!(pg.member, None);
        }

        // Every member of the expert union also emits the `Axis::Experts` collective covering the
        // union's ranks so models can reserve symmetric memory and launch collectives along it.
        for (i, runner) in runners.iter().enumerate() {
            let bc = runner.block_collectives().unwrap();
            assert_eq!(bc.len(), 1);
            assert_eq!(bc[0].block, proto::config::DEFAULT_BLOCK);
            assert_eq!(bc[0].axis, hlse::mesh::Axis::Experts);
            assert_eq!(bc[0].collective.groups, vec![vec![0, 1, 2, 3]]);
            assert_eq!(bc[0].collective.member, Some((0, i)));
        }

        // Misordered groups (`experts` before `attention`) are rejected explicitly.
        let mut misordered = launch.clone();
        misordered.engine_config.parallel.worker_groups.reverse();
        let err = ModelRunner::of(&misordered, None)
            .unwrap()
            .ranks()
            .err()
            .expect("experts before attention must fail");
        assert!(format!("{err:#}").contains("before its"), "{err:#}");
    }
}

mod drafter_identity_unit {
    use std::path::Path;

    use crate::process::topology::ranks::drafter_identity;

    fn write_drafter(dir: &Path, payload: [u8; 4]) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["DSparkDraftModel"]}"#,
        )
        .unwrap();
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = Vec::with_capacity(8 + header.len() + payload.len());
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }

    #[test]
    fn drafter_identity_distinguishes_drafter_checkpoints_and_drives_distinct_numerics() {
        let root = tempfile::tempdir().unwrap();
        let dir_a = root.path().join("drafter-a");
        let dir_b = root.path().join("drafter-b");
        write_drafter(&dir_a, [1, 2, 3, 4]);
        write_drafter(&dir_b, [5, 6, 7, 8]);

        let id_a = drafter_identity(4, Some(&dir_a), "auto")
            .unwrap()
            .expect("active separate drafter A has a weights identity");
        let id_b = drafter_identity(4, Some(&dir_b), "auto")
            .unwrap()
            .expect("active separate drafter B has a weights identity");
        assert_ne!(id_a, id_b);
        assert_eq!(
            drafter_identity(4, Some(&dir_a), "auto").unwrap(),
            Some(id_a)
        );
        assert_eq!(drafter_identity(0, Some(&dir_a), "auto").unwrap(), None);
        assert_eq!(drafter_identity(4, None, "auto").unwrap(), None);

        // Dummy load mode still distinguishes separate drafter directories by their config sidecar.
        let dummy_a = drafter_identity(4, Some(&dir_a), "dummy").unwrap();
        let dummy_b = drafter_identity(4, Some(&dir_b), "dummy").unwrap();
        assert!(dummy_a.is_some() && dummy_b.is_some() && dummy_a != dummy_b);

        // Identical packages and device slices with different drafters compute distinct numerics,
        // and returning to drafter A restores the exact original numerics.
        let builtins = proto::config::Package::default();
        let slices = ("slice".to_owned(), None);
        let numerics_none = crate::modules::numerics((&builtins, None), &slices, None);
        let numerics_a = crate::modules::numerics((&builtins, None), &slices, Some(&id_a));
        let numerics_b = crate::modules::numerics((&builtins, None), &slices, Some(&id_b));
        assert_ne!(numerics_a, numerics_none);
        assert_ne!(numerics_b, numerics_none);
        assert_ne!(numerics_a, numerics_b);
        assert_eq!(
            crate::modules::numerics((&builtins, None), &slices, Some(&id_a)),
            numerics_a
        );

        // Replacing a shard in place changes its file identity and thus its drafter identity.
        let updated = root.path().join("drafter-a-new.safetensors");
        let header = br#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut bytes = Vec::with_capacity(8 + header.len() + 8);
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[9; 8]);
        std::fs::write(&updated, bytes).unwrap();
        std::fs::rename(&updated, dir_a.join("model.safetensors")).unwrap();
        let id_a_replaced = drafter_identity(4, Some(&dir_a), "auto")
            .unwrap()
            .expect("replaced drafter A has a weights identity");
        assert_ne!(id_a_replaced, id_a);
    }
}

mod fabric_layout_digest_unit {
    use crate::parallel::HostGroup;
    use crate::process::topology::ranks::load::check_fabric_layout_digests;

    fn run_check(entries: &[(Option<usize>, Option<u64>)]) -> Vec<Result<(), String>> {
        let members = HostGroup::local(entries.len()).unwrap();
        std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|member| {
                    let (group_idx, digest) = entries[member.rank()];
                    scope.spawn(move || {
                        check_fabric_layout_digests(&member, "worker group", group_idx, digest)
                            .map_err(|error| format!("{error:#}"))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap())
                .collect()
        })
    }

    #[test]
    fn matching_fabric_digests_and_independent_groups_pass() {
        // One 4-rank group with identical fabric layout digest passes.
        assert_eq!(
            run_check(&[
                (Some(0), Some(0x1122_3344_5566_7788)),
                (Some(0), Some(0x1122_3344_5566_7788)),
                (Some(0), Some(0x1122_3344_5566_7788)),
                (Some(0), Some(0x1122_3344_5566_7788)),
            ]),
            vec![Ok(()), Ok(()), Ok(()), Ok(())]
        );

        // Two distinct communicator groups (e.g. DP=2 x TP=2) may hold distinct digests.
        assert_eq!(
            run_check(&[
                (Some(0), Some(0xaaaa_bbbb_cccc_dddd)),
                (Some(0), Some(0xaaaa_bbbb_cccc_dddd)),
                (Some(1), Some(0x1234_5678_9abc_def0)),
                (Some(1), Some(0x1234_5678_9abc_def0)),
            ]),
            vec![Ok(()), Ok(()), Ok(()), Ok(())]
        );

        // Local-only communicators (digest = None) also pass.
        assert_eq!(
            run_check(&[(Some(0), None), (Some(0), None)]),
            vec![Ok(()), Ok(())]
        );
    }

    #[test]
    fn diverged_fabric_digests_in_same_group_fail_naming_ranks_and_digests() {
        let outcomes = run_check(&[
            (Some(0), Some(0x1111_2222_3333_4444)),
            (Some(0), Some(0x1111_2222_3333_4444)),
            (Some(0), Some(0x9999_8888_7777_6666)),
            (Some(0), Some(0x9999_8888_7777_6666)),
        ]);
        for outcome in outcomes {
            let err = outcome.expect_err("diverged fabric layout digests must fail");
            assert!(err.contains("worker group"), "missing label: {err}");
            assert!(err.contains("rank 0"), "missing first rank: {err}");
            assert!(err.contains("rank 2"), "missing diverging rank: {err}");
            assert!(
                err.contains("0x1111222233334444"),
                "missing first digest: {err}"
            );
            assert!(
                err.contains("0x9999888877776666"),
                "missing second digest: {err}"
            );
        }
    }
}

mod communicator_consensus_unit {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::super::super::blocks::Collective;
    use crate::parallel::HostGroup;
    use crate::process::topology::ranks::load::{
        CommunicatorOps, agree_host_step, communicator_over_with,
    };

    fn make_collective(size: usize, rank: usize) -> Collective {
        Collective {
            groups: vec![(0..size).collect()],
            member: Some((0, rank)),
        }
    }

    #[test]
    fn agree_host_step_aborts_all_ranks_when_one_rank_fails_before_collective() {
        let members = HostGroup::local(4).unwrap();
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    scope.spawn(move || {
                        let local = if host.rank() == 3 {
                            Err(anyhow::anyhow!("rank 3 storage connect failed"))
                        } else {
                            Ok(host.rank())
                        };
                        agree_host_step(&host, local, "initializing rank storage")
                            .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, outcome) in outcomes.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort cleanly when rank 3 fails");
            if rank == 3 {
                assert!(err.contains("rank 3 storage connect failed"), "{err}");
            } else {
                assert!(err.contains("peer rank(s) [3]"), "{err}");
            }
        }
    }

    #[test]
    fn communicator_over_with_aborts_all_ranks_without_hang_on_single_rank_local_failures() {
        // Case 1: single rank fails pre-collective liveness check -> all 4 ranks abort together.
        let members = HostGroup::local(4).unwrap();
        let res1: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let check_alive = || {
                            if host.rank() == 1 {
                                anyhow::bail!("rank 1 slot cancelled");
                            }
                            Ok(())
                        };
                        let new_uid = || Ok(platform::UniqueId([7u8; 128]));
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            Ok::<usize, platform::Error>(host.rank())
                        };
                        let abort_comm = |_: usize| {};
                        let req_reclaim = |_: usize| Ok(true);
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [1u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                        .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, outcome) in res1.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort when rank 1 fails check_alive");
            if rank == 1 {
                assert!(err.contains("rank 1 slot cancelled"), "{err}");
            } else {
                assert!(err.contains("peer rank"), "{err}");
            }
        }

        // Case 2: root rank 0 fails `UniqueId::new()` -> broadcast empty sentinel wakes all peers.
        let members = HostGroup::local(4).unwrap();
        let res2: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let check_alive = || Ok(());
                        let new_uid = || {
                            Err(platform::Error::InvalidArgument(
                                "ncclGetUniqueId failed on root".into(),
                            ))
                        };
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            Ok::<usize, platform::Error>(host.rank())
                        };
                        let abort_comm = |_: usize| {};
                        let req_reclaim = |_: usize| Ok(true);
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [2u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                        .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, outcome) in res2.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort when root UniqueId::new fails");
            if rank == 0 {
                assert!(err.contains("ncclGetUniqueId failed on root"), "{err}");
            } else {
                assert!(err.contains("root rank 0 failed"), "{err}");
            }
        }

        // Case 3: rank 2 hits OOM during init and its `request_reclaim` returns `Err` ->
        // consensus all-gather wakes all peers without hanging and preserves rank 2's error.
        let aborted = Arc::new(AtomicUsize::new(0));
        let members = HostGroup::local(4).unwrap();
        let res3: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    let aborted = Arc::clone(&aborted);
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let check_alive = || Ok(());
                        let new_uid = || Ok(platform::UniqueId([9u8; 128]));
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            if host.rank() == 2 {
                                Err(platform::Error::Driver {
                                    call: "ncclCommInitRank",
                                    code: 2,
                                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                                    message: "simulated nccl oom",
                                })
                            } else {
                                Ok::<usize, platform::Error>(host.rank())
                            }
                        };
                        let abort_comm = |_: usize| {
                            aborted.fetch_add(1, Ordering::Relaxed);
                        };
                        let req_reclaim = |_: usize| anyhow::bail!("rank 2 reclaim channel broken");
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [3u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                        .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(
            aborted.load(Ordering::Relaxed),
            3,
            "all 3 succeeded ranks must abort their partial communicators before reclaim"
        );
        for (rank, outcome) in res3.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort when rank 2 reclaim errors");
            if rank == 2 {
                assert!(err.contains("rank 2 reclaim channel broken"), "{err}");
            } else {
                assert!(err.contains("peer GPU reclaim failed"), "{err}");
            }
        }
    }

    #[test]
    fn communicator_over_with_retries_beyond_six_oom_steps_until_reclaim_satisfies_demand() {
        const NEEDED_RECLAIMS: usize = 9;
        let aborted = Arc::new(AtomicUsize::new(0));
        let reclaim_attempts = Arc::new(std::sync::Mutex::new(Vec::<usize>::new()));
        let non_oom_reclaims = Arc::new(AtomicUsize::new(0));
        let members = HostGroup::local(4).unwrap();
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    let aborted = Arc::clone(&aborted);
                    let reclaim_attempts = Arc::clone(&reclaim_attempts);
                    let non_oom_reclaims = Arc::clone(&non_oom_reclaims);
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let reclaimed = AtomicUsize::new(0);
                        let check_alive = || Ok(());
                        let new_uid = || Ok(platform::UniqueId([5u8; 128]));
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            if host.rank() == 2
                                && reclaimed.load(Ordering::Relaxed) < NEEDED_RECLAIMS
                            {
                                Err(platform::Error::Driver {
                                    call: "ncclCommInitRank",
                                    code: 2,
                                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                                    message: "simulated nccl oom",
                                })
                            } else {
                                Ok::<usize, platform::Error>(host.rank())
                            }
                        };
                        let abort_comm = |_: usize| {
                            aborted.fetch_add(1, Ordering::Relaxed);
                        };
                        let req_reclaim = |attempt: usize| {
                            if host.rank() == 2 {
                                reclaim_attempts.lock().unwrap().push(attempt);
                                reclaimed.fetch_add(1, Ordering::Relaxed);
                                Ok(true)
                            } else {
                                non_oom_reclaims.fetch_add(1, Ordering::Relaxed);
                                Ok(false)
                            }
                        };
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [4u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, outcome) in outcomes.into_iter().enumerate() {
            let (comm, all_local, size, member) = outcome
                .expect("progress-driven reclaim must converge past 6 attempts")
                .expect("member rank receives communicator");
            assert_eq!((comm, all_local, size, member), (rank, true, 4, rank));
        }
        assert_eq!(
            *reclaim_attempts.lock().unwrap(),
            (1..=NEEDED_RECLAIMS).collect::<Vec<_>>(),
            "only the OOMing rank reclaims, once per attempt until satisfied"
        );
        assert_eq!(non_oom_reclaims.load(Ordering::Relaxed), 0);
        assert_eq!(
            aborted.load(Ordering::Relaxed),
            3 * NEEDED_RECLAIMS,
            "all 3 non-OOM peers must abort partial communicators before each retry"
        );
    }

    #[test]
    fn communicator_over_with_stops_immediately_across_all_ranks_when_reclaim_exhausted() {
        let init_calls = Arc::new(AtomicUsize::new(0));
        let members = HostGroup::local(4).unwrap();
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    let init_calls = Arc::clone(&init_calls);
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let check_alive = || Ok(());
                        let new_uid = || Ok(platform::UniqueId([6u8; 128]));
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            if host.rank() == 1 {
                                init_calls.fetch_add(1, Ordering::Relaxed);
                                Err(platform::Error::Driver {
                                    call: "ncclCommInitRank",
                                    code: 2,
                                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                                    message: "simulated persistent nccl oom",
                                })
                            } else {
                                Ok::<usize, platform::Error>(host.rank())
                            }
                        };
                        let abort_comm = |_: usize| {};
                        // Attempt 1 frees one quantum (`Ok(true)`); attempt 2 finds no remaining
                        // reclaimable memory (`Ok(false)`), terminating immediately across all ranks.
                        let req_reclaim = |attempt: usize| Ok(attempt == 1);
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [5u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                        .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(
            init_calls.load(Ordering::Relaxed),
            2,
            "loop must stop immediately after attempt 2 reports zero remaining reclaimable memory"
        );
        for (rank, outcome) in outcomes.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort cleanly on exhausted reclaim");
            if rank == 1 {
                assert!(
                    err.contains("joining a communicator after reclaim exhausted"),
                    "{err}"
                );
                assert!(err.contains("CUDA_ERROR_OUT_OF_MEMORY"), "{err}");
            } else {
                assert!(
                    err.contains("peer GPU reclaim failed or exhausted after OOM"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn communicator_over_with_aborts_all_ranks_when_liveness_fails_before_retry() {
        let init_calls = Arc::new(AtomicUsize::new(0));
        let members = HostGroup::local(4).unwrap();
        let outcomes: Vec<_> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    let init_calls = Arc::clone(&init_calls);
                    scope.spawn(move || {
                        let collective = make_collective(4, host.rank());
                        let checks = AtomicUsize::new(0);
                        let check_alive = || {
                            let n = checks.fetch_add(1, Ordering::Relaxed);
                            if host.rank() == 3 && n >= 1 {
                                anyhow::bail!("rank 3 cancelled during OOM retry");
                            }
                            Ok(())
                        };
                        let new_uid = || Ok(platform::UniqueId([8u8; 128]));
                        let init_comm = |_: &[usize], _: usize, _: bool, _: &platform::UniqueId| {
                            init_calls.fetch_add(1, Ordering::Relaxed);
                            if host.rank() == 0 {
                                Err(platform::Error::Driver {
                                    call: "ncclCommInitRank",
                                    code: 2,
                                    name: "CUDA_ERROR_OUT_OF_MEMORY",
                                    message: "simulated oom before cancel",
                                })
                            } else {
                                Ok::<usize, platform::Error>(host.rank())
                            }
                        };
                        let abort_comm = |_: usize| {};
                        let req_reclaim = |_: usize| Ok(true);
                        let flush = || {};
                        communicator_over_with(
                            &host,
                            &collective,
                            true,
                            [6u8; 16],
                            CommunicatorOps {
                                check_alive: &check_alive,
                                new_unique_id: &new_uid,
                                init_comm: &init_comm,
                                abort_comm: &abort_comm,
                                request_reclaim: &req_reclaim,
                                flush_reclaim: &flush,
                            },
                        )
                        .map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(
            init_calls.load(Ordering::Relaxed),
            4,
            "second init attempt must never start once rank 3 cancels between retries"
        );
        for (rank, outcome) in outcomes.into_iter().enumerate() {
            let err = outcome.expect_err("all ranks must abort cleanly on retry cancellation");
            if rank == 3 {
                assert!(err.contains("rank 3 cancelled during OOM retry"), "{err}");
            } else {
                assert!(err.contains("peer rank(s) [3]"), "{err}");
            }
        }
    }
}

mod bounded_rank_failure_unit {
    use std::path::PathBuf;

    use proto::request::wire::{EngineState, FromEngine, State, from_engine};
    use service::Connection;

    use crate::parallel::HostGroup;
    use crate::process::topology::ranks::load::{SelectionRoots, share_selections};
    use crate::process::topology::ranks::{SIBLING_ABORT_MSG, summarize_rank_failures};

    #[test]
    fn rank_failure_summary_prefers_root_cause_and_stays_o1_across_many_ranks() {
        let mut failures = Vec::new();
        for rank in 0u32..256 {
            let message = if rank == 73 {
                "CUDA_ERROR_OUT_OF_MEMORY while loading expert slab".to_owned()
            } else {
                format!("{SIBLING_ABORT_MSG} (waiting on rank 73)")
            };
            failures.push((rank, message));
        }

        let summary = summarize_rank_failures("opening the ranks failed", &failures)
            .expect("non-empty failures must summarize");
        assert!(
            summary.contains("opening the ranks failed: rank 73: CUDA_ERROR_OUT_OF_MEMORY"),
            "{summary}"
        );
        assert!(
            summary.contains("(+ 255 other failed rank(s))"),
            "{summary}"
        );
        assert!(summary.len() < 512, "summary must stay O(1): {summary}");

        let (mut engine, mut daemon) = Connection::pair().unwrap();
        engine
            .deliver(&FromEngine {
                kind: Some(from_engine::Kind::State(State {
                    state: EngineState::Failed as i32,
                    error: summary.clone(),
                    ..Default::default()
                })),
            })
            .unwrap();
        let Some(from_engine::Kind::State(state)) = daemon.recv_next::<FromEngine>().unwrap().kind
        else {
            panic!("daemon must receive failed state");
        };
        assert_eq!(state.error, summary);
    }

    #[test]
    fn selection_root_mismatch_stays_o1_with_many_members_and_read_only_roots() {
        let dir0 = tempfile::tempdir().unwrap();
        let dir1 = tempfile::tempdir().unwrap();
        let many_ro: Vec<PathBuf> = (0..512)
            .map(|i| PathBuf::from(format!("/mnt/shared/selection-cache/ro-layer-{i:04}")))
            .collect();
        let members = HostGroup::local(8).unwrap();
        let outcomes: Vec<Result<(), String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = members
                .into_iter()
                .map(|host| {
                    let writable = if host.rank() == 0 {
                        dir0.path().to_path_buf()
                    } else {
                        dir1.path().to_path_buf()
                    };
                    let ro = many_ro.clone();
                    scope.spawn(move || {
                        let own = SelectionRoots {
                            host: format!("node-{}", host.rank()),
                            process: 1000 + host.rank() as u32,
                            roots: Some((ro, writable)),
                        };
                        share_selections(&host, own).map_err(|err| format!("{err:#}"))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let err = outcomes[0]
            .as_ref()
            .expect_err("disagreeing writable roots across processes must fail");
        assert!(err.contains("7 of 8 member(s) disagree"), "{err}");
        assert!(err.contains("512 read-only root(s)"), "{err}");
        assert!(err.contains("first mismatch is member 1"), "{err}");
        assert!(
            !err.contains("ro-layer-0000"),
            "error must not expand unbounded read-only root vectors: {err}"
        );
        assert!(err.len() < 1024, "error must stay O(1): {err}");

        let (mut engine, mut daemon) = Connection::pair().unwrap();
        engine
            .deliver(&FromEngine {
                kind: Some(from_engine::Kind::State(State {
                    state: EngineState::Failed as i32,
                    error: err.clone(),
                    ..Default::default()
                })),
            })
            .unwrap();
        let Some(from_engine::Kind::State(state)) = daemon.recv_next::<FromEngine>().unwrap().kind
        else {
            panic!("daemon must receive failed state");
        };
        assert_eq!(state.error, *err);
    }
}
