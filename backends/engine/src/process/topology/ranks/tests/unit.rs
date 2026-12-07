mod buckets_unit {
    use crate::process::topology::ranks::model::tier_refusal;

    /// A deployment whose stated token tier is longer than its model is refused before weights,
    /// and the refusal names all three figures: the option, the size it states and the bound.
    #[test]
    fn a_stated_prefill_tier_above_the_model_is_refused_naming_all_three_figures() {
        let refusal = tier_refusal(None, 8, &[256, 512, 1024], 512)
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
            tier_refusal(Some(&[1, 2, 4, 8, 16]), 4, &[], 4096),
            None,
            "a decode tier above the request bound was refused, which the live-update deployment \
         states deliberately"
        );
        // And a zero in stated buckets is a size of nothing, not a refusal.
        assert_eq!(
            tier_refusal(None, 8, &[0, 4, 512], 512),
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
            options.package.as_ref(),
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
                options.package.as_ref(),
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
