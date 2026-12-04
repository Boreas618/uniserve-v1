mod buckets_unit {
    use crate::process::ranks::model::tier_refusal;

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

    use crate::process::ranks::load::{LeadGuard, ProfileShare};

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
    use crate::process::ranks::load::{SelectionRoots, share_selections};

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
}
