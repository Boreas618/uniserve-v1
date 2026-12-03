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
