mod video_unit {
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;

    use crate::batch::Phase;
    use proto::config::{BlockConfig, BlockDistribution, WorkerGroupConfig, WorkerGroupId};

    use crate::batch::capacity::served_phases;
    use crate::process::ranks::load::check_blocks;
    use crate::process::ranks::video::{group_phases, prompt_capacities};

    /// Video options stating `capacities`, or none.
    fn video(capacities: Option<&[u32]>) -> proto::config::VideoConfig {
        proto::config::VideoConfig {
            text_capacities: capacities.map(|capacities| {
                capacities
                    .iter()
                    .map(|capacity| NonZeroU32::new(*capacity).unwrap())
                    .collect()
            }),
            ..proto::config::VideoConfig::default()
        }
    }

    /// The largest capacity is the prompt length the deployment admits, whether its options state
    /// the ladder or take the default, so every admitted prompt has a capacity that holds it.
    #[test]
    fn the_admitted_prompt_length_is_the_largest_capacity() {
        assert_eq!(prompt_capacities(&video(None), 1024).unwrap(), [1024]);
        assert_eq!(
            prompt_capacities(&video(None), 4096).unwrap(),
            [1024, 3072, 4096]
        );
        assert_eq!(
            prompt_capacities(&video(Some(&[1024])), 10240).unwrap(),
            [1024, 10240]
        );
        assert_eq!(
            prompt_capacities(&video(Some(&[1024, 2048])), 2048).unwrap(),
            [1024, 2048]
        );
    }

    /// A capacity above the admitted length, or a ladder that is not strictly increasing, is
    /// refused.
    #[test]
    fn a_capacity_no_prompt_fills_is_refused() {
        assert!(prompt_capacities(&video(Some(&[4096])), 2048).is_err());
        assert!(prompt_capacities(&video(Some(&[2048, 1024])), 4096).is_err());
        assert!(prompt_capacities(&video(None), 0).is_err());
    }

    /// A group of four ranks as `configs/minimax_h3/ulysses4.toml` places it: every rank encodes,
    /// denoises and decodes its share of a round and encodes video; the audio track is decoded by
    /// the audio block's first rank; the reader and the muxer are rank 0's.
    #[test]
    fn a_rank_serves_the_phases_of_the_blocks_that_hold_it() {
        let every = || BlockConfig::parallel((0..4).collect());
        let blocks = BTreeMap::from([
            ("transformer".to_owned(), every()),
            ("text_encoder".to_owned(), every()),
            (
                "video_decoder".to_owned(),
                BlockConfig {
                    distribution: Some(BlockDistribution::TemporalUnits),
                    ..every()
                },
            ),
            (
                "audio_decoder".to_owned(),
                BlockConfig {
                    distribution: Some(BlockDistribution::TemporalUnits),
                    ..every()
                },
            ),
            (
                "video_codec".to_owned(),
                BlockConfig {
                    distribution: Some(BlockDistribution::TemporalUnits),
                    ..every()
                },
            ),
            ("muxer".to_owned(), BlockConfig::parallel(vec![0])),
            ("media_reader".to_owned(), BlockConfig::parallel(vec![0])),
        ]);
        let rank = proto::config::WorkerRank {
            host: "localhost".to_owned(),
            device: proto::config::RankDevice::cuda(0),
        };
        let group = WorkerGroupConfig {
            id: WorkerGroupId("model".to_owned()),
            role: Default::default(),
            copies: 1,
            ranks: vec![rank; 4],
            blocks,
            queue_depth: 6,
            mem_fraction_static: None,
        };

        // In the order of the phases' ids, which a rank states them in.
        let mut device = vec![
            Phase::TextEncode,
            Phase::LatentPrepare,
            Phase::Denoise,
            Phase::VideoDecode,
            Phase::VideoEncode,
        ];
        device.sort_by_key(|phase| phase.index());
        let mut first = device.clone();
        first.extend([
            Phase::MediaRead,
            Phase::AudioDecode,
            Phase::AudioEncode,
            Phase::Mux,
        ]);
        first.sort_by_key(|phase| phase.index());
        let pipeline = testkit::layouts::pipeline();
        assert_eq!(served_phases(&pipeline, &group, 0).unwrap(), first);
        for position in 1..4 {
            assert_eq!(
                served_phases(&pipeline, &group, position).unwrap(),
                device,
                "rank {position}"
            );
        }
        assert_eq!(group_phases(&pipeline, &group).unwrap(), first);
        check_blocks(&pipeline, std::slice::from_ref(&group)).unwrap();

        // A block the pipeline does not declare is refused, not served as no phase.
        let mut stray = group.clone();
        stray
            .blocks
            .insert("video_postprocessor".to_owned(), every());
        let refusal = served_phases(&pipeline, &stray, 0).unwrap_err();
        assert!(
            format!("{refusal:#}").contains("video_postprocessor"),
            "{refusal:#}"
        );

        // A block of units that states no distribution is refused, whatever its name: a decoder
        // the family declares and the engine's codec.
        for name in ["video_decoder", "video_codec"] {
            let mut grouped = group.clone();
            grouped
                .blocks
                .insert(name.to_owned(), BlockConfig::parallel(vec![0]));
            let refusal = check_blocks(&pipeline, &[grouped]).unwrap_err();
            assert!(format!("{refusal:#}").contains(name), "{refusal:#}");
        }
    }
}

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
