use serde_json::Map;

use super::super::prompt::tests::CharacterTokenizer;
use super::super::video::{ImageMetadata, Length, Reference, ReferenceKind};
use super::super::{
    ConditionPacking, DescriptionError, ReferenceLimits, ServedResolution, vectors,
};
use super::*;

/// A base denoiser serving `tasks` at 768p 16:9 and 9:16, on a 9-point schedule.
fn description(tasks: &[VideoTask]) -> DenoiserInfo {
    DenoiserInfo {
        tasks: tasks.to_vec(),
        schedule_points: 9,
        video_shift: 12.0,
        audio_shift: 3.0,
        resolutions: vec![
            ServedResolution {
                short_edge: 768,
                aspect_ratio: "16:9".to_owned(),
                resolution: Resolution {
                    width: 1344,
                    height: 768,
                },
            },
            ServedResolution {
                short_edge: 768,
                aspect_ratio: "9:16".to_owned(),
                resolution: Resolution {
                    width: 768,
                    height: 1344,
                },
            },
        ],
        references: ReferenceLimits::default(),
        condition_packing: ConditionPacking::dense(0),
    }
}

/// The blocks of a deployment that places both denoising networks.
fn placed() -> Vec<String> {
    vec!["transformer".to_owned(), "transformer_ref".to_owned()]
}

/// The processor of a deployment of [`description`] serving `tasks` for at most
/// `max_seconds`.
fn processor(tasks: &[VideoTask], max_seconds: f64) -> Result<H3Processor, String> {
    let description = description(tasks).encode();
    // The conditioner's two processor files, as the checkpoint publishes them.
    let vectors = vectors();
    let vision = &vectors["vision"];
    let file = |kind: &str| {
        json!({
            "patch_size": vision["patch_size"],
            "temporal_patch_size": vision["temporal_patch_size"],
            "merge_size": vision["merge_size"],
            "size": {
                "shortest_edge": vision[format!("{kind}_min_pixels")],
                "longest_edge": vision[format!("{kind}_max_pixels")],
            },
        })
        .to_string()
    };
    H3Processor::bind_parts(
        &description,
        max_seconds,
        &Map::new(),
        &[file("image"), file("video")],
    )
}

fn spec(size: Option<(u32, u32)>, length: Option<Length>) -> VideoSpec {
    VideoSpec {
        prompt: "a river".to_owned(),
        negative_prompt: None,
        size: size.map(|(width, height)| Resolution { width, height }),
        length,
        fps: None,
        seed: 7,
        num_inference_steps: None,
        guidance_scale: None,
        references: Vec::new(),
        extra_params_json: Vec::new(),
    }
}

fn refused(result: Result<(), InputError>) -> String {
    match result {
        Err(InputError::Invalid { param, .. }) => param,
        other => panic!("not refused: {other:?}"),
    }
}

/// A duration aligns up to the frame rule, a size selects its served resolution, and the seed is
/// the request's; the prompt is the conditioner prompt's tokens.
#[test]
fn a_text_request_resolves_its_served_resolution_and_aligned_frames() {
    let processor = processor(&[VideoTask::TextToVideoAudio], 15.0).unwrap();
    let request = spec(Some((768, 1344)), Some(Length::Seconds(5.0)));
    processor.check(&request).unwrap();
    let input = processor
        .process_with(&request, &[], &CharacterTokenizer)
        .unwrap();
    assert_eq!((input.size.width, input.size.height), (768, 1344));
    assert_eq!(input.num_frames, 124, "5 s at 24 fps aligns up to 17n + 5");
    assert_eq!(input.fps, 24);
    assert_eq!(input.seed, 7);
    assert_eq!(input.video_units, FRAMES.units(124));
    assert!(input.conditions.is_empty());
    assert!(!input.prompt_token_ids.is_empty());
    assert!(input.vision_spans.is_empty());

    let frames = spec(None, Some(Length::Frames(124)));
    assert_eq!(
        processor
            .process_with(&frames, &[], &CharacterTokenizer)
            .unwrap()
            .num_frames,
        124,
        "a legal frame count is the count generated"
    );
}

/// What the model does not serve is refused by the parameter at fault, before any media is
/// fetched.
#[test]
fn unserved_requests_are_refused_by_parameter() {
    let processor = processor(&[VideoTask::TextToVideoAudio], 15.0).unwrap();
    let seconds = Some(Length::Seconds(5.0));
    assert_eq!(
        refused(processor.check(&spec(Some((1000, 1000)), seconds))),
        "size"
    );
    assert_eq!(
        refused(processor.check(&spec(None, Some(Length::Frames(100))))),
        "num_frames"
    );
    let mut fps = spec(None, seconds);
    fps.fps = Some(30);
    assert_eq!(refused(processor.check(&fps)), "fps");
    let mut guided = spec(None, seconds);
    guided.guidance_scale = Some(5.0);
    assert_eq!(refused(processor.check(&guided)), "guidance_scale");

    // Keyframes alone are `fl2va`, which this text-to-video deployment does not serve.
    let mut keyframed = spec(None, seconds);
    keyframed.references.push(Reference {
        kind: ReferenceKind::Image,
        frame_index: Some(0),
        start_time_seconds: None,
    });
    assert_eq!(refused(processor.check(&keyframed)), "input_references");
}

/// A request whose conditions take more denoiser rows than the deployment serves is refused
/// with the rows and the capacity, for the daemon to name its option.
#[test]
fn conditions_beyond_the_capacity_are_refused_as_such() {
    let processor = processor(&[VideoTask::FirstLastToVideoAudio], 15.0).unwrap();
    let mut keyframed = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
    keyframed.references.push(Reference {
        kind: ReferenceKind::Image,
        frame_index: Some(0),
        start_time_seconds: None,
    });
    let keyframe = [MediaMetadata::Image(ImageMetadata {
        width: 1344,
        height: 768,
    })];
    processor.check(&keyframed).unwrap();
    let refused = processor
        .process_with(&keyframed, &keyframe, &CharacterTokenizer)
        .unwrap_err();
    assert_eq!(
        refused,
        InputError::Capacity {
            param: "input_references".to_owned(),
            rows: 42 * 24,
            capacity: 0,
        }
    );
}

/// A deployment that names no size prepares the family's default sizes, the landscape one first,
/// even where the checkpoint generates more resolutions; one that names sizes serves those.
#[test]
fn a_deployment_that_names_no_size_serves_the_default_sizes() {
    let mut processor = processor(&VideoTask::ALL, 5.0).unwrap();
    processor.denoiser.resolutions.insert(
        0,
        ServedResolution {
            short_edge: 768,
            aspect_ratio: "1:1".to_owned(),
            resolution: Resolution {
                width: 768,
                height: 768,
            },
        },
    );
    let sizes = |sizes: Vec<(u32, u32)>| -> Vec<String> {
        let served = Served {
            sizes,
            blocks: placed(),
            ..Served::default()
        };
        let stated = Processor::capabilities(&processor, &served).unwrap();
        let stated: Value = serde_json::from_slice(&stated).unwrap();
        serde_json::from_value(stated["sizes"].clone()).unwrap()
    };

    assert_eq!(sizes(Vec::new()), ["1344x768", "768x1344"]);
    assert_eq!(sizes(vec![(768, 768)]), ["768x768"]);
}

/// A deployment states and serves the tasks of the networks it places: of a checkpoint
/// that presents both networks, `t2va` and `fl2va` where the base `transformer` is placed,
/// `ref2va` where `transformer_ref` is, all three where both are.
#[test]
fn a_deployment_serves_the_tasks_of_the_networks_it_places() {
    let processor = processor(&VideoTask::ALL, 5.0).unwrap();
    let tasks = |blocks: &[&str]| -> Vec<String> {
        let served = Served {
            sizes: vec![(1344, 768)],
            blocks: blocks.iter().map(|block| (*block).to_owned()).collect(),
            ..Served::default()
        };
        let stated = Processor::capabilities(&processor, &served).unwrap();
        let stated: Value = serde_json::from_slice(&stated).unwrap();
        serde_json::from_value(stated["tasks"].clone()).unwrap()
    };

    assert_eq!(
        tasks(&[
            "audio_decoder",
            "text_encoder",
            "transformer",
            "video_decoder"
        ]),
        ["t2va", "fl2va"]
    );
    assert_eq!(
        tasks(&[
            "audio_decoder",
            "text_encoder",
            "transformer_ref",
            "video_decoder"
        ]),
        ["ref2va"]
    );
    assert_eq!(
        tasks(&["transformer", "transformer_ref"]),
        ["t2va", "fl2va", "ref2va"]
    );
}

/// The deployment's processor options take effect: with `enlarge_references` an image
/// reference smaller than the reference edge is enlarged to it, so the same request takes
/// more prompt and condition rows and the capabilities state the sizing; an option the
/// processor does not take refuses the deployment.
#[test]
fn the_deployment_s_processor_options_size_its_references() {
    let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let served = |options: Value| Served {
        sizes: vec![(1344, 768)],
        max_seconds: Some(5.0),
        max_condition_rows: Some(1 << 20),
        blocks: placed(),
        options: serde_json::to_vec(&options).unwrap(),
        ..Served::default()
    };
    let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
    request.references.push(Reference {
        kind: ReferenceKind::Image,
        frame_index: None,
        start_time_seconds: None,
    });
    let small = [MediaMetadata::Image(ImageMetadata {
        width: 640,
        height: 360,
    })];
    let lowered = |options: Value| {
        let deployed = processor.deployed(&served(options)).unwrap();
        let input = deployed
            .process_with(&request, &small, &CharacterTokenizer)
            .unwrap();
        let stated = deployed.capabilities_value();
        (
            input.prompt_token_ids.len(),
            input.condition_rows,
            stated["task_references"]["ref2va"]["enlarge_references"].clone(),
        )
    };

    let (kept_prompt, kept_rows, kept_stated) = lowered(json!({}));
    let (enlarged_prompt, enlarged_rows, enlarged_stated) =
        lowered(json!({"enlarge_references": true}));
    assert!(
        enlarged_prompt > kept_prompt && enlarged_rows > kept_rows,
        "kept {kept_prompt} prompt and {kept_rows} condition rows, enlarged \
         {enlarged_prompt} and {enlarged_rows}"
    );
    assert_eq!((kept_stated, enlarged_stated), (json!(false), json!(true)));

    let refused = processor
        .deployed(&served(json!({"min_pixels": 1024})))
        .err()
        .expect("an option the processor does not take is refused");
    assert!(
        refused.to_string().contains("mm_processor_kwargs"),
        "{refused}"
    );
}

/// A deployment's condition rows form eight even rungs up to its capacity's whole tiles: a
/// request is computed in the smallest rung that holds its conditions, one without
/// conditions in none, and a capacity that is not whole tiles tops out at its whole tiles.
#[test]
fn condition_rows_climb_eight_rungs_of_whole_tiles() {
    let tiled = ConditionPacking::tiled(16384, 128, [4, 4, 8]).unwrap();
    let steps: Vec<u32> = (1..=8).map(|step| step * 2048).collect();
    assert_eq!(tiled.rungs(), steps);
    assert_eq!(
        [0, 128, 2048, 2049, 16384].map(|rows| tiled.rung(rows)),
        [0, 2048, 2048, 4096, 16384]
    );

    let ragged = ConditionPacking::tiled(7700, 128, [4, 4, 8]).unwrap();
    let rungs = ragged.rungs();
    assert_eq!(rungs.last(), Some(&7680));
    assert!(rungs.iter().all(|rung| rung % 128 == 0), "{rungs:?}");
    assert_eq!(rungs.len(), 8);

    assert!(ConditionPacking::dense(0).rungs().is_empty());
}

/// The profile's records cover every rung: at each rung of the deployment's condition rows
/// a `ref2va` record computed in that rung whose conditions it holds, and a lowered request
/// is recorded in the smallest rung that holds its own conditions.
#[test]
fn the_profile_computes_every_condition_rung() {
    let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let served = Served {
        sizes: vec![(1344, 768)],
        max_seconds: Some(5.0),
        text_capacities: vec![1 << 20],
        max_condition_rows: Some(16384),
        blocks: placed(),
        ..Served::default()
    };
    let deployed = processor.deployed(&served).unwrap();
    let rungs = deployed.denoiser.condition_packing.rungs();
    assert_eq!(rungs.len(), 8);

    let records = deployed.dummy_records(&CharacterTokenizer, &served);
    for rung in &rungs {
        assert!(
            records
                .iter()
                .any(|record| record.capacity.condition_rows == *rung
                    && (1..=*rung).contains(&record.condition_rows)),
            "no record computed in rung {rung}"
        );
    }
    assert!(
        records
            .iter()
            .all(|record| record.condition_rows <= record.capacity.condition_rows)
    );

    let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
    request.references.push(Reference {
        kind: ReferenceKind::Image,
        frame_index: None,
        start_time_seconds: None,
    });
    let picture = [MediaMetadata::Image(ImageMetadata {
        width: 640,
        height: 360,
    })];
    let input = deployed
        .process_with(&request, &picture, &CharacterTokenizer)
        .unwrap();
    let rows = input.condition_rows;
    let media = deployed.record(input, &served);
    let rung = media.capacity.condition_rows;
    assert!(rungs.contains(&rung), "{rung} of {rungs:?}");
    assert!(rung >= rows && rungs.iter().all(|lower| *lower >= rung || *lower < rows));
}

/// A prompt is computed in a prompt capacity that holds its text and its references' vision
/// tokens: a request whose prompt rows exceed the deployment's longest capacity by one is
/// refused naming its references, the rows and the capacity; at the capacity it is served.
#[test]
fn a_prompt_beyond_the_longest_prompt_capacity_is_refused() {
    let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let deployed = |capacity: u32| {
        let served = Served {
            sizes: vec![(1344, 768)],
            max_seconds: Some(5.0),
            text_capacities: vec![capacity],
            max_condition_rows: Some(1 << 20),
            blocks: placed(),
            ..Served::default()
        };
        processor.deployed(&served).unwrap()
    };
    let mut request = spec(Some((1344, 768)), Some(Length::Seconds(5.0)));
    request.references.push(Reference {
        kind: ReferenceKind::Image,
        frame_index: None,
        start_time_seconds: None,
    });
    let picture = [MediaMetadata::Image(ImageMetadata {
        width: 1344,
        height: 768,
    })];

    // The request's prompt rows, measured where any prompt fits.
    let rows = deployed(u32::MAX)
        .process_with(&request, &picture, &CharacterTokenizer)
        .unwrap()
        .prompt_token_ids
        .len() as u32;

    let refused = deployed(rows - 1)
        .process_with(&request, &picture, &CharacterTokenizer)
        .unwrap_err();
    assert_eq!(
        refused,
        InputError::PromptCapacity {
            param: "input_references".to_owned(),
            rows,
            capacity: rows - 1,
        }
    );
    deployed(rows)
        .process_with(&request, &picture, &CharacterTokenizer)
        .unwrap();
}

/// The profile's requests are requests the deployment computes: when the longest prompt
/// capacity holds half of the largest request's prompt, the `ref2va` requests stop adding
/// references at what the capacity holds, and each fits it.
#[test]
fn the_dummy_inputs_fit_the_longest_prompt_capacity() {
    let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let served = |capacity: u32| Served {
        sizes: vec![(1344, 768)],
        max_seconds: Some(5.0),
        text_capacities: vec![capacity],
        max_condition_rows: Some(1 << 20),
        blocks: placed(),
        ..Served::default()
    };
    let longest = |capacity: u32| {
        processor
            .deployed(&served(capacity))
            .unwrap()
            .dummy_inputs(&CharacterTokenizer)
            .iter()
            .map(|input| input.prompt_token_ids.len() as u32)
            .max()
    };

    // Unbounded, the largest request's prompt; half of it holds fewer references.
    let unbounded = longest(u32::MAX).unwrap();
    let capacity = unbounded / 2;
    let bounded = longest(capacity).expect("a request the capacity holds");
    assert!(bounded <= capacity, "{bounded} rows, capacity {capacity}");
}

/// The profile's requests: one of each served task at each served size, each of the
/// longest length, then the same requests at every shorter length a request may ask for,
/// down to the shortest; the `ref2va` one holds references of every kind, its video's
/// soundtrack among its conditions, and three more `ref2va` requests each carry one kind's
/// largest condition alone.
#[test]
fn the_dummy_inputs_are_each_tasks_request_at_every_admitted_length() {
    let mut processor = processor(&VideoTask::ALL, 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let served = Served {
        sizes: vec![(1344, 768), (768, 1344)],
        max_seconds: Some(5.0),
        text_capacities: vec![4096],
        max_condition_rows: Some(1 << 20),
        blocks: placed(),
        ..Served::default()
    };
    let deployed = processor.deployed(&served).unwrap();
    let inputs = deployed.dummy_inputs(&CharacterTokenizer);

    let longest = frame_count(5.0, 5.0).unwrap();
    let shortest = frame_count(MIN_SECONDS, 5.0).unwrap();
    // The longest first, then the shorter ones from the shortest up.
    let lengths: Vec<u32> = std::iter::once(longest)
        .chain((shortest..longest).step_by(FRAMES.clip_frames as usize))
        .collect();
    assert!(
        lengths.len() > 1,
        "a 5-second deployment admits a shorter length"
    );
    assert_eq!(inputs.len(), 6 * lengths.len() * served.sizes.len());
    for (size, inputs) in served.sizes.iter().zip(inputs.chunks(6 * lengths.len())) {
        for (frames, tasks) in lengths.iter().zip(inputs.chunks(6)) {
            assert!(tasks.iter().all(|input| input.num_frames == *frames
                && (input.size.width, input.size.height) == *size));
            let conditions: Vec<usize> = tasks.iter().map(|input| input.conditions.len()).collect();
            assert_eq!(conditions[..2], [0, 2], "at {frames} frames");
        }
    }
    let referenced = &inputs[2].conditions;
    assert!(referenced.iter().any(|condition| matches!(
        condition.media,
        ConditionMedia::Video {
            soundtrack: Some(_),
            ..
        }
    )));
    assert!(
        referenced
            .iter()
            .any(|condition| matches!(condition.media, ConditionMedia::Audio(_)))
    );
    assert!(
        referenced
            .iter()
            .any(|condition| matches!(condition.media, ConditionMedia::Image(_)))
    );
}

/// The profile measures the largest condition of each kind a request can bring: its
/// records hold a video as long as the longest generated clip with its soundtrack, an image
/// at the reference edge, and an audio track as long as that clip, each alone (the audio
/// beside the smallest image a `ref2va` request needs).
#[test]
fn the_profile_records_each_kinds_largest_single_condition() {
    let mut processor = processor(&[VideoTask::ReferenceToVideoAudio], 5.0).unwrap();
    processor.denoiser.references = REFERENCE_LIMITS;
    let served = Served {
        sizes: vec![(1344, 768)],
        max_seconds: Some(5.0),
        text_capacities: vec![1 << 20],
        max_condition_rows: Some(1 << 22),
        blocks: placed(),
        ..Served::default()
    };
    let deployed = processor.deployed(&served).unwrap();
    let records = deployed.dummy_records(&CharacterTokenizer, &served);

    // The longest clip at 5 seconds is 124 frames, 5.1667 s of audio at the model's rate.
    let frames = frame_count(5.0, 5.0).unwrap();
    let samples = (u64::from(frames) * u64::from(AUDIO_SAMPLE_RATE)).div_ceil(u64::from(FPS));
    let alone = |condition: &dyn Fn(&RecordCondition) -> bool| {
        records.iter().any(|record| match &record.conditions[..] {
            [only] => condition(only),
            [image, audio] => image.frames == 1 && condition(audio),
            _ => false,
        })
    };
    assert!(
        alone(&|condition| condition.frames == frames && condition.audio_samples > 0),
        "no record of a {frames}-frame video with its soundtrack alone"
    );
    assert!(
        alone(&|condition| condition.frames == 1
            && condition.width.min(condition.height) == REFERENCE_LIMITS.image_short_edge),
        "no record of a {}-pixel image alone",
        REFERENCE_LIMITS.image_short_edge
    );
    assert!(
        alone(&|condition| condition.frames == 0 && u64::from(condition.audio_samples) == samples),
        "no record of {samples} samples of audio beside the smallest image"
    );
}

#[test]
fn a_deployment_beyond_the_models_duration_is_refused() {
    assert!(processor(&[VideoTask::TextToVideoAudio], MAX_SECONDS + 1.0).is_err());
    assert!(processor(&[VideoTask::TextToVideoAudio], MIN_SECONDS - 1.0).is_err());
}

/// A description round-trips through its encoding; one that names a task the family does
/// not have, or prepared no resolution, is refused.
#[test]
fn a_denoiser_description_round_trips_and_is_validated() {
    let described = description(&[VideoTask::TextToVideoAudio]);
    assert_eq!(
        DenoiserInfo::decode(&described.encode()),
        Ok(described.clone())
    );
    assert_eq!(described.denoise_steps(), 8);

    let mut message: super::super::wire::VideoDenoiser =
        prost::Message::decode(described.encode().as_slice()).unwrap();
    message.tasks = vec!["t3va".to_owned()];
    assert_eq!(
        DenoiserInfo::decode(&prost::Message::encode_to_vec(&message)),
        Err(DescriptionError::Task("t3va".to_owned()))
    );

    let bare = DenoiserInfo {
        resolutions: Vec::new(),
        ..described
    };
    assert!(matches!(
        DenoiserInfo::decode(&bare.encode()),
        Err(DescriptionError::Invalid(_))
    ));
}

/// A generated video's container is an MP4 of its frames at 24 fps and its stereo
/// soundtrack at 32 kHz; frames off the frame rule and a video without a soundtrack are
/// refused.
#[test]
fn a_generated_video_is_muxed_at_the_rates_the_model_generates() {
    let processor = processor(&[VideoTask::TextToVideoAudio], 5.0).unwrap();
    let decoded = Decoded {
        width: 64,
        height: 32,
        frames: 124,
        samples: 5 * AUDIO_SAMPLE_RATE,
    };
    assert_eq!(
        processor.mux(&decoded).unwrap(),
        Muxing {
            content_type: "video/mp4".to_owned(),
            frame_rate: 24,
            sample_rate: 32_000,
        }
    );

    let off_rule = Decoded {
        frames: 123,
        ..decoded
    };
    let silent = Decoded {
        samples: 0,
        ..decoded
    };
    for refused in [off_rule, silent] {
        assert!(processor.mux(&refused).is_err(), "{refused:?} muxed");
    }
}

/// The base's services a processor calls while it lowers a request, on the test thread: the
/// checkpoint's vocabulary, one token a character with the vision markers as special tokens
/// ([`CharacterTokenizer`]), and a media object whose probe states every image 1344x768.
struct Services;

impl evoserve::base::test_objects::Dispatcher for Services {
    fn call(
        &mut self,
        _handle: u32,
        interface: &str,
        method: u32,
        input: &[u8],
    ) -> SdkResult<Vec<u8>> {
        use evoserve::interface::Interface;
        match interface {
            "Vocabulary" => {
                let mut vocabulary: Box<dyn evoserve::objects::VocabularyObject> =
                    Box::new(Characters);
                <dyn evoserve::objects::VocabularyObject as Interface>::dispatch(
                    &mut *vocabulary,
                    method,
                    input,
                )
            }
            "Media" => {
                let mut media: Box<dyn evoserve::objects::MediaObject> = Box::new(Probe);
                <dyn evoserve::objects::MediaObject as Interface>::dispatch(
                    &mut *media,
                    method,
                    input,
                )
            }
            other => panic!("a processor lowering a request calls no {other}"),
        }
    }

    fn startup(&mut self, _interface: &str) -> SdkResult<u32> {
        Ok(1)
    }
}

/// [`CharacterTokenizer`] as the base's vocabulary service.
struct Characters;

impl evoserve::objects::VocabularyObject for Characters {
    fn token_id(&self, token: &str) -> Option<u32> {
        CharacterTokenizer.token_id(token)
    }

    fn encode(&self, text: &str) -> SdkResult<Vec<u32>> {
        CharacterTokenizer
            .encode(text)
            .map_err(|error| SdkError::new(error.0))
    }
}

/// A media object that probes every image as 1344x768 and decodes nothing.
struct Probe;

impl evoserve::objects::MediaObject for Probe {
    fn decode_image(&self, _bytes: &[u8]) -> SdkResult<(u32, u32, Vec<u8>)> {
        Err(SdkError::new("a processor decodes no image"))
    }

    fn probe(&self, kind: &str, _bytes: &[u8]) -> SdkResult<Vec<u8>> {
        assert_eq!(kind, "image");
        Ok(json!({"kind": "image", "width": 1344, "height": 768})
            .to_string()
            .into_bytes())
    }

    fn resize_image(
        &self,
        _rgb: &[u8],
        _src: (u32, u32),
        _resized: (u32, u32),
        _crop: (u32, u32, u32, u32),
    ) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor resizes no image"))
    }

    fn decode_video(
        &self,
        _bytes: &[u8],
        _fps: u32,
        _width: u32,
        _height: u32,
        _start_frame: u32,
        _frames: u32,
    ) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor decodes no video"))
    }

    fn decode_audio(
        &self,
        _bytes: &[u8],
        _native_rate: u32,
        _target_rate: u32,
        _start_sample: u64,
        _source_samples: u64,
        _samples: u64,
    ) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor decodes no audio"))
    }

    fn encode_video(
        &self,
        _rgb: &[u8],
        _width: u32,
        _height: u32,
        _frames: u32,
        _fps: u32,
    ) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor encodes no video"))
    }

    fn encode_audio(&self, _pcm: &[u8], _sample_rate: u32) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor encodes no audio"))
    }

    fn mux_mp4(
        &self,
        _units: &[Vec<u8>],
        _audio: &[u8],
        _frame_rate: u32,
        _audio_rate: u32,
    ) -> SdkResult<Vec<u8>> {
        Err(SdkError::new("a processor muxes nothing"))
    }
}

/// `video` lowered by the processor of a deployment serving `tasks` for 15 seconds in
/// `served`.
fn lowered(
    tasks: &[VideoTask],
    video: &Video,
    served: &Served,
) -> std::result::Result<evoserve::request::Media, Refusal> {
    let processor = processor(tasks, 15.0).unwrap();
    let (_, result) = evoserve::base::test_objects::scope(Box::new(Services), || {
        processor.process(video, served)
    });
    result
}

/// A text request lowers into its record: the resolved raster and aligned frames, the
/// deployment's schedule and the units of its timeline, the conditioner prompt's tokens and
/// the smallest prompt capacity that holds them.
#[test]
fn a_text_request_lowers_into_its_typed_record() {
    let video = Video {
        prompt: "a river".to_owned(),
        seconds: Some(5.0),
        seed: 7,
        ..Video::default()
    };
    let served = Served {
        sizes: vec![(1344, 768)],
        text_capacities: vec![4, 1024, 4096],
        blocks: placed(),
        ..Served::default()
    };
    let media = lowered(&[VideoTask::TextToVideoAudio], &video, &served).unwrap();

    assert_eq!((media.width, media.height), (1344, 768));
    assert_eq!((media.frames, media.fps, media.seed), (124, 24, 7));
    assert_eq!(media.steps, 8);
    assert_eq!(media.units, FRAMES.units(124));
    assert_eq!(
        media.prompt,
        "a river".chars().map(u32::from).collect::<Vec<_>>()
    );
    assert!(media.conditions.is_empty() && media.vision_spans.is_empty());
    assert_eq!(media.capacity.text_rows, 1024);
    assert_eq!(
        media.capacity.max_frames, 362,
        "360 frames align up to 22 + 17n"
    );
}

/// A first-frame keyframe lowers into a condition the record decodes as an image fitted to
/// the raster, which the conditioner reads as a vision block of the prompt, within the
/// deployment's default capacity of two keyframes.
#[test]
fn a_keyframe_lowers_into_a_decoded_and_presented_condition() {
    let video = Video {
        prompt: "a river".to_owned(),
        seconds: Some(5.0),
        seed: 7,
        references: vec![evoserve::processor::Reference {
            kind: evoserve::processor::ReferenceKind::Image,
            bytes: b"an image".to_vec(),
            frame_index: Some(0),
            start_time_seconds: None,
        }],
        ..Video::default()
    };
    let served = Served {
        sizes: vec![(1344, 768)],
        blocks: placed(),
        ..Served::default()
    };
    let media = lowered(&[VideoTask::FirstLastToVideoAudio], &video, &served).unwrap();

    let [condition] = &media.conditions[..] else {
        panic!("one condition, not {:?}", media.conditions);
    };
    assert_eq!(condition.role, Role::FirstFrame);
    assert_eq!(
        (condition.frames, condition.width, condition.height),
        (1, 1344, 768)
    );
    assert!(matches!(
        condition.decode,
        Decode::Image {
            crop: (_, _, 1344, 768),
            ..
        }
    ));
    let vision = condition
        .vision
        .as_ref()
        .expect("the keyframe is presented");
    let [span] = &media.vision_spans[..] else {
        panic!("one vision block, not {:?}", media.vision_spans);
    };
    assert_eq!(span.rows, vision.grid.iter().product::<u32>() / 4 + 2);
    assert_eq!(media.condition_rows, 42 * 24);
    assert_eq!(media.capacity.max_condition_rows, 2 * 42 * 24);
}

/// A request the deployment does not serve is refused by the parameter at fault.
#[test]
fn a_request_the_deployment_does_not_serve_names_its_parameter() {
    let video = Video {
        prompt: "a river".to_owned(),
        size: Some((768, 1344)),
        seconds: Some(5.0),
        ..Video::default()
    };
    let served = Served {
        sizes: vec![(1344, 768)],
        blocks: placed(),
        ..Served::default()
    };
    let refusal = lowered(&[VideoTask::TextToVideoAudio], &video, &served).unwrap_err();
    assert_eq!(refusal.param.as_deref(), Some("size"));
}
