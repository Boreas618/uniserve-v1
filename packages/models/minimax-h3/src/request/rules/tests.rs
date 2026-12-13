use serde::Deserialize;
use serde_json::{Value, json};

use super::super::processor::H3Processor;
use super::super::prompt::present;
use super::super::prompt::tests::CharacterTokenizer;
use super::super::video::media::{AudioMetadata, FrameRate, MediaMetadata, VideoMetadata};
use super::super::video::{InputError, Length, Reference, ReferenceKind, VideoConfig};
use super::super::{DenoiserInfo, REFERENCE_LIMITS, ReferenceLimits, ServedResolution, vectors};
use super::*;

/// The conditioner's processor the vectors were generated with.
pub(in crate::request) fn vision(vectors: &Value) -> ProcessorConfig {
    ProcessorConfig::deserialize(&vectors["vision"]).unwrap()
}

/// The resolutions of the deployment the vectors' requests are stated to, the first the size of a
/// request that names none.
fn vector_resolutions() -> Vec<ServedResolution> {
    vectors()["deployment"]["resolutions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|served| ServedResolution {
            short_edge: served["short_edge"].as_u64().unwrap() as u32,
            aspect_ratio: served["aspect_ratio"].as_str().unwrap().to_owned(),
            resolution: size(&served["size"]),
        })
        .collect()
}

/// The sizing of a deployment whose processor options enlarge references, as the released
/// pipeline sizes them (which the vectors follow).
fn released() -> ReferenceSizing {
    ReferenceSizing {
        image_short_edge: REFERENCE_LIMITS.image_short_edge,
        enlarge: true,
    }
}

/// The sizing of a deployment that states no processor option: references only reduced.
fn reduced() -> ReferenceSizing {
    ReferenceSizing {
        enlarge: false,
        ..released()
    }
}

fn served(short_edge: u32, aspect_ratio: &str, width: u32, height: u32) -> ServedResolution {
    ServedResolution {
        short_edge,
        aspect_ratio: aspect_ratio.to_owned(),
        resolution: Resolution { width, height },
    }
}

/// A processor that serves every task and duration the model does, at the resolutions of the
/// vectors, sized as the released pipeline sizes references (which the vectors follow).
pub(in crate::request) fn processor() -> H3Processor {
    let vectors = vectors();
    let resolutions = vector_resolutions();
    H3Processor::from_parts(
        DenoiserInfo {
            tasks: VideoTask::ALL.to_vec(),
            schedule_points: 9,
            video_shift: 12.0,
            audio_shift: 3.0,
            resolutions,
            references: REFERENCE_LIMITS,
            condition_packing: ConditionPacking::dense(0),
        },
        15.0,
        released(),
        vision(&vectors),
    )
}

/// The same processor serving only `resolutions`, the first the default.
fn serving(resolutions: Vec<ServedResolution>) -> H3Processor {
    processor().with_resolutions(resolutions)
}

fn pair(value: &Value) -> (u32, u32) {
    (
        value[0].as_u64().unwrap() as u32,
        value[1].as_u64().unwrap() as u32,
    )
}

fn size(value: &Value) -> Resolution {
    let (width, height) = pair(value);
    Resolution { width, height }
}

fn audio_facts(value: &Value) -> AudioMetadata {
    AudioMetadata {
        sample_rate: value["sample_rate"].as_u64().unwrap() as u32,
        samples: value["samples"].as_u64().unwrap(),
    }
}

fn video_facts(value: &Value) -> VideoMetadata {
    let (numerator, denominator) = pair(&value["frame_rate"]);
    // The vectors state a video's displayed size as its aspect.
    let (width, height) = pair(&value["display"]);
    VideoMetadata {
        display_width: u64::from(width),
        display_height: u64::from(height),
        width,
        height,
        frame_rate: FrameRate {
            numerator,
            denominator,
        },
        frames: value["frames"].as_u64().unwrap(),
        soundtrack: value
            .get("soundtrack")
            .filter(|track| !track.is_null())
            .map(audio_facts),
    }
}

fn media(value: &Value) -> MediaMetadata {
    if value.get("width").is_some() {
        MediaMetadata::Image(ImageMetadata {
            width: value["width"].as_u64().unwrap() as u32,
            height: value["height"].as_u64().unwrap() as u32,
        })
    } else if value.get("display").is_some() {
        MediaMetadata::Video(video_facts(value))
    } else {
        MediaMetadata::Audio(audio_facts(value))
    }
}

/// A vectors request, stated in the public schema, and the media of its references.
pub(in crate::request) struct Request {
    spec: VideoConfig,
    media: Vec<MediaMetadata>,
}

impl Request {
    /// The public request of `case`, which states the task its references select.
    pub(in crate::request) fn parse(case: &Value) -> Self {
        let request = &case["request"];
        let references: Vec<Reference> = request["input_references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|reference| Reference {
                kind: serde_json::from_value(reference["type"].clone()).unwrap(),
                frame_index: reference.get("frame_index").and_then(Value::as_i64),
                start_time_seconds: reference.get("start_time_seconds").and_then(Value::as_f64),
            })
            .collect();
        let spec = VideoConfig {
            prompt: request["prompt"].as_str().unwrap().to_owned(),
            negative_prompt: None,
            size: request.get("size").map(|size| {
                let (width, height) = size.as_str().unwrap().split_once('x').unwrap();
                Resolution {
                    width: width.parse().unwrap(),
                    height: height.parse().unwrap(),
                }
            }),
            length: request
                .get("seconds")
                .and_then(Value::as_f64)
                .map(Length::Seconds),
            fps: None,
            seed: 0,
            num_inference_steps: None,
            guidance_scale: None,
            references,
            extra_params_json: Vec::new(),
        };
        assert_eq!(
            task(&spec),
            VideoTask::deserialize(&case["task"]).unwrap(),
            "{}",
            case["name"]
        );
        Self {
            spec,
            media: case["media"]
                .as_array()
                .unwrap()
                .iter()
                .map(media)
                .collect(),
        }
    }

    /// The request's prompt.
    pub(in crate::request) fn prompt(&self) -> &str {
        &self.spec.prompt
    }

    /// What the request generates, its request-only rules applied first as the server applies
    /// them before fetching media.
    pub(in crate::request) fn prepare(&self) -> Result<Generation, InputError> {
        let processor = processor();
        processor.check_request(&self.spec)?;
        processor.prepare(&self.spec, &self.media)
    }
}

/// The parameter a refusal names.
fn param(error: InputError) -> String {
    match error {
        InputError::Invalid { param, .. }
        | InputError::Capacity { param, .. }
        | InputError::PromptCapacity { param, .. } => param,
        InputError::Internal(message) => panic!("not a refusal: {message}"),
    }
}

/// A request of `seconds` at `size` with `references`.
fn request(size: Option<Resolution>, seconds: f64, references: Vec<Reference>) -> VideoConfig {
    VideoConfig {
        prompt: "a river".to_owned(),
        negative_prompt: None,
        size,
        length: Some(Length::Seconds(seconds)),
        fps: None,
        seed: 0,
        num_inference_steps: None,
        guidance_scale: None,
        references,
        extra_params_json: Vec::new(),
    }
}

/// A text request of `seconds` at `size`.
fn text(size: Option<Resolution>, seconds: f64) -> VideoConfig {
    request(size, seconds, Vec::new())
}

/// A reference of `kind` that conditions the generation as a whole.
fn reference_of(kind: ReferenceKind) -> Reference {
    Reference {
        kind,
        frame_index: None,
        start_time_seconds: None,
    }
}

fn audio_json(clip: &AudioClip) -> Value {
    json!({
        "start_sample": clip.start_sample,
        "source_samples": clip.source_samples,
        "samples": clip.samples,
        "latents": clip.latents,
    })
}

/// A prepared condition in the vectors' layout; `resolution` is the generated resolution. A condition's
/// video rows are its encoder units' rows.
fn condition_json(condition: &PreparedCondition, resolution: Resolution) -> Value {
    let vision = match &condition.vision {
        None => Value::Null,
        Some(Vision::Image { grid, tokens }) => json!({
            "grid": [grid.t, grid.h, grid.w],
            "tokens": tokens,
        }),
        Some(Vision::Video {
            grid,
            block_tokens,
            frame_indices,
            block_timestamps,
        }) => json!({
            "grid": [grid.t, grid.h, grid.w],
            "block_tokens": block_tokens,
            "frame_indices": frame_indices,
            "block_timestamps": block_timestamps,
        }),
    };
    let mut entry = json!({
        "index": condition.index,
        "video_rows": condition.latent_units(resolution).iter().sum::<u32>(),
        "audio_rows": condition.audio_rows,
        "vision": vision,
    });
    let fields = match condition.preparation {
        Preparation::Keyframe { role, cover_crop } => json!({
            "kind": "keyframe",
            "position": if role == ConditionRole::FirstFrame { "first" } else { "last" },
            "cover_crop": cover_crop,
        }),
        Preparation::Image(size) => {
            json!({"kind": "image", "resize": [size.width, size.height]})
        }
        Preparation::Audio(clip) => json!({"kind": "audio", "clip": audio_json(&clip)}),
        Preparation::Video(clip) => json!({
            "kind": "video",
            "resolution": [clip.resolution.width, clip.resolution.height],
            "start_frame": clip.start_frame,
            "clip_frames": clip.frames,
            "vae_frames": clip.vae_frames,
            "latent_frames": FRAMES.latent_frames(clip.vae_frames),
            "soundtrack": clip.soundtrack.as_ref().map(audio_json),
        }),
    };
    let entry_fields = entry.as_object_mut().unwrap();
    for (key, value) in fields.as_object().unwrap() {
        entry_fields.insert(key.clone(), value.clone());
    }
    entry
}

/// Durations align up to `17n + 5` frames within the served range, with the video latent
/// count the reference derives from them.
#[test]
fn durations_match_the_reference() {
    let processor = processor();
    for case in vectors()["duration_cases"].as_array().unwrap() {
        let seconds = case["seconds"].as_f64().unwrap();
        let generation = processor.prepare(&text(None, seconds), &[]);
        if case.get("error").is_some() {
            assert_eq!(param(generation.unwrap_err()), "seconds", "{case}");
            assert!(frame_count(seconds, 15.0).is_err(), "{case}");
            continue;
        }
        let generation = generation.unwrap();
        assert_eq!(
            u64::from(generation.num_frames),
            case["num_frames"],
            "{case}"
        );
        assert_eq!(
            u64::from(frame_count(seconds, 15.0).unwrap()),
            case["num_frames"]
        );
        assert_eq!(
            u64::from(FRAMES.latent_frames(generation.num_frames)),
            case["latent_frames"],
            "{case}"
        );
    }
}

/// Under the released sizing, image references resize to a 2048-pixel short edge and enter
/// the conditioner at the processor's grid.
#[test]
fn reference_images_match_the_reference() {
    let vectors = vectors();
    let vision = vision(&vectors);
    for case in vectors["reference_image_cases"].as_array().unwrap() {
        let (width, height) = pair(&case["size"]);
        let resized = reference_image_size(width, height, &released());
        if case.get("error").is_some() {
            assert!(resized.is_err(), "{case}");
            continue;
        }
        let resized = resized.unwrap();
        assert_eq!(resized, size(&case["resize"]), "{case}");
        let grid = vision.image_grid(resized.height, resized.width).unwrap();
        assert_eq!(
            json!([grid.t, grid.h, grid.w]),
            case["vision_grid"],
            "{case}"
        );
        assert_eq!(
            u64::from(vision.block_tokens(grid)),
            case["vision_tokens"],
            "{case}"
        );
        assert_eq!(u64::from(patch_rows(resized)), case["rows"], "{case}");
    }
}

/// A following keyframe's cover crop reproduces the reference's resize and crop box.
#[test]
fn keyframe_crops_match_the_reference() {
    for case in vectors()["keyframe_cases"].as_array().unwrap() {
        let (width, height) = pair(&case["size"]);
        let crop = cover_crop(width, height, size(&case["resolution"]));
        assert_eq!(json!(crop), case["cover_crop"], "{case}");
    }
}

/// A video's encoded frames split into the video encoder's 17-frame clips: each complete clip
/// yields five latent frames of rows and the padded last one two, which together are the
/// condition's rows. A still image is one unit.
#[test]
fn latent_units_partition_the_condition_rows() {
    let resolution = Resolution {
        width: 1344,
        height: 768,
    };
    let video = PreparedCondition {
        index: 0,
        preparation: Preparation::Video(VideoClip {
            resolution,
            start_frame: 0,
            frames: 124,
            vae_frames: 124,
            soundtrack: None,
        }),
        vision: None,
        audio_rows: 0,
    };
    // A video's units are its encoder windows.
    let units = video.latent_units(resolution);
    assert_eq!(units, [vec![5 * 1008; 7], vec![2 * 1008]].concat());
    assert_eq!(units.iter().sum::<u32>(), FRAMES.latent_frames(124) * 1008);

    // A reference image is one latent frame at its own size, a keyframe one at the generated
    // resolution.
    let image = PreparedCondition {
        preparation: Preparation::Image(Resolution {
            width: 3648,
            height: 2048,
        }),
        ..video.clone()
    };
    assert_eq!(image.latent_units(resolution), [7296]);
    let keyframe = PreparedCondition {
        preparation: Preparation::Keyframe {
            role: ConditionRole::FirstFrame,
            cover_crop: None,
        },
        ..video
    };
    assert_eq!(keyframe.latent_units(resolution), [1008]);
}

/// A sparse denoiser's tiles hold each condition's audio and pixels apart, and a video fills
/// the tiles of its token grid: a 1344x768 keyframe of 1008 rows takes eight 128-row tiles, an
/// audio clip of 80 rows one, and a 124-frame video of 37 latent frames of a 24 x 42 patch grid
/// the `ceil(37/4) * ceil(24/4) * ceil(42/8)` tiles of a `[4, 4, 8]` tile.
#[test]
fn condition_rows_count_whole_tiles() {
    let resolution = Resolution {
        width: 1344,
        height: 768,
    };
    let packing = ConditionPacking::tiled(u32::MAX, 128, [4, 4, 8]).unwrap();
    let keyframe = PreparedCondition {
        index: 0,
        preparation: Preparation::Keyframe {
            role: ConditionRole::FirstFrame,
            cover_crop: None,
        },
        vision: None,
        audio_rows: 0,
    };
    assert_eq!(
        condition_rows(std::slice::from_ref(&keyframe), resolution, &packing),
        8 * 128
    );

    let audio = PreparedCondition {
        preparation: Preparation::Audio(AudioClip {
            sample_rate: 32_000,
            start_sample: 0,
            source_samples: 32_000,
            samples: 32_000,
            latents: 40,
        }),
        audio_rows: 80,
        ..keyframe.clone()
    };
    let video = PreparedCondition {
        preparation: Preparation::Video(VideoClip {
            resolution,
            start_frame: 0,
            frames: 124,
            vae_frames: 124,
            soundtrack: None,
        }),
        ..keyframe.clone()
    };
    let video_tiles = 37_u32.div_ceil(4) * 24_u32.div_ceil(4) * 42_u32.div_ceil(8);
    assert_eq!(
        condition_rows(&[keyframe, audio, video], resolution, &packing),
        (8 + 1 + video_tiles) * 128
    );
}

/// Every prepared condition of the vectors is described with the rows its preparation counts,
/// in its encoder units, and its audio rows.
#[test]
fn described_conditions_carry_their_rows() {
    for case in vectors()["requests"].as_array().unwrap() {
        if case.get("expected").is_none() {
            continue;
        }
        let generation = Request::parse(case).prepare().unwrap();
        for condition in &generation.conditions {
            let described = condition.describe(generation.resolution);
            assert_eq!(
                described.latent_units,
                condition.latent_units(generation.resolution),
                "{}",
                case["name"]
            );
            assert_eq!(
                described.audio_rows, condition.audio_rows,
                "{}",
                case["name"]
            );
        }
    }
}

/// Reference videos resample to the 24 fps output rate, honour the start offset, keep a whole
/// VAE clip, and sample the reference's 2 fps vision blocks.
#[test]
fn reference_videos_match_the_reference() {
    let vectors = vectors();
    let vision = vision(&vectors);
    let sizing = released();
    for case in vectors["video_reference_cases"].as_array().unwrap() {
        let facts = video_facts(case);
        let start = case["start_seconds"].as_f64().unwrap();
        let frames = case["num_frames"].as_u64().unwrap() as u32;
        let prepared = video_reference(&facts, start, frames, &sizing, &vision);
        if case.get("error").is_some() {
            assert!(prepared.is_err(), "{case}");
            continue;
        }
        let (clip, seen) = prepared.unwrap();
        assert_eq!(clip.resolution, size(&case["resolution"]), "{case}");
        assert_eq!(u64::from(clip.start_frame), case["start_frame"], "{case}");
        assert_eq!(u64::from(clip.frames), case["clip_frames"], "{case}");
        assert_eq!(u64::from(clip.vae_frames), case["vae_frames"], "{case}");
        let latents = FRAMES.latent_frames(clip.vae_frames);
        assert_eq!(u64::from(latents), case["latent_frames"], "{case}");
        let Vision::Video {
            grid,
            block_tokens,
            frame_indices,
            block_timestamps,
        } = seen
        else {
            panic!("a video is seen as video blocks");
        };
        assert_eq!(json!(frame_indices), case["frame_indices"], "{case}");
        assert_eq!(json!(block_timestamps), case["block_timestamps"], "{case}");
        assert_eq!(json!([grid.t, grid.h, grid.w]), case["vision_grid"]);
        assert_eq!(u64::from(block_tokens), case["block_tokens"], "{case}");
        assert_eq!(
            u64::from(latents * patch_rows(clip.resolution)),
            case["rows"],
            "{case}"
        );
    }
}

/// A reference is only ever reduced unless the deployment enlarges: an image above the short
/// edge and a video above the resolution of its aspect scale down as the released pipeline scales
/// them, and smaller ones keep their own size on the resolution grid.
#[test]
fn references_are_enlarged_only_on_request() {
    let sized = |width, height| Resolution { width, height };
    let (reduced, released) = (reduced(), released());
    let image = |width, height, sizing: &ReferenceSizing| {
        reference_image_size(width, height, sizing).unwrap()
    };
    // 1080 rounds to 34 patches; 768 is already on the grid.
    assert_eq!(image(1920, 1080, &reduced), sized(1920, 1088));
    assert_eq!(image(768, 768, &reduced), sized(768, 768));
    assert_eq!(image(768, 768, &released), sized(2048, 2048));
    // A 2304-pixel short edge exceeds 2048 and is reduced either way.
    for sizing in [&reduced, &released] {
        assert_eq!(image(4096, 2304, sizing), sized(3648, 2048));
    }
    // A smaller short edge reduces further and still never enlarges.
    let half = ReferenceSizing {
        image_short_edge: 1024,
        ..reduced
    };
    assert_eq!(image(2560, 1440, &half), sized(1824, 1024));
    assert_eq!(image(768, 768, &half), sized(768, 768));
    // The 1:4 to 4:1 bound holds at any size.
    assert!(reference_image_size(4100, 1000, &reduced).is_err());

    let vision = vision(&vectors());
    let video = |width: u32, height: u32, sizing: &ReferenceSizing| {
        // Only the display aspect's ratio matters to the resolution rule.
        let facts = VideoMetadata {
            display_width: u64::from(width),
            display_height: u64::from(height),
            width,
            height,
            frame_rate: FrameRate {
                numerator: 24,
                denominator: 1,
            },
            frames: 48,
            soundtrack: None,
        };
        video_reference(&facts, 0.0, 124, sizing, &vision)
            .unwrap()
            .0
            .resolution
    };
    // 720p holds fewer pixels than the 16:9 resolution: 720 is 22.5 patches and rounds half to
    // even. 1080p is reduced to the resolution.
    assert_eq!(video(1280, 720, &reduced), sized(1280, 704));
    assert_eq!(video(1920, 1080, &reduced), sized(1344, 768));
    assert_eq!(video(1280, 720, &released), sized(1344, 768));
}

/// A reference video runs at 23.976 to 60 frames per second, both included.
#[test]
fn a_reference_video_runs_at_the_frame_rates_the_rules_take() {
    let vision = vision(&vectors());
    let sizing = released();
    let at = |numerator: u32, denominator: u32| {
        let facts = VideoMetadata {
            display_width: 16,
            display_height: 9,
            width: 1344,
            height: 768,
            frame_rate: FrameRate {
                numerator,
                denominator,
            },
            frames: 240,
            soundtrack: None,
        };
        video_reference(&facts, 0.0, 124, &sizing, &vision)
    };
    for (numerator, denominator) in [(2997, 125), (24000, 1001), (30, 1), (60, 1)] {
        assert!(
            at(numerator, denominator).is_ok(),
            "{numerator}/{denominator}"
        );
    }
    for (numerator, denominator) in [(2997, 126), (15, 1), (60001, 1000), (120, 1)] {
        let error = at(numerator, denominator).unwrap_err();
        assert!(error.contains("frames per second"), "{error}");
    }
}

/// The sizing reads the processor options a deployment states, absent ones keeping their
/// defaults (the image edge the denoiser declares), and refuses an option the processor does
/// not take; its short edge lies on the resolution grid up to the declared edge.
#[test]
fn the_sizing_reads_processor_options() {
    let read = |options: Value, limits: &ReferenceLimits| {
        ReferenceSizing::from_options(options.as_object().unwrap(), limits)
    };
    let limits = &REFERENCE_LIMITS;
    assert_eq!(read(json!({}), limits), Ok(reduced()));
    assert_eq!(
        read(json!({"enlarge_references": true}), limits),
        Ok(released())
    );
    assert_eq!(
        read(json!({"reference_image_short_edge": 1024}), limits),
        Ok(ReferenceSizing {
            image_short_edge: 1024,
            enlarge: false,
        })
    );
    for refused in [
        json!({"num_crops": 4}),
        json!({"enlarge_references": "yes"}),
        json!({"reference_image_short_edge": 1000}),
        json!({"reference_image_short_edge": 0}),
        json!({"reference_image_short_edge": 4096}),
    ] {
        assert!(read(refused.clone(), limits).is_err(), "{refused}");
    }
    assert!(read(json!({"reference_image_short_edge": 32}), limits).is_ok());

    // A denoiser that declares a smaller edge bounds the deployment's.
    let smaller = ReferenceLimits {
        image_short_edge: 1024,
        ..REFERENCE_LIMITS
    };
    assert_eq!(
        read(json!({}), &smaller).map(|sizing| sizing.image_short_edge),
        Ok(1024)
    );
    assert!(read(json!({"reference_image_short_edge": 2048}), &smaller).is_err());
    // A denoiser that takes no image reference sizes none.
    assert!(read(json!({}), &ReferenceLimits::default()).is_ok());
}

/// Soundtracks truncate at their native rate, resample to 32 kHz and pad to whole 800-sample
/// latents.
#[test]
fn audio_clips_match_the_reference() {
    for case in vectors()["audio_cases"].as_array().unwrap() {
        let clip = audio_clip(
            &audio_facts(case),
            case["start_seconds"].as_f64().unwrap(),
            case["num_frames"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_eq!(audio_json(&clip), case["clip"], "{case}");
    }
}

/// Whole requests resolve to the reference's resolution, frame counts, condition preparation,
/// vision grids and rows.
#[test]
fn requests_match_the_reference() {
    for case in vectors()["requests"].as_array().unwrap() {
        let Some(expected) = case.get("expected") else {
            continue;
        };
        let name = &case["name"];
        let generation = Request::parse(case).prepare().unwrap();
        assert_eq!(
            generation.resolution,
            size(&expected["resolution"]),
            "{name}"
        );
        assert_eq!(
            u64::from(generation.num_frames),
            expected["num_frames"],
            "{name}"
        );
        let video_rows: u32 = generation
            .conditions
            .iter()
            .flat_map(|condition| condition.latent_units(generation.resolution))
            .sum();
        let audio_rows: u32 = generation.conditions.iter().map(|c| c.audio_rows).sum();
        assert_eq!(
            u64::from(video_rows),
            expected["condition_video_rows"],
            "{name}"
        );
        assert_eq!(
            u64::from(audio_rows),
            expected["condition_audio_rows"],
            "{name}"
        );
        // A dense denoiser packs them row for row, so the rows a request's layout holds are
        // the reference's too.
        let dense = ConditionPacking::dense(u32::MAX);
        assert_eq!(
            u64::from(generation.condition_rows(&dense)),
            expected["condition_video_rows"].as_u64().unwrap()
                + expected["condition_audio_rows"].as_u64().unwrap(),
            "{name}"
        );
        let conditions: Vec<Value> = generation
            .conditions
            .iter()
            .map(|condition| condition_json(condition, generation.resolution))
            .collect();
        assert_eq!(Value::from(conditions), expected["conditions"], "{name}");
    }
}

/// Each refused request names the public parameter the reference blames, whether preparation
/// or the prompt refuses it.
#[test]
fn refused_requests_name_the_field() {
    for case in vectors()["requests"].as_array().unwrap() {
        let Some(error) = case.get("error") else {
            continue;
        };
        let request = Request::parse(case);
        let refusal = match request.prepare() {
            Ok(generation) => present(&CharacterTokenizer, &generation, request.prompt())
                .expect_err("the request was accepted"),
            Err(refusal) => refusal,
        };
        assert_eq!(param(refusal), error["param"], "{}", case["name"]);
    }
}

const LANDSCAPE: Resolution = Resolution {
    width: 1344,
    height: 768,
};

/// A deployment serves only the resolutions its workers prepare; another size is refused before
/// any media is needed.
#[test]
fn prepared_resolutions_restrict_the_size() {
    let processor = serving(vec![served(768, "16:9", 1344, 768)]);
    let generation = processor.prepare(&text(None, 5.0), &[]).unwrap();
    assert_eq!(generation.resolution, LANDSCAPE);

    let portrait = Resolution {
        width: 768,
        height: 1344,
    };
    let error = processor
        .check_request(&text(Some(portrait), 5.0))
        .unwrap_err();
    assert_eq!(param(error), "size");
}

/// A deployment that declares 480p resolutions serves them: a stated size is the resolution the
/// deployment declares, a request without one takes the deployment's first resolution, and a size
/// it did not prepare is refused before any media is needed.
#[test]
fn declared_resolutions_are_the_sizes_served() {
    let resolution = |width, height| Resolution { width, height };
    let processor = serving(vec![
        served(768, "16:9", 1344, 768),
        served(480, "21:9", 992, 416),
        served(480, "16:9", 832, 480),
    ]);
    for (size, expected) in [
        (Some(resolution(992, 416)), resolution(992, 416)),
        (Some(resolution(832, 480)), resolution(832, 480)),
        (None, LANDSCAPE),
    ] {
        let generation = processor.prepare(&text(size, 5.0), &[]).unwrap();
        assert_eq!(generation.resolution, expected, "{size:?}");
    }
    for size in [resolution(1280, 720), resolution(768, 768)] {
        let error = processor.check_request(&text(Some(size), 5.0)).unwrap_err();
        assert!(error.to_string().contains("is not served"), "{error}");
        assert_eq!(param(error), "size");
    }

    // The first resolution a deployment names is its default, whatever its ratio.
    let wide_first = serving(vec![served(480, "21:9", 992, 416)]);
    let generation = wide_first.prepare(&text(None, 5.0), &[]).unwrap();
    assert_eq!(generation.resolution, resolution(992, 416));
}

/// An `fl2va` request without a size takes the resolution its first keyframe sets through the
/// resolution rule, at its 768-pixel short edge, but only onto a resolution the deployment declares.
#[test]
fn a_keyframe_resolution_lands_on_a_declared_resolution() {
    let processor = serving(vec![served(768, "16:9", 1344, 768)]);
    let first = Reference {
        kind: ReferenceKind::Image,
        frame_index: Some(0),
        start_time_seconds: None,
    };
    let keyframed = request(None, 5.0, vec![first]);
    assert!(processor.check_request(&keyframed).is_ok());
    let keyframe = |width, height| [MediaMetadata::Image(ImageMetadata { width, height })];
    // A 7:4 keyframe at a 768-pixel short edge is 1344x768, the declared resolution.
    let generation = processor.prepare(&keyframed, &keyframe(1400, 800)).unwrap();
    assert_eq!(generation.resolution, LANDSCAPE);
    // A 4:3 keyframe sets 1024x768, which the deployment does not serve.
    let error = processor
        .prepare(&keyframed, &keyframe(1024, 768))
        .unwrap_err();
    assert_eq!(param(error), "size");
}

/// A stated frame count is served when the deployment's own durations generate it: a 5-second
/// deployment serves the 124 frames 5 seconds align to, though they last 5.17 seconds, and no
/// longer count.
#[test]
fn a_frame_count_of_the_served_durations_is_served() {
    let processor = processor().with_max_seconds(5.0);
    let frames = |count| VideoConfig {
        length: Some(Length::Frames(count)),
        ..text(None, 5.0)
    };

    let generation = processor.prepare(&frames(124), &[]).unwrap();
    assert_eq!(generation.num_frames, 124);
    assert_eq!(
        generation.num_frames,
        processor.prepare(&text(None, 5.0), &[]).unwrap().num_frames,
        "a frame count and the duration that generates it resolve alike"
    );
    // The fewest frames 4 seconds generate, and none fewer or more.
    assert!(processor.check_request(&frames(107)).is_ok());
    for count in [90, 141] {
        let error = processor.check_request(&frames(count)).unwrap_err();
        assert_eq!(param(error), "num_frames", "{count}");
    }
}

/// A request that states no length takes it from its one soundtrack: one whose references
/// carry no audio, or two audio tracks, is refused before any media is fetched, and a video
/// whose soundtrack is unknown before its media is probed may set it.
#[test]
fn a_length_is_stated_or_follows_one_soundtrack() {
    let processor = processor();
    let unstated = |references: Vec<Reference>| VideoConfig {
        length: None,
        ..request(None, 5.0, references)
    };
    let (image, video, audio) = (
        reference_of(ReferenceKind::Image),
        reference_of(ReferenceKind::Video),
        reference_of(ReferenceKind::Audio),
    );
    for references in [vec![image], vec![image, audio, audio], Vec::new()] {
        let error = processor.check_request(&unstated(references)).unwrap_err();
        assert_eq!(param(error), "seconds");
    }
    assert!(
        processor
            .check_request(&unstated(vec![image, video]))
            .is_ok()
    );
    assert!(
        processor
            .check_request(&unstated(vec![image, audio]))
            .is_ok()
    );
}

/// The served maximum duration narrows the model's own range.
#[test]
fn max_seconds_bounds_the_duration() {
    let processor = processor().with_max_seconds(8.0);
    let error = processor.check_request(&text(None, 10.0)).unwrap_err();
    assert_eq!(param(error), "seconds");
}

/// A `ref2va` request carries at most the references its denoiser declares, of each kind and
/// in all, and each refusal names what it bounds.
#[test]
fn reference_counts_are_bounded_by_the_declared_limits() {
    let refusal = |processor: &H3Processor, references: Vec<Reference>| match processor
        .check_request(&request(None, 5.0, references))
    {
        Err(InputError::Invalid { param, message }) => {
            assert_eq!(param, "input_references");
            message
        }
        other => panic!("the references were not refused: {other:?}"),
    };
    let (image, video, audio) = (
        reference_of(ReferenceKind::Image),
        reference_of(ReferenceKind::Video),
        reference_of(ReferenceKind::Audio),
    );

    let released = processor();
    assert_eq!(
        refusal(&released, vec![image; 10]),
        "at most 9 image references, got 10"
    );
    let mut every_kind = vec![image; 9];
    every_kind.extend([video; 3]);
    every_kind.push(audio);
    assert_eq!(
        refusal(&released, every_kind),
        "at most 12 references, got 13"
    );

    let narrow = processor().with_references(ReferenceLimits {
        images: 2,
        videos: 1,
        audios: 1,
        total: 3,
        ..REFERENCE_LIMITS
    });
    assert!(
        narrow
            .check_request(&request(None, 5.0, vec![image, image, video]))
            .is_ok()
    );
    for (references, bound) in [
        (vec![image; 3], "at most 2 image references"),
        (vec![image, video, video], "at most 1 video references"),
        (vec![image, audio, audio], "at most 1 audio references"),
        (vec![image, image, video, audio], "at most 3 references"),
    ] {
        assert!(refusal(&narrow, references).contains(bound), "{bound}");
    }
}

/// A task outside the placed denoiser's set is refused first, on the references that select
/// it.
#[test]
fn only_served_tasks_are_accepted() {
    let processor = processor().with_tasks(vec![VideoTask::ReferenceToVideoAudio]);
    let error = processor.check_request(&text(None, 5.0)).unwrap_err();
    assert_eq!(param(error), "input_references");
}
