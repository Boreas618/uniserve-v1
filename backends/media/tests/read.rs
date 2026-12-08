//! The audio and video condition readers against the outputs of the libraries
//! whose behaviour they implement.
//!
//! The fixtures under `fixtures/read/` were written by its `generate.py` with
//! the library versions its metadata pins: PyAV's decode and torchaudio's
//! resample for the tracks, and FFmpeg 8.1's command-line tool for the
//! reference videos' frames. Each kind's `cases.txt` names its cases and their
//! transforms; the media and each case's expected bytes are embedded here from
//! the files beside it.

// Always true in an integration test crate; it makes clippy treat the helpers
// below as test code, where a failed unwrap is the test's failure report.
#![cfg(test)]

mod common;

use std::io::Write as _;

use common::{Embedded, cases, difference};
use media::{AudioTransform, VideoClip, read_audio, read_video};

/// The case `$name` of the fixture kind `$kind`: its media file `$media` and
/// its expected output `$name.out`.
macro_rules! case {
    ($kind:literal, $name:literal, $media:literal) => {
        (
            $name,
            include_bytes!(concat!("fixtures/read/", $kind, "/", $media)).as_slice(),
            include_bytes!(concat!("fixtures/read/", $kind, "/", $name, ".out")).as_slice(),
        )
    };
}

const AUDIO_MANIFEST: &str = include_str!("fixtures/read/audio/cases.txt");
const AUDIO: &[Embedded] = &[
    case!("audio", "stereo", "stereo.wav"),
    case!("audio", "mono", "mono.wav"),
    case!("audio", "noop", "noop.wav"),
];

const VIDEO_MANIFEST: &str = include_str!("fixtures/read/video/cases.txt");
const VIDEOS: &[Embedded] = &[
    case!("video", "scaled", "clip.mp4"),
    case!("video", "native", "clip.mp4"),
    case!("video", "soundtrack", "soundtrack.mp4"),
];

/// The soundtrack of `soundtrack.mp4`: its transform's fields and the
/// expected `[samples, 2]` floats.
const SOUNDTRACK_TRANSFORM: &str = include_str!("fixtures/read/video/soundtrack.audio.txt");
const SOUNDTRACK: &[u8] = include_bytes!("fixtures/read/video/soundtrack.audio");

struct AudioCase {
    name: &'static str,
    media: &'static [u8],
    transform: AudioTransform,
    expected: Vec<f32>,
}

struct VideoCase {
    name: &'static str,
    media: &'static [u8],
    clip: VideoClip,
    expected: &'static [u8],
}

/// An audio transform from its manifest fields:
/// `native_rate start source_samples samples rate`.
fn audio_transform(values: &[usize]) -> AudioTransform {
    AudioTransform {
        native_rate: values[0] as u32,
        start: values[1],
        source_samples: values[2],
        samples: values[3],
        rate: values[4] as u32,
    }
}

fn audio_cases() -> Vec<AudioCase> {
    cases(AUDIO_MANIFEST, AUDIO)
        .into_iter()
        .map(|((name, media, expected), values)| AudioCase {
            name,
            media,
            transform: audio_transform(&values),
            expected: floats(expected),
        })
        .collect()
}

fn video_cases() -> Vec<VideoCase> {
    cases(VIDEO_MANIFEST, VIDEOS)
        .into_iter()
        .map(|((name, media, expected), values)| VideoCase {
            name,
            media,
            clip: VideoClip {
                frame_rate: values[0] as u32,
                resolution: (values[1] as u32, values[2] as u32),
                frames: values[3] as u32,
                // These clips' pixel rows cover every frame they decode.
                vae_frames: values[3] as u32,
                start_frame: values[4] as u32,
            },
            expected,
        })
        .collect()
}

/// The float32 samples of little-endian bytes.
fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

/// A reference video as the server hands it to the reader: a seekable file.
fn video_file(media: &[u8]) -> std::fs::File {
    let mut file = tempfile::tempfile().expect("a scratch file");
    file.write_all(media).expect("writing the reference video");
    file
}

/// The largest difference between two float sequences of one length.
fn largest_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0f32, f32::max)
}

/// The bound on a resampled sample's difference from torchaudio's: the
/// resampler implements torchaudio's mathematics in its own summation order,
/// and both round in float32, so the two differ by a few rounding steps of a
/// unit-amplitude signal.
const SAMPLE_TOLERANCE: f32 = 1e-5;

/// The bound on a decoded reference frame's per-channel difference from the
/// fixture's.
const VIDEO_TOLERANCE: u8 = 2;

#[test]
fn audio_decodes_and_resamples_like_torchaudio() {
    for case in audio_cases() {
        let mut actual = vec![0.0f32; case.transform.samples * 2];
        read_audio(case.media, &case.transform, &mut actual)
            .unwrap_or_else(|error| panic!("audio case {} failed: {error}", case.name));
        let error = largest_error(&actual, &case.expected);
        assert!(
            error <= SAMPLE_TOLERANCE,
            "audio case {} differs from torchaudio by {error}",
            case.name
        );
    }
}

#[test]
fn reference_videos_decode_to_the_frames_of_ffmpegs_filter_chain() {
    for case in video_cases() {
        let file = video_file(case.media);
        let mut actual = vec![0u8; case.expected.len()];
        read_video(&file, &case.clip, &mut actual)
            .unwrap_or_else(|error| panic!("video case {} failed: {error}", case.name));
        // The entropy decoder is exact; swscale's LANCZOS is deterministic for
        // one build, and another build (another CPU's vector code) may round a
        // sample differently.
        let difference = difference(&actual, case.expected);
        assert!(
            difference <= VIDEO_TOLERANCE,
            "video case {} differs from FFmpeg's frames by {difference} per channel",
            case.name
        );
    }
}

#[test]
fn reference_video_soundtrack_decodes_like_torchaudio() {
    let case = &video_cases()[2];
    let values: Vec<usize> = SOUNDTRACK_TRANSFORM
        .split_whitespace()
        .map(|value| value.parse().expect("a numeric field"))
        .collect();
    let transform = audio_transform(&values);
    let expected = floats(SOUNDTRACK);
    let mut samples = vec![0.0f32; transform.samples * 2];
    read_audio(case.media, &transform, &mut samples).expect("soundtrack decodes");
    let error = largest_error(&samples, &expected);
    assert!(
        error <= SAMPLE_TOLERANCE,
        "the soundtrack differs from torchaudio by {error}"
    );
}
