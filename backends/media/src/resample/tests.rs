//! The resamplers' identities and refusals. LANCZOS agreement with Pillow is tested against
//! checked-in fixtures in `tests/resample.rs`; sinc agreement with torchaudio runs here under
//! `ffmpeg` since `sinc_resample` is internal to that build.

use super::lanczos_resize;
#[cfg(feature = "ffmpeg")]
use super::sinc_resample;

#[test]
fn lanczos_resizes_to_the_same_size_as_a_copy() {
    let source: Vec<u8> = (0..(4 * 3 * 3)).map(|value| value as u8 * 5).collect();
    let actual = lanczos_resize(&source, 4, 3, 4, 3).unwrap();
    assert_eq!(actual, source);
}

#[test]
fn lanczos_refuses_a_mismatched_extent() {
    let source = vec![0u8; 4 * 3 * 3 - 1];
    assert!(lanczos_resize(&source, 4, 3, 8, 6).is_err());
    assert!(lanczos_resize(&[], 0, 3, 8, 6).is_err());
}

#[cfg(feature = "ffmpeg")]
#[test]
fn sinc_at_an_unchanged_rate_is_a_copy() {
    let input: Vec<f32> = (0..20).map(|value| value as f32 / 8.0).collect();
    let actual = sinc_resample(&input, 2, 10, 16_000, 16_000).unwrap();
    assert_eq!(actual, input);
}

#[cfg(feature = "ffmpeg")]
#[test]
fn sinc_refuses_a_mismatched_extent() {
    let input = vec![0.0f32; 19];
    assert!(sinc_resample(&input, 2, 10, 16_000, 8_000).is_err());
    assert!(sinc_resample(&input, 1, 19, 0, 8_000).is_err());
}

#[cfg(feature = "ffmpeg")]
#[test]
fn sinc_matches_torchaudio() {
    const TOLERANCE: f32 = 1e-5;
    const MANIFEST: &str = include_str!("../../tests/fixtures/resample/sinc/cases.txt");
    macro_rules! case {
        ($name:literal) => {
            (
                $name,
                include_bytes!(concat!("../../tests/fixtures/resample/sinc/", $name, ".in"))
                    .as_slice(),
                include_bytes!(concat!(
                    "../../tests/fixtures/resample/sinc/",
                    $name,
                    ".out"
                ))
                .as_slice(),
            )
        };
    }
    const CASES: &[(&str, &[u8], &[u8])] = &[
        case!("mono_down"),
        case!("stereo_up"),
        case!("same"),
        case!("ratio"),
    ];
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };
    let mut seen = 0usize;
    for line in MANIFEST.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let (name, input_bytes, expected_bytes) = *CASES
            .iter()
            .find(|(name, _, _)| *name == fields[0])
            .unwrap_or_else(|| panic!("the fixture case {} is not embedded", fields[0]));
        let values: Vec<usize> = fields[1..]
            .iter()
            .map(|value| value.parse().expect("a numeric field"))
            .collect();
        let (channels, orig, new, length) =
            (values[0], values[1] as u32, values[2] as u32, values[3]);
        let input = floats(input_bytes);
        let expected = floats(expected_bytes);
        let actual = sinc_resample(&input, channels, length, orig, new).unwrap();
        assert_eq!(actual.len(), expected.len(), "sinc case {name}");
        for (index, (value, reference)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (value - reference).abs() <= TOLERANCE,
                "sinc case {name} sample {index}: {value} against {reference}",
            );
        }
        seen += 1;
    }
    assert_eq!(seen, CASES.len());
}

/// Extents whose buffers overflow, or exceed the bound on what one resample holds
/// (`limits::OUTPUT_BYTES`), are refused as invalid before anything is allocated.
#[test]
fn rasters_beyond_the_resample_bound_are_refused() {
    use crate::Error;

    // 4294853786 x 1431693603 x 3 bytes is 2^64 + 41258, which wraps to 41258 unchecked.
    let source = vec![0u8; 41_258];
    let wrapping = lanczos_resize(
        &source,
        4_294_853_786,
        1_431_693_603,
        4_294_853_786,
        1_431_693_603,
    );
    assert!(matches!(wrapping, Err(Error::Invalid(_))), "{wrapping:?}");

    // A column turned into a row passes through a 65535 x 65535 intermediate raster.
    let column = vec![0u8; 65_535 * 3];
    let turned = lanczos_resize(&column, 1, 65_535, 65_535, 1);
    assert!(matches!(turned, Err(Error::Invalid(_))), "{turned:?}");

    #[cfg(feature = "ffmpeg")]
    {
        // Coprime rates need 48001 filters of 44114 taps.
        let coprime = sinc_resample(&[0.0; 2], 1, 2, 44_100, 48_001);
        assert!(matches!(coprime, Err(Error::Invalid(_))), "{coprime:?}");
    }
}

#[cfg(feature = "ffmpeg")]
#[test]
fn sinc_resample_stops_when_call_deadline_expires() {
    use std::time::{Duration, Instant};

    use crate::Error;
    use crate::limits::{CallDeadline, OUTPUT_BYTES};

    let expired = CallDeadline::at(Instant::now() - Duration::from_millis(1));
    let result =
        super::sinc_resample_with_limits(&[0.0; 64], 1, 64, 44_100, 16_000, OUTPUT_BYTES, expired);
    assert!(matches!(result, Err(Error::Codec(_))), "{result:?}");
}

/// Concurrent large resizes produce bit-identical rasters across thread budgets and enforce
/// caller-configured `output_bytes` limits before allocating intermediate rasters.
#[test]
fn concurrent_lanczos_resizes_are_deterministic() {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use crate::Error;
    use crate::limits::ChildLimits;
    use crate::resample::lanczos_resize_with_limits;
    use crate::subprocess::SupervisedClient;

    let (width, height) = (320_u32, 256_u32);
    let (out_width, out_height) = (384_u32, 300_u32);
    let source: Vec<u8> = (0..(width as usize * height as usize * 3))
        .map(|i| ((i.wrapping_mul(37) ^ (i >> 3)) & 0xff) as u8)
        .collect();

    let single = ChildLimits {
        decoder_threads: NonZeroUsize::MIN,
        ..ChildLimits::for_host()
    };
    let baseline =
        lanczos_resize_with_limits(&source, width, height, out_width, out_height, &single).unwrap();

    let multi = ChildLimits {
        decoder_threads: NonZeroUsize::new(4).unwrap(),
        ..ChildLimits::for_host()
    };
    let client = Arc::new(SupervisedClient::new().with_limits(multi));
    assert_eq!(client.limits(), multi);

    let handles: Vec<_> = (0..6)
        .map(|_| {
            let client = Arc::clone(&client);
            let input = source.clone();
            std::thread::spawn(move || {
                client
                    .lanczos_resize(&input, width, height, out_width, out_height)
                    .unwrap()
            })
        })
        .collect();
    for handle in handles {
        let actual = handle.join().unwrap();
        assert_eq!(actual, baseline);
    }

    // Caller-configured `output_bytes` ceiling is enforced before allocating intermediate rasters.
    let tight = ChildLimits {
        output_bytes: source.len(),
        decoder_threads: NonZeroUsize::new(2).unwrap(),
        ..ChildLimits::for_host()
    };
    let tight_client = SupervisedClient::new().with_limits(tight);
    let refused = tight_client.lanczos_resize(&source, width, height, out_width, out_height);
    assert!(matches!(refused, Err(Error::Invalid(_))), "{refused:?}");
}
