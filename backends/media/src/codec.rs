//! Output codecs: one media unit's H.264 stream and one request's AAC track.
//!
//! A media unit is `frames` RGB24 frames of `height` x `width`, encoded by a
//! fresh H.264 (`libx264`) session so that its first frame is a keyframe,
//! then muxed into a self-contained MP4. The soundtrack is one AAC MP4 over
//! the video's duration.

#[cfg(feature = "ffmpeg")]
use std::ffi::CStr;

#[cfg(feature = "ffmpeg")]
use crate::ffi::ShimBuffer;
#[cfg(not(feature = "ffmpeg"))]
use crate::limits::OUTPUT_BYTES;
use crate::limits::elements_within;
#[cfg(feature = "ffmpeg")]
use crate::limits::{CallDeadline, ChildLimits};

pub use crate::types::Rgb24Frames;

/// One output encoder: which FFmpeg encoder, with which private options, slice
/// threads and bit rate. Its context starts from the encoder's own option
/// defaults.
#[cfg(feature = "ffmpeg")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Encoder {
    /// The encoder, as FFmpeg names it.
    pub(crate) name: &'static CStr,
    /// Its private options: `key=value` pairs separated by `:`, FFmpeg's
    /// option-string syntax. Every option must be one the encoder takes.
    pub(crate) options: &'static CStr,
    /// Slice threads: an encoder that codes slices in parallel codes every
    /// frame as this many slices.
    pub(crate) threads: u32,
    /// Bits per second; 0 leaves the rate to the encoder's own rate control.
    pub(crate) bit_rate: u32,
}

/// Builds the video encoder specification (`libx264` at `preset=ultrafast:tune=zerolatency`,
/// baseline CAVLC without B-frames under its own rate control) using the caller's slice thread
/// budget (`ChildLimits::decoder_threads`).
#[cfg(feature = "ffmpeg")]
pub(crate) fn video_encoder(threads: usize) -> Encoder {
    Encoder {
        name: c"libx264",
        options: c"preset=ultrafast:tune=zerolatency",
        threads: u32::try_from(threads.max(1)).unwrap_or(u32::MAX),
        bit_rate: 0,
    }
}

/// The audio encoder of every served container: FFmpeg's AAC encoder with its
/// fast coder at 144 kb/s. It codes on the calling thread; it has no slice
/// threads.
#[cfg(feature = "ffmpeg")]
pub(crate) const AUDIO_ENCODER: Encoder = Encoder {
    name: c"aac",
    options: c"aac_coder=fast",
    threads: 1,
    bit_rate: 144_000,
};

/// The channels of the interleaved int16 PCM a track encode takes ([`encode_audio_track`]):
/// stereo, which [`AUDIO_ENCODER`] codes as two planes.
pub(crate) const PCM_CHANNELS: u32 = 2;

#[cfg(feature = "ffmpeg")]
fn encoder_spec(encoder: &Encoder) -> crate::ffi::EncoderConfig {
    (
        encoder.name,
        encoder.options,
        encoder.threads,
        encoder.bit_rate,
    )
}

/// Verifies that the FFmpeg runtime provides both encoders under `limits`.
#[cfg(feature = "ffmpeg")]
pub(crate) fn require_codecs_with_limits(limits: &ChildLimits) -> crate::Result<()> {
    let video = video_encoder(limits.decoder_threads.get());
    crate::ffi::require_codecs(encoder_spec(&video), encoder_spec(&AUDIO_ENCODER))
}

/// Validates RGB24 video unit extents and frame rate against `max_bytes`, returning the frame
/// count.
fn validate_video_unit(
    frames: Rgb24Frames<'_>,
    frame_rate: u32,
    max_bytes: usize,
) -> crate::Result<u32> {
    let Some(frame_bytes) = frames.checked_frame_bytes() else {
        return Err(crate::Error::invalid(
            "video capture has invalid RGB24 dimensions",
        ));
    };
    let count = frames.frames();
    if frames.height == 0 || frames.width == 0 || count < 1 {
        return Err(crate::Error::invalid(
            "video capture has invalid RGB24 dimensions",
        ));
    }
    if frames.width > (i32::MAX / 3) as u32
        || frames.height > i32::MAX as u32
        || count > i32::MAX as usize
    {
        return Err(crate::Error::invalid(
            "video capture has invalid RGB24 dimensions",
        ));
    }
    let expected = elements_within::<u8>(
        "a video capture",
        &[count, frames.height as usize, frames.width as usize, 3],
        max_bytes,
    )?;
    if frames.pixels.len() != expected || frame_bytes == 0 {
        return Err(crate::Error::invalid(
            "video capture has invalid RGB24 dimensions",
        ));
    }
    if frame_rate < 1 || frame_rate > i32::MAX as u32 {
        return Err(crate::Error::invalid(
            "video frame rate must be a positive integer",
        ));
    }
    Ok(count as u32)
}

/// Encodes one media unit into a self-contained MP4 starting at a keyframe.
///
/// Frame timestamps start at zero in every unit; the container assembly shifts
/// them onto the request's timeline ([`crate::mux::Mp4Muxer::append`]).
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the frames hold no frame, are not exactly
/// `height * width * 3` bytes per frame, exceed [`crate::limits::OUTPUT_BYTES`],
/// or the frame rate is not positive; [`crate::Error::Codec`] when the encoder
/// or muxer fails.
pub fn encode_video_unit(frames: Rgb24Frames<'_>, frame_rate: u32) -> crate::Result<Vec<u8>> {
    #[cfg(feature = "ffmpeg")]
    {
        let limits = ChildLimits::for_host();
        let deadline = CallDeadline::after(limits.call_deadline);
        encode_video_unit_shim(frames, frame_rate, &limits, deadline).map(ShimBuffer::into_vec)
    }
    #[cfg(not(feature = "ffmpeg"))]
    {
        use proto::media::ArtifactMedia as _;
        validate_video_unit(frames, frame_rate, OUTPUT_BYTES)?;
        let mapped = crate::subprocess::shared_client().encode_video_unit(frames, frame_rate)?;
        Ok(mapped.bytes().to_vec())
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn encode_video_unit_shim(
    frames: Rgb24Frames<'_>,
    frame_rate: u32,
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> crate::Result<ShimBuffer<u8>> {
    let count = validate_video_unit(frames, frame_rate, limits.output_bytes)?;
    let encoder = video_encoder(limits.decoder_threads.get());
    crate::ffi::encode_video_unit(
        encoder_spec(&encoder),
        frames,
        count,
        frame_rate,
        limits,
        deadline,
    )
}

/// Validates stereo PCM track arguments against `max_bytes`, returning the total `i16` element
/// count (`samples * PCM_CHANNELS`).
fn validate_audio_track(
    pcm: &[i16],
    samples: usize,
    rate: u32,
    max_bytes: usize,
) -> crate::Result<usize> {
    let channels = PCM_CHANNELS as usize;
    if !pcm.len().is_multiple_of(channels) {
        return Err(crate::Error::invalid(
            "audio capture has invalid stereo dimensions",
        ));
    }
    if samples < 1 || rate < 1 || samples > i32::MAX as usize || rate > i32::MAX as u32 {
        return Err(crate::Error::invalid(
            "audio track length and rate must be positive",
        ));
    }
    elements_within::<i16>("an audio track", &[samples, channels], max_bytes)
}

/// Encodes interleaved stereo int16 PCM as a self-contained AAC MP4.
///
/// The track is truncated or zero-padded to `samples` (the video's duration at
/// `rate`), encoded in planar frames, the last one zero-padded when it does not
/// fill.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when `pcm` is not a whole number of samples of every channel,
/// `samples` or `rate` are not positive, or the track exceeds [`crate::limits::OUTPUT_BYTES`];
/// [`crate::Error::Codec`] when the encoder or muxer fails.
pub fn encode_audio_track(pcm: &[i16], samples: usize, rate: u32) -> crate::Result<Vec<u8>> {
    #[cfg(feature = "ffmpeg")]
    {
        let limits = ChildLimits::for_host();
        let deadline = CallDeadline::after(limits.call_deadline);
        encode_audio_track_shim(pcm, samples, rate, &limits, deadline).map(ShimBuffer::into_vec)
    }
    #[cfg(not(feature = "ffmpeg"))]
    {
        use proto::media::ArtifactMedia as _;
        validate_audio_track(pcm, samples, rate, OUTPUT_BYTES)?;
        let mapped = crate::subprocess::shared_client().encode_audio_track(pcm, samples, rate)?;
        Ok(mapped.bytes().to_vec())
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn encode_audio_track_shim(
    pcm: &[i16],
    samples: usize,
    rate: u32,
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> crate::Result<ShimBuffer<u8>> {
    let total_elements = validate_audio_track(pcm, samples, rate, limits.output_bytes)?;
    let channels = PCM_CHANNELS as usize;
    // The soundtrack is the video's duration: samples past the captured track
    // are silence, and captured samples past that duration are dropped.
    let available = pcm.len() / channels;
    if available >= samples {
        crate::ffi::encode_audio_track(
            encoder_spec(&AUDIO_ENCODER),
            &pcm[..total_elements],
            samples as u32,
            rate,
            limits,
            deadline,
        )
    } else {
        let mut padded = Vec::with_capacity(total_elements);
        padded.extend_from_slice(pcm);
        padded.resize(total_elements, 0);
        crate::ffi::encode_audio_track(
            encoder_spec(&AUDIO_ENCODER),
            &padded,
            samples as u32,
            rate,
            limits,
            deadline,
        )
    }
}

/// Samples of the soundtrack at the audio rate: the video's duration,
/// `frames * audio_rate / frame_rate`, rounded half to even.
pub(crate) fn audio_samples(frames: usize, frame_rate: u32, audio_rate: u32) -> usize {
    let numerator = frames as u128 * audio_rate as u128;
    let denominator = frame_rate as u128;
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let twice = 2 * remainder;
    let rounded = if twice > denominator || (twice == denominator && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    };
    // A count this large cannot arise from a served request; saturating keeps
    // the arithmetic total.
    usize::try_from(rounded).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::{Rgb24Frames, audio_samples, encode_audio_track, encode_video_unit};
    use crate::Error;

    #[test]
    fn a_soundtrack_is_the_video_duration_rounded_half_to_even() {
        // 39 frames at 24 fps are 1.625 s: 52 000 samples at 32 kHz.
        assert_eq!(audio_samples(39, 24, 32_000), 52_000);
        assert_eq!(audio_samples(24, 24, 48_000), 48_000);
        // Half a sample rounds to the even count.
        assert_eq!(audio_samples(1, 2, 1), 0);
        assert_eq!(audio_samples(3, 2, 1), 2);
        assert_eq!(audio_samples(1, 3, 1), 0);
        assert_eq!(audio_samples(2, 3, 1), 1);
    }

    #[cfg(feature = "ffmpeg")]
    #[test]
    fn the_serving_encoders_are_available() {
        super::require_codecs_with_limits(&crate::limits::ChildLimits::for_host())
            .expect("the runtime provides libx264 and aac");
    }

    #[test]
    fn malformed_captures_are_refused_before_a_codec_runs() {
        let empty = Rgb24Frames {
            pixels: &[],
            height: 8,
            width: 8,
        };
        assert_eq!(empty.frames(), 0);
        assert!(matches!(
            encode_video_unit(empty, 24),
            Err(Error::Invalid(_))
        ));

        let partial = Rgb24Frames {
            pixels: &[0u8; 10],
            height: 8,
            width: 8,
        };
        assert!(matches!(
            encode_video_unit(partial, 24),
            Err(Error::Invalid(_))
        ));

        let wide_overflow = Rgb24Frames {
            pixels: &[],
            height: 1,
            width: (i32::MAX as u32 / 3) + 1,
        };
        assert!(matches!(
            encode_video_unit(wide_overflow, 24),
            Err(Error::Invalid(_))
        ));

        let frame = vec![0u8; 8 * 8 * 3];
        let unit = Rgb24Frames {
            pixels: &frame,
            height: 8,
            width: 8,
        };
        assert_eq!(unit.frames(), 1);
        assert!(matches!(encode_video_unit(unit, 0), Err(Error::Invalid(_))));

        assert!(matches!(
            encode_audio_track(&[0i16; 3], 1, 32_000),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            encode_audio_track(&[0i16; 2], 0, 32_000),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(
            encode_audio_track(&[0i16; 2], 1, 0),
            Err(Error::Invalid(_))
        ));
        // Samples exceeding OUTPUT_BYTES (4 GiB) must be refused before allocating.
        assert!(matches!(
            encode_audio_track(&[0i16; 2], i32::MAX as usize, 32_000),
            Err(Error::Invalid(_))
        ));
    }
}
