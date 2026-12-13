//! Pure media descriptors and transform value types shared across probing, reading, codecs,
//! and the subprocess IPC wire protocol.

use std::time::Duration;

use crate::{Error, Result};

/// The media the condition readers ([`crate::read`]) read, by kind.
pub mod readable {
    /// The image formats [`crate::read::read_image`] decodes: those OpenAI's image inputs
    /// accept, PNG, JPEG, WebP and GIF, of which an animated GIF's first frame is read. An image
    /// of another format is refused when it is probed or read.
    pub const IMAGE_FORMATS: [image::ImageFormat; 4] = [
        image::ImageFormat::Png,
        image::ImageFormat::Jpeg,
        image::ImageFormat::WebP,
        image::ImageFormat::Gif,
    ];

    /// The largest image [`crate::read::read_image`] decodes, in pixels: Pillow's
    /// decompression-bomb limit (twice its 89,478,485-pixel warning threshold), the limit of the
    /// reference image loader whose decoding the reader reproduces, so an image the reference
    /// refuses is refused here too.
    pub const IMAGE_PIXELS: u64 = 2 * 89_478_485;

    /// The demuxers audio conditions are read through, by FFmpeg's names: WAV and MP3.
    pub const AUDIO_DEMUXERS: [&str; 2] = ["wav", "mp3"];

    /// The demuxer reference videos are read through, by FFmpeg's name: ISO-BMFF/QuickTime, which
    /// reads MP4 and MOV.
    pub const VIDEO_DEMUXERS: [&str; 1] = ["mov"];

    /// The codecs of the video streams [`crate::read::read_video`] decodes, by FFmpeg's names:
    /// H.264 and H.265.
    pub const VIDEO_CODECS: [&str; 2] = ["h264", "hevc"];

    /// The most channels an audio track the reader decodes may have: it reads mono and stereo
    /// ([`crate::read::read_audio`] duplicates mono to stereo).
    pub const AUDIO_CHANNELS: u32 = 2;

    /// The most samples per channel an audio track decodes to ([`crate::read::read_audio`],
    /// [`crate::probe::decoded_track`]): ten minutes at 48 kHz, far past any condition or
    /// soundtrack a request carries. A longer track is refused while it decodes, before its
    /// samples outgrow the bound.
    pub const AUDIO_SAMPLES: u64 = 10 * 60 * 48_000;
}

/// A borrowed sequence of RGB24 frames, `[frames, height, width, 3]` uint8,
/// frame-major and contiguous.
#[derive(Clone, Copy, Debug)]
pub struct Rgb24Frames<'a> {
    /// `frames * height * width * 3` bytes.
    pub pixels: &'a [u8],
    /// Height of one frame.
    pub height: u32,
    /// Width of one frame.
    pub width: u32,
}

impl Rgb24Frames<'_> {
    /// Bytes of one frame, or `None` if `height * width * 3` overflows `usize`.
    pub(crate) fn checked_frame_bytes(&self) -> Option<usize> {
        (self.height as usize)
            .checked_mul(self.width as usize)?
            .checked_mul(3)
    }

    /// Number of frames the pixels hold.
    pub fn frames(&self) -> usize {
        self.checked_frame_bytes()
            .and_then(|bytes| self.pixels.len().checked_div(bytes))
            .unwrap_or(0)
    }
}

/// An audio or video file's demuxer and streams.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ContainerFormat {
    /// The demuxer's names, as FFmpeg states them (`mov,mp4,m4a,3gp,3g2,mj2`).
    pub format_name: String,
    /// The first video stream that is not cover art.
    pub video: Option<VideoStream>,
    /// The first audio stream.
    pub audio: Option<AudioStream>,
}

/// A video stream, as its container declares it.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct VideoStream {
    /// The codec, as FFmpeg names it (`h264`, `hevc`).
    pub codec: String,
    /// The coded pixel format, as FFmpeg names it (`yuv420p`); empty when
    /// unknown.
    pub pixel_format: String,
    /// The coded width.
    pub width: u32,
    /// The coded height.
    pub height: u32,
    /// The sample aspect ratio, `None` when unknown.
    pub sample_aspect: Option<(u32, u32)>,
    /// The frame rate as `(numerator, denominator)`: the average rate, else
    /// the base rate; `None` when neither is known.
    pub frame_rate: Option<(u32, u32)>,
    /// The display rotation in degrees counterclockwise, when declared.
    pub rotation: Option<f64>,
    /// Frames a decoder outputs.
    pub frames: u64,
}

/// How a video stream is displayed: its coded size scaled by its sample aspect ratio and turned
/// by its display rotation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplaySize {
    /// The display aspect, width to height, in lowest terms.
    pub aspect: (u64, u64),
    /// The displayed width in pixels.
    pub width: u32,
    /// The displayed height in pixels.
    pub height: u32,
}

impl VideoStream {
    /// How the stream is displayed, as FFmpeg displays it: the coded size scaled by the sample
    /// aspect ratio (square when unknown), keeping the coded height and rounding the width half to
    /// even, then turned by the display rotation, a quarter turn swapping the sides.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a stream without a size or with a rotation that is not a multiple
    /// of 90 degrees.
    pub fn displayed(&self) -> Result<DisplaySize> {
        if self.width == 0 || self.height == 0 {
            return Err(Error::invalid("the video stream has no size"));
        }
        let (sample_width, sample_height) = self.sample_aspect.unwrap_or((1, 1));
        if sample_width == 0 || sample_height == 0 {
            return Err(Error::invalid(
                "the video stream has a zero sample aspect ratio",
            ));
        }
        let (width, height) = (
            u64::from(self.width) * u64::from(sample_width),
            u64::from(self.height) * u64::from(sample_height),
        );
        let divisor = num_integer::gcd(width, height);
        let mut aspect = (width / divisor, height / divisor);
        // Coded sizes stay far below 2^53, so the arithmetic is exact up to the rounding.
        let scaled = f64::from(self.width) * f64::from(sample_width) / f64::from(sample_height);
        if !scaled.is_finite() || scaled < 1.0 || scaled > f64::from(u32::MAX) {
            return Err(Error::invalid(
                "the video stream's displayed width is out of range",
            ));
        }
        let mut size = (scaled.round_ties_even() as u32, self.height);

        if let Some(rotation) = self.rotation {
            if !rotation.is_finite() {
                return Err(Error::Invalid(format!(
                    "a video rotation must be finite, got {rotation}"
                )));
            }
            let turns = rotation / 90.0;
            if (turns - turns.round()).abs() > 1e-6 {
                return Err(Error::Invalid(format!(
                    "a video rotation must be a multiple of 90 degrees, got {rotation}"
                )));
            }
            if turns.round().rem_euclid(2.0) == 1.0 {
                aspect = (aspect.1, aspect.0);
                size = (size.1, size.0);
            }
        }
        Ok(DisplaySize {
            aspect,
            width: size.0,
            height: size.1,
        })
    }
}

/// An audio stream, as its container declares it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AudioStream {
    /// The codec, as FFmpeg names it (`aac`, `mp3`).
    pub codec: String,
    /// The declared sample rate.
    pub rate: u32,
    /// The declared channel count.
    pub channels: u32,
    /// The average bit rate, as the container states it or the demuxer
    /// measures it from the stream's packets; `None` when unknown.
    pub bit_rate: Option<u64>,
    /// The stream's duration as the container states it; `None` when
    /// unknown.
    pub duration: Option<Duration>,
}

/// Serializes `usize` as fixed-width `u64` on the subprocess wire protocol so wire encoding never
/// depends on target pointer width.
mod wire_u64 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(
        value: &usize,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let wide = u64::try_from(*value)
            .map_err(|_| serde::ser::Error::custom("usize value exceeds u64"))?;
        serializer.serialize_u64(wide)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<usize, D::Error> {
        let wide = u64::deserialize(deserializer)?;
        usize::try_from(wide).map_err(|_| serde::de::Error::custom("wire u64 exceeds host usize"))
    }
}

/// An audio track as [`crate::read::read_audio`] decodes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct DecodedTrack {
    /// The rate the track decodes at: its stream's declared rate.
    pub rate: u32,
    /// Its channels.
    #[serde(with = "wire_u64")]
    pub channels: usize,
    /// Samples of each channel, encoder delay and padding trimmed.
    #[serde(with = "wire_u64")]
    pub samples: usize,
}

/// Which samples of an audio track are kept and where they are resampled to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct AudioTransform {
    /// The rate the track was probed at; a track that decodes at another rate
    /// fails the request.
    pub native_rate: u32,
    /// The first kept native sample.
    #[serde(with = "wire_u64")]
    pub start: usize,
    /// Kept native samples.
    #[serde(with = "wire_u64")]
    pub source_samples: usize,
    /// Samples at the model's rate: the extent of the product rows.
    #[serde(with = "wire_u64")]
    pub samples: usize,
    /// The model's rate.
    pub rate: u32,
}

/// The frames and resolution of a reference video's kept clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VideoClip {
    /// The model's frame rate the video is resampled to.
    pub frame_rate: u32,
    /// The clip's `(width, height)` resolution.
    pub resolution: (u32, u32),
    /// Kept frames, starting at `start_frame`, that the decode produces.
    pub frames: u32,
    /// The leading decoded frames the condition's pixel rows cover (the
    /// reference's `vae_frames`): at most `frames`. The frames past this
    /// prefix are still decoded and returned, because the vision packer reads
    /// them.
    pub vae_frames: u32,
    /// First kept frame in the video's own rate.
    pub start_frame: u32,
}
