//! H.264/AAC output encoding and MP4 muxing, conditional media reading, and
//! the host resamplers a model conditions media on.
//!
//! The design places this crate under the worker: media work is blocking
//! host work, run on the main process's blocking thread pool beside module
//! loading and transfer reads. The crate holds
//! no worker types: the worker copies device results into host buffers,
//! hands them here, and copies what the readers produce back to the device.
//!
//! A video request's output is assembled from independently encoded media
//! units: each unit is a self-contained MP4 of one H.264 stream starting at a
//! keyframe ([`codec::encode_video_unit`]), the soundtrack is one AAC MP4
//! ([`codec::encode_audio_track`]), and an [`mux::Mp4Muxer`] remuxes their
//! packets into the request's MP4 without decoding them. [`mux::MuxSession`]
//! holds one request's assembly: which units arrived, in which order, and the
//! decode time of the next one.
//!
//! Condition media is read exactly as its transform states: an image is
//! decoded with its EXIF orientation applied, resized with Pillow's LANCZOS
//! filter and cropped to its transform's window ([`read::read_image`]); an
//! audio track is decoded to planar float at its native rate, trimmed,
//! duplicated to stereo, and brought to the model's rate with torchaudio's
//! bandlimited sinc interpolation ([`read::read_audio`]); a reference video is
//! decoded, resampled to the model's frame rate and scaled through the linked
//! FFmpeg libraries ([`read::read_video`]). Every
//! reader checks that it produced exactly the extent its transform states and
//! fails with [`Error::Invalid`] otherwise, so media that decodes differently
//! from what the server probed fails the request instead of misaligning its
//! rows. The server probes the media through the same decoders ([`probe`]),
//! so the extent a request's transform states is the extent its readers
//! produce.
//!
//! The three host resamplers implement the mathematics of the libraries that
//! define them: Pillow's LANCZOS resize ([`resample::lanczos_resize`]),
//! torchvision's antialiased bicubic resize ([`resample::bicubic_antialias_u8`]
//! and [`resample::bicubic_antialias_f32`]), and torchaudio's sinc resample
//! ([`resample::sinc_resample`]).
//!
//! Encoding, muxing and the libav* reading calls go through one C shim over
//! the FFmpeg 8.1 headers (`src/ffi/shim.c`) when the `ffmpeg` feature is
//! enabled (used by the standalone `hlse-media` binary and FFmpeg tests).
//! Without the `ffmpeg` feature (the default for library consumers such as
//! `engine` and `eval`), the crate links zero FFmpeg libraries: host resampling
//! runs in-process while FFmpeg-backed operations (audio and video probing and
//! reading, encoding and muxing) delegate to a supervised `hlse-media`
//! child process over [`subprocess`] (`service::Connection` + `SCM_RIGHTS`
//! `memfd`). Images are probed and decoded in the calling process in every
//! build, by the `image` crate's Rust decoders, so a host without the media
//! component reads image inputs.
//!
//! [`MediaRunner`] is the side the main process calls: one value holding the
//! MP4 assemblies of the requests it is assembling, with every operation safe
//! to run on a blocking pool thread.

pub mod codec;
pub mod error;
#[cfg(feature = "ffmpeg")]
mod ffi;
pub mod limits;
pub mod mux;
pub mod probe;
pub mod read;
pub mod resample;
pub mod runner;
#[cfg(feature = "ffmpeg")]
pub mod service;
pub mod subprocess;
mod types;

pub use codec::{
    AUDIO_ENCODER, AUDIO_FRAME_SAMPLES, Encoder, Rgb24Frames, VIDEO_ENCODER, audio_samples,
    encode_audio_track, encode_video_unit, encoded_unit_bytes, encoded_video_bytes, frame_unit,
    read_unit, require_codecs,
};
pub use error::{Error, Result};
pub use mux::{Mp4Muxer, MuxSession};
pub use read::{
    AudioTransform, ConditionProducts, ConditionRead, DecodedVideo, ImageTransform, VideoClip,
    read_audio, read_conditions, read_image, read_video,
};
pub use runner::MediaRunner;
pub use types::ContainerFormat;

/// A stereo 16-bit PCM WAV of `samples` samples at `rate`: the left channel's first sample is
/// `-16384` and the right's `16384`, half of full scale.
#[cfg(test)]
pub(crate) fn stereo_wav(rate: u32, samples: usize) -> Vec<u8> {
    // Two channels of two bytes: four bytes per sample.
    let data_bytes = u32::try_from(samples * 4).expect("a small track");
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    // The 16-byte PCM format chunk: format 1, channels, rate, byte rate, block alignment
    // and bits per sample.
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in 0..samples {
        let value = ((sample % 64) as i16 - 32) * 512;
        wav.extend_from_slice(&value.to_le_bytes());
        wav.extend_from_slice(&(-value).to_le_bytes());
    }
    wav
}
