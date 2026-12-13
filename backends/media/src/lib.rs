//! H.264/AAC output encoding and MP4 muxing, conditional media reading, and
//! the host resampler a model conditions images on.
//!
//! This crate holds no worker types: callers hand encoded media or host buffers
//! here and copy decoded results onto the device. Still-image probing, decoding,
//! and LANCZOS resizing run in-process in every build (using pure-Rust decoders
//! in the `image` crate). All FFmpeg-backed work (audio/video container probing
//! and decoding, H.264/AAC encoding, and MP4 muxing) runs inside a supervised
//! `hlse-media` child process over [`subprocess`] (`service::Connection` +
//! `SCM_RIGHTS` sealed `memfd`) unless built with the `ffmpeg` feature (used by
//! `hlse-media` itself and the FFmpeg test targets).
//!
//! A video request's output is assembled from independently encoded media
//! units: each unit is a self-contained MP4 of one H.264 stream starting at a
//! keyframe ([`codec::encode_video_unit`]), the soundtrack is one AAC MP4
//! ([`codec::encode_audio_track`]), and an [`mux::Mp4Muxer`] remuxes their
//! packets into the request's MP4 without decoding them.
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
//! Encoding, muxing and the libav* reading calls go through one C shim over
//! the FFmpeg 8.1 headers (`src/ffi/shim.c`) when the `ffmpeg` feature is
//! enabled (used by the standalone `hlse-media` binary and FFmpeg tests).
//! Without the `ffmpeg` feature (the default for library consumers such as
//! `engine` and `eval`), the crate links zero FFmpeg libraries: image LANCZOS
//! resizing runs in-process while FFmpeg-backed operations (audio and video
//! probing and reading, encoding and muxing) delegate to a supervised
//! `hlse-media` child process over [`subprocess`] (`service::Connection` +
//! `SCM_RIGHTS` `memfd`). Images are probed and decoded in the calling process
//! in every build, by the `image` crate's Rust decoders, so a host without the
//! media component reads image inputs.

pub mod codec;
pub mod error;
#[cfg(feature = "ffmpeg")]
mod ffi;
pub mod limits;
pub mod mux;
pub mod probe;
pub mod read;
pub mod resample;
#[cfg(feature = "ffmpeg")]
pub mod service;
pub mod subprocess;
mod types;

pub use codec::{Rgb24Frames, encode_audio_track, encode_video_unit};
pub use error::{Error, Result};
pub use mux::Mp4Muxer;
pub use read::{AudioTransform, ImageTransform, VideoClip, read_audio, read_image, read_video};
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
