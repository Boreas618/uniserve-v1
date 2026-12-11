//! Conditional media reading: what a request's conditions decode to.
//!
//! The server fetches every condition's bytes and decides how each is prepared
//! (its image or audio transform, or its video clip); the main process reads
//! the bytes and calls these decoders with those values. Each applies its
//! conditioning's operations in their order, so its result is the result of
//! the upstream libraries that define them:
//!
//! - [`read_image`]: decoding with the EXIF orientation applied and RGB
//!   conversion (diffusers' `load_image`), then a LANCZOS resize and the
//!   transform's crop: a stretched keyframe, a cover-cropped one, or an image
//!   reference at its transform's raster.
//! - [`read_audio`]: decoding to planar float at the track's native rate and
//!   channel layout, the transform's native samples kept, a mono track duplicated
//!   to stereo, and one torchaudio resample to the model's rate.
//! - [`read_video`]: FFmpeg's decode, `fps`, `trim` and LANCZOS scale of a
//!   reference video, through the linked libraries.
//!
//! Every function checks that it produced exactly the extent its transform or
//! clip states and fails with [`crate::Error::Invalid`] otherwise, so media that decodes differently
//! from what the server probed fails the request instead of misaligning its
//! rows.
//!
//! Images are decoded in this process by the `image` crate, a permissively
//! licensed Rust decoder that needs no FFmpeg, so a host without the media
//! component reads them; audio tracks and reference videos decode through
//! FFmpeg, in the supervised `hlse-media` child when the crate is built
//! without the `ffmpeg` feature (every serving binary). The image formats read
//! are those OpenAI's image inputs accept, PNG, JPEG, WebP and GIF (its first
//! frame), and an image's header is checked against them and against the
//! largest image the readers decode ([`crate::probe::readable`]) before any
//! pixel is decoded. The lossless PNG decoder, with 16-bit samples reduced to 8
//! bits as Pillow reduces them, reproduces Pillow's bytes exactly, which the
//! tests assert; JPEG rounds differently from libjpeg-turbo by a few units per
//! channel, which the design's numerical tolerance allows and the visual check
//! covers. WebP and GIF have no reference fixtures here, so no equality with
//! Pillow is claimed for them. Every decoder that exposes EXIF metadata (JPEG,
//! PNG's `eXIf` chunk, WebP) has its orientation applied, all eight EXIF cases
//! included.

#[cfg(feature = "ffmpeg")]
use crate::ffi;
use crate::limits::{ChildLimits, elements_within};
use crate::{Error, Result};

#[cfg(test)]
mod tests;

/// Where an image reference is put on its raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageTransform {
    /// The `(width, height)` the decoded image is resized to.
    pub resized: (u32, u32),
    /// The kept `(left, top, width, height)` of the resized image.
    pub window: (u32, u32, u32, u32),
}

pub use crate::types::{AudioTransform, VideoClip};

/// An image decoded to RGB24 rows.
struct Rgb24 {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

/// A clip's bytes per frame and in total, checked against `max_bytes`.
///
/// A clip comes from a peer, so an extent beyond what one media operation may hold must fail
/// the request rather than overflow the arithmetic that sizes its buffers or allocate it.
fn clip_bytes(clip: &VideoClip, max_bytes: usize) -> Result<(usize, usize)> {
    let (width, height) = (clip.resolution.0 as usize, clip.resolution.1 as usize);
    let frame = elements_within::<u8>("a reference video's frame", &[width, height, 3], max_bytes)?;
    let total = elements_within::<u8>(
        "a reference video's clip",
        &[clip.frames as usize, width, height, 3],
        max_bytes,
    )?;
    Ok((frame, total))
}

/// Decodes an image to RGB24 with its EXIF orientation applied, as Pillow's
/// `ImageOps.exif_transpose` and `convert("RGB")` do.
///
/// The conversion keeps each pixel's color samples and discards alpha and a
/// palette's transparency, as Pillow's does: it is the RGB conversion of
/// diffusers' `load_image` and of transformers' image processors
/// (`convert_to_rgb`), which composite nothing onto a background. A PNG's
/// 16-bit samples are reduced to 8 bits by Pillow's [`Reduction`], not by the
/// `image` crate's conversion, which rounds (`(v + 128) / 257`) and so differs
/// from Pillow's in most samples. PNG's is the only decoder of the formats read
/// that yields 16-bit samples. A GIF decodes to its first frame on its logical
/// screen.
///
/// The format and the size its header states are checked
/// ([`crate::probe::image_decoder`]) before any pixel is decoded.
fn decode_rgb(encoded: &[u8]) -> Result<Rgb24> {
    use image::ImageDecoder as _;

    let (_, mut decoder) = crate::probe::image_decoder(encoded)?;
    // A missing or unknown orientation tag leaves the pixels as they are.
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut decoded = image::DynamicImage::from_decoder(decoder)
        .map_err(|error| Error::Codec(format!("decoding an image: {error}")))?;
    decoded.apply_orientation(orientation);

    let (width, height) = (decoded.width(), decoded.height());
    let pixels = match &decoded {
        image::DynamicImage::ImageLuma16(image) => reduce(image, Reduction::of_png(encoded)?),
        image::DynamicImage::ImageLumaA16(image) => reduce(image, Reduction::of_png(encoded)?),
        image::DynamicImage::ImageRgb16(image) => reduce(image, Reduction::of_png(encoded)?),
        image::DynamicImage::ImageRgba16(image) => reduce(image, Reduction::of_png(encoded)?),
        // An 8-bit image's conversion copies its color samples.
        _ => decoded.to_rgb8().into_raw(),
    };
    Ok(Rgb24 {
        width,
        height,
        pixels,
    })
}

/// How Pillow 12.3.0 reduces a 16-bit PNG sample to the 8 bits of its RGB
/// conversion.
///
/// Its PNG plugin (`PngImagePlugin._MODES`) opens a 16-bit luminance PNG as
/// mode `I;16`, which keeps the 16-bit samples, and `convert("RGB")` of that
/// mode (`I16_RGB` in `libImaging/Convert.c`) saturates them. It opens the
/// other 16-bit layouts as 8-bit modes, through the raw modes `RGB;16B`
/// (truecolor, to `RGB`), `LA;16B` (luminance with alpha, to `RGBA`) and
/// `RGBA;16B` (to `RGBA`), whose unpackers (`libImaging/Unpack.c`) keep the
/// first byte of each big-endian sample; the RGB conversion then copies those
/// bytes. A `tRNS` chunk changes neither, since it only sets the image's
/// `transparency` information.
#[derive(Clone, Copy, Debug)]
enum Reduction {
    /// A sample under 256 is kept and a larger one becomes 255.
    Saturate,
    /// A sample's most significant byte is kept.
    HighByte,
}

impl Reduction {
    /// The reduction Pillow applies to the PNG file `encoded`.
    ///
    /// It follows the color type the file's header states, not the layout the
    /// `image` decoder produces: that decoder expands a `tRNS` chunk into an
    /// alpha channel, so a keyed 16-bit luminance PNG decodes with alpha as a
    /// luminance-with-alpha PNG does, while Pillow still opens it as `I;16`.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Codec`] when `encoded` has no valid PNG header.
    fn of_png(encoded: &[u8]) -> Result<Self> {
        let mut decoder = png::Decoder::new(std::io::Cursor::new(encoded));
        let header = decoder.read_header_info().map_err(|error| {
            Error::Codec(format!(
                "reading a 16-bit condition image's PNG header: {error}"
            ))
        })?;
        Ok(match header.color_type {
            png::ColorType::Grayscale => Self::Saturate,
            _ => Self::HighByte,
        })
    }

    /// The 8-bit value of a 16-bit sample.
    fn apply(self, sample: u16) -> u8 {
        match self {
            Self::Saturate => u8::try_from(sample).unwrap_or(u8::MAX),
            Self::HighByte => sample.to_be_bytes()[0],
        }
    }
}

/// The RGB24 rows of a 16-bit image: each pixel's luminance in every channel,
/// or its red, green and blue, reduced by `reduction`; alpha is discarded.
fn reduce<P>(image: &image::ImageBuffer<P, Vec<u16>>, reduction: Reduction) -> Vec<u8>
where
    P: image::Pixel<Subpixel = u16>,
{
    let mut rows = Vec::with_capacity(image.width() as usize * image.height() as usize * 3);
    for pixel in image.pixels() {
        // `to_rgb` repeats a luminance sample or drops alpha; it keeps the
        // samples' 16-bit values.
        rows.extend(pixel.to_rgb().0.map(|sample| reduction.apply(sample)));
    }
    rows
}

/// Decodes an image and puts it on its transform's raster.
///
/// Writes `[height * width * 3]` uint8 RGB of the kept window into `out`.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the transform's extent cannot be addressed,
/// the image is in a format the readers do not read or holds more pixels than
/// they decode, it decodes to another raster than the transform states, or
/// `out` has another length;
/// [`crate::Error::Codec`] when its format is unknown or decoding fails.
pub fn read_image(encoded: &[u8], transform: &ImageTransform, out: &mut [u8]) -> Result<()> {
    read_image_with_limits(encoded, transform, out, &ChildLimits::for_host())
}

/// Decodes, resizes, and crops a condition image bounded by caller-supplied [`ChildLimits`]
/// (`limits.output_bytes` and `limits.effective_threads()`).
///
/// # Errors
///
/// As [`read_image`], using `limits.output_bytes` as the maximum raster size.
pub fn read_image_with_limits(
    encoded: &[u8],
    transform: &ImageTransform,
    out: &mut [u8],
    limits: &ChildLimits,
) -> Result<()> {
    read_image_in_pool(encoded, transform, out, limits, None)
}

pub(crate) fn read_image_in_pool(
    encoded: &[u8],
    transform: &ImageTransform,
    out: &mut [u8],
    limits: &ChildLimits,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    let (_, _, width, height) = transform.window;
    let expected = elements_within::<u8>(
        "a condition image's window",
        &[width as usize, height as usize, 3],
        limits.output_bytes,
    )?;
    if out.len() != expected {
        return Err(Error::Invalid(
            "a condition image's rows disagree with its transform".to_owned(),
        ));
    }

    fit_image(decode_rgb(encoded)?, transform, out, limits, pool)
}

/// Resizes `decoded` to `transform`'s raster and writes its window into `out`, which holds
/// exactly the window.
fn fit_image(
    decoded: Rgb24,
    transform: &ImageTransform,
    out: &mut [u8],
    limits: &ChildLimits,
    pool: Option<&rayon::ThreadPool>,
) -> Result<()> {
    let (left, top, width, height) = transform.window;
    // Pillow's resize to the image's own size is a copy, so an image already
    // at its raster passes through unchanged.
    let image = if (decoded.width, decoded.height) == transform.resized {
        decoded
    } else {
        let pixels = crate::resample::lanczos_resize_in_pool(
            &decoded.pixels,
            decoded.width,
            decoded.height,
            transform.resized.0,
            transform.resized.1,
            limits,
            pool,
        )?;
        Rgb24 {
            width: transform.resized.0,
            height: transform.resized.1,
            pixels,
        }
    };

    if (left, top, width, height) != (0, 0, image.width, image.height) {
        let right = left.checked_add(width);
        let bottom = top.checked_add(height);
        if width == 0
            || height == 0
            || right.is_none_or(|right| right > image.width)
            || bottom.is_none_or(|bottom| bottom > image.height)
        {
            return Err(Error::Invalid(
                "a condition image's window exceeds its raster".to_owned(),
            ));
        }
    }
    if width == image.width && height == image.height && left == 0 && top == 0 {
        if out.len() != image.pixels.len() {
            return Err(Error::Invalid(
                "a condition image decoded to another raster".to_owned(),
            ));
        }
        out.copy_from_slice(&image.pixels);
        return Ok(());
    }

    let stride = image.width as usize * 3;
    let row_bytes = width as usize * 3;
    for row in 0..height as usize {
        let source = (top as usize + row) * stride + left as usize * 3;
        let target = row * row_bytes;
        out[target..][..row_bytes].copy_from_slice(&image.pixels[source..][..row_bytes]);
    }
    Ok(())
}

/// Decodes an audio track's kept samples at the model's rate.
///
/// `source` holds the container's encoded bytes; its first audio stream is read
/// at `transform.native_rate`. The `source_samples` native samples from `start` are
/// kept, a mono track is duplicated to stereo, and one resample brings the
/// track to `rate`. Writes `[samples, 2]` float32, sample-major.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the transform's extent cannot be addressed, the
/// track has no audio stream, another rate, too few samples, or resamples to
/// another count; [`crate::Error::Codec`] when decoding fails.
pub fn read_audio(source: &[u8], transform: &AudioTransform, out: &mut [f32]) -> Result<()> {
    let out_samples = transform.samples.checked_mul(2).ok_or_else(|| {
        Error::Invalid(format!(
            "a condition track's transform of {} samples exceeds the host's address space",
            transform.samples
        ))
    })?;
    if out.len() != out_samples {
        return Err(Error::Invalid(
            "a condition track's rows disagree with its transform".to_owned(),
        ));
    }
    let window_samples = transform.source_samples.checked_mul(2).ok_or_else(|| {
        Error::Invalid(format!(
            "a condition track's transform of {} samples exceeds the host's address space",
            transform.source_samples
        ))
    })?;

    #[cfg(feature = "ffmpeg")]
    {
        read_audio_ffmpeg(
            source,
            transform,
            out,
            window_samples,
            out_samples,
            &crate::limits::ChildLimits::for_host(),
        )
    }
    #[cfg(not(feature = "ffmpeg"))]
    {
        use proto::media::ArtifactMedia as _;
        let _ = window_samples;
        let mapped = crate::subprocess::shared_client().read_audio(source, *transform)?;
        let raw = mapped.bytes();
        let expected_bytes = out.len().checked_mul(size_of::<f32>()).ok_or_else(|| {
            Error::Invalid("audio output byte count exceeds address space".to_owned())
        })?;
        if raw.len() != expected_bytes {
            return Err(Error::Invalid(format!(
                "audio subprocess returned {} bytes, expected {expected_bytes}",
                raw.len()
            )));
        }
        for (slot, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *slot = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }
}

/// Decodes a reference video's kept frames through the FFmpeg runtime (linked
/// directly under `ffmpeg`, or via the supervised `hlse-media` subprocess
/// otherwise).
///
/// The video's first stream that is not cover art is decoded, put upright by
/// its display matrix, resampled to the clip's frame rate (FFmpeg's `fps`
/// filter), its first `start_frame` resampled frames skipped, and each kept
/// frame scaled with LANCZOS to the clip's resolution (the scale follows the trim,
/// so it never sees a skipped frame) and converted to RGB24: the frames
/// FFmpeg's command-line tool produces from the file with
/// `-vf fps=R,trim=start_frame=S,scale=W:H:flags=lanczos,setsar=1 -pix_fmt rgb24`.
/// Writes `[clip.frames, height, width, 3]` uint8 RGB: every decoded frame, of
/// which the first `vae_frames` fill the condition's pixel rows. The file is
/// read from its start without moving its offset.
///
/// # Errors
///
/// [`crate::Error::Invalid`] when the clip's extent cannot be addressed, `out`
/// has another length, the video has no video stream or changes its frame
/// size mid-stream, or it decodes to fewer frames than the clip states;
/// [`crate::Error::Codec`] when the video cannot be demuxed or decoded.
pub fn read_video(source: &std::fs::File, clip: &VideoClip, out: &mut [u8]) -> Result<()> {
    let limits = ChildLimits::for_host();
    let (_, expected) = clip_bytes(clip, limits.output_bytes)?;
    if out.len() != expected {
        return Err(Error::Invalid(
            "a reference video's rows disagree with its clip".to_owned(),
        ));
    }
    #[cfg(feature = "ffmpeg")]
    {
        read_video_with_limits(source, clip, out, &limits)
    }
    #[cfg(not(feature = "ffmpeg"))]
    {
        use proto::media::ArtifactMedia as _;
        let mapped = crate::subprocess::shared_client().read_video_file(source, *clip)?;
        if mapped.bytes().len() != expected {
            return Err(Error::Invalid(format!(
                "reference video subprocess returned {} bytes, expected {expected}",
                mapped.bytes().len()
            )));
        }
        out.copy_from_slice(mapped.bytes());
        Ok(())
    }
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn read_audio_with_limits(
    source: &[u8],
    transform: &AudioTransform,
    out: &mut [f32],
    limits: &crate::limits::ChildLimits,
) -> Result<()> {
    let out_samples = transform.samples.checked_mul(2).ok_or_else(|| {
        Error::Invalid(format!(
            "a condition track of {} samples exceeds the host's address space",
            transform.samples
        ))
    })?;
    if out.len() != out_samples {
        return Err(Error::Invalid(
            "a condition track's rows disagree with its transform".to_owned(),
        ));
    }
    let window_samples = transform.source_samples.checked_mul(2).ok_or_else(|| {
        Error::Invalid(format!(
            "a condition track's transform of {} samples exceeds the host's address space",
            transform.source_samples
        ))
    })?;
    read_audio_ffmpeg(source, transform, out, window_samples, out_samples, limits)
}

#[cfg(feature = "ffmpeg")]
fn read_audio_ffmpeg(
    source: &[u8],
    transform: &AudioTransform,
    out: &mut [f32],
    window_samples: usize,
    out_samples: usize,
    limits: &crate::limits::ChildLimits,
) -> Result<()> {
    let decoded = ffi::decode_audio(source, limits)?;
    if decoded.rate != transform.native_rate {
        return Err(Error::Invalid(format!(
            "an audio track decodes at {} Hz, its transform states {} Hz",
            decoded.rate, transform.native_rate
        )));
    }
    let stop = transform.start.checked_add(transform.source_samples);
    if stop.is_none_or(|stop| stop > decoded.samples) || !(1..=2).contains(&decoded.channels) {
        return Err(Error::Invalid(
            "an audio track holds fewer samples than its transform keeps".to_owned(),
        ));
    }

    // Keep the transform's native window per channel; a mono track feeds both
    // stereo channels.
    let mut planar = vec![0.0f32; window_samples];
    for channel in 0..2 {
        let source_channel = if decoded.channels == 1 { 0 } else { channel };
        let from = source_channel * decoded.samples + transform.start;
        let to = from + transform.source_samples;
        planar[channel * transform.source_samples..][..transform.source_samples]
            .copy_from_slice(&decoded.planar[from..to]);
    }

    let stereo = if transform.native_rate != transform.rate {
        crate::resample::sinc_resample_with_limits(
            &planar,
            2,
            transform.source_samples,
            transform.native_rate,
            transform.rate,
            limits.output_bytes,
        )?
    } else {
        planar
    };
    if stereo.len() != out_samples {
        return Err(Error::Invalid(format!(
            "an audio track resampled to {} samples, its transform states {}",
            stereo.len() / 2,
            transform.samples
        )));
    }
    for sample in 0..transform.samples {
        out[sample * 2] = stereo[sample];
        out[sample * 2 + 1] = stereo[transform.samples + sample];
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
pub(crate) fn read_video_with_limits(
    source: &std::fs::File,
    clip: &VideoClip,
    out: &mut [u8],
    limits: &crate::limits::ChildLimits,
) -> Result<()> {
    let (_, expected) = clip_bytes(clip, limits.output_bytes)?;
    if out.len() != expected {
        return Err(Error::Invalid(
            "a reference video's rows disagree with its clip".to_owned(),
        ));
    }
    let decoded = ffi::decode_video(
        source,
        clip.frame_rate,
        clip.start_frame,
        clip.frames,
        clip.resolution,
        out,
        limits,
    )?;
    if decoded != clip.frames {
        return Err(Error::Invalid(format!(
            "a reference video decoded to {decoded} frames, its clip states {}",
            clip.frames
        )));
    }
    Ok(())
}
