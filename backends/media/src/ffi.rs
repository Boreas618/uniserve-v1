//! The safe Rust side of the FFmpeg shim (`ffi/shim.c`).
//!
//! Every function here validates extents and slice lengths before entering C,
//! copies what the shim produced into owned Rust values, and frees the shim's
//! allocation via RAII (`ShimBuffer`), so no `libav*` pointer survives a call
//! or leaks on error. The shim reports failures with a negative code and a
//! message in a thread-local buffer, which becomes [`Error::Codec`].

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::os::fd::AsRawFd as _;
use std::ptr::{self, NonNull};
use std::time::Duration;

use crate::limits::{CallDeadline, ChildLimits};
use crate::types::{
    AudioStream, ContainerFormat, DecodedTrack, Rgb24Frames, VideoClip, VideoStream, readable,
};
use crate::{Error, Result};

fn decoder_threads(limits: &ChildLimits) -> c_int {
    c_int::try_from(limits.decoder_threads.get()).unwrap_or(c_int::MAX)
}

/// The demuxer the crate's own encoded units and tracks are read back through when they are
/// assembled: they are MP4, which FFmpeg's ISO-BMFF demuxer reads.
const UNIT_DEMUXERS: &CStr = c"mov";

/// `names` as the shim takes a demuxer whitelist: FFmpeg's names, comma-separated.
fn demuxers(names: &[&str]) -> Result<CString> {
    CString::new(names.join(","))
        .map_err(|_| Error::Codec("a demuxer name holds a NUL byte".to_owned()))
}

/// Converts a non-negative `u32` parameter into `c_int`, rejecting overflow.
fn checked_c_int(value: u32, what: &str) -> Result<c_int> {
    c_int::try_from(value)
        .map_err(|_| Error::Invalid(format!("media {what} of {value} exceeds c_int")))
}

/// Converts a strictly positive `u32` parameter into `c_int`, rejecting zero and overflow.
fn checked_positive_c_int(value: u32, what: &str) -> Result<c_int> {
    if value == 0 {
        return Err(Error::Invalid(format!("media {what} must be positive")));
    }
    checked_c_int(value, what)
}

/// Computes `frames * width * height * 3` without overflow for RGB24 frame buffers.
fn checked_rgb24_bytes(frames: u32, width: u32, height: u32) -> Result<usize> {
    (frames as usize)
        .checked_mul(width as usize)
        .and_then(|pixels| pixels.checked_mul(height as usize))
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| Error::Invalid("RGB24 buffer byte extent overflows usize".to_owned()))
}

/// An encoder as the shim's `UsvEncoder` lays it out.
#[repr(C)]
struct RawEncoder {
    name: *const c_char,
    options: *const c_char,
    threads: c_int,
    bit_rate: i64,
}

// Compile-time ABI contract locked against C `_Static_assert`s in `src/ffi/shim.c`.
const _: () = {
    assert!(crate::codec::PCM_CHANNELS == 2);
    #[cfg(target_pointer_width = "64")]
    {
        assert!(size_of::<RawEncoder>() == 32);
        assert!(align_of::<RawEncoder>() == 8);
        assert!(offset_of!(RawEncoder, name) == 0);
        assert!(offset_of!(RawEncoder, options) == 8);
        assert!(offset_of!(RawEncoder, threads) == 16);
        assert!(offset_of!(RawEncoder, bit_rate) == 24);
    }
};

/// The parameters of an FFmpeg encoder passed into the shim: `(name, options, threads, bit_rate)`.
pub(crate) type EncoderConfig = (&'static CStr, &'static CStr, u32, u32);

impl RawEncoder {
    /// The shim's view of an encoder's static parameters; its strings are static,
    /// so the view stays valid for any call.
    fn new((name, options, threads, bit_rate): EncoderConfig) -> Self {
        Self {
            name: name.as_ptr(),
            options: options.as_ptr(),
            threads: c_int::try_from(threads).unwrap_or(c_int::MAX),
            bit_rate: i64::from(bit_rate),
        }
    }
}

/// One MP4 assembly owned by the shim.
#[repr(C)]
pub(crate) struct Muxer {
    _private: [u8; 0],
}

/// One audio track decoded to planar float at its stream's declared rate and
/// layout.
pub(crate) struct DecodedAudio {
    /// The stream's declared rate, which is also the converter's output rate.
    /// An HE-AAC track's frames decode at twice this rate and are converted
    /// back down, as the reference resampler does.
    pub(crate) rate: u32,
    /// Channel count; the planes are contiguous, one after another.
    pub(crate) channels: usize,
    /// Samples of each channel.
    pub(crate) samples: usize,
    /// `channels * samples` float samples, planar.
    pub(crate) planar: Vec<f32>,
}

/// What the shim's probe reports of one media file, as `UsvProbe` lays it out.
#[repr(C)]
struct RawProbe {
    format_name: [c_char; 128],
    has_video: c_int,
    video_codec: [c_char; 32],
    pixel_format: [c_char; 32],
    width: c_int,
    height: c_int,
    sample_aspect_num: c_int,
    sample_aspect_den: c_int,
    average_rate_num: c_int,
    average_rate_den: c_int,
    base_rate_num: c_int,
    base_rate_den: c_int,
    has_rotation: c_int,
    rotation: f64,
    frames: i64,
    has_audio: c_int,
    audio_codec: [c_char; 32],
    audio_rate: c_int,
    audio_channels: c_int,
    audio_bit_rate: i64,
    audio_duration: i64,
}

// Compile-time ABI contract locked against C `_Static_assert`s in `src/ffi/shim.c`.
const _: () = {
    #[cfg(target_pointer_width = "64")]
    {
        assert!(size_of::<RawProbe>() == 312);
        assert!(align_of::<RawProbe>() == 8);
        assert!(offset_of!(RawProbe, format_name) == 0);
        assert!(offset_of!(RawProbe, has_video) == 128);
        assert!(offset_of!(RawProbe, video_codec) == 132);
        assert!(offset_of!(RawProbe, pixel_format) == 164);
        assert!(offset_of!(RawProbe, width) == 196);
        assert!(offset_of!(RawProbe, height) == 200);
        assert!(offset_of!(RawProbe, sample_aspect_num) == 204);
        assert!(offset_of!(RawProbe, sample_aspect_den) == 208);
        assert!(offset_of!(RawProbe, average_rate_num) == 212);
        assert!(offset_of!(RawProbe, average_rate_den) == 216);
        assert!(offset_of!(RawProbe, base_rate_num) == 220);
        assert!(offset_of!(RawProbe, base_rate_den) == 224);
        assert!(offset_of!(RawProbe, has_rotation) == 228);
        assert!(offset_of!(RawProbe, rotation) == 232);
        assert!(offset_of!(RawProbe, frames) == 240);
        assert!(offset_of!(RawProbe, has_audio) == 248);
        assert!(offset_of!(RawProbe, audio_codec) == 252);
        assert!(offset_of!(RawProbe, audio_rate) == 284);
        assert!(offset_of!(RawProbe, audio_channels) == 288);
        assert!(offset_of!(RawProbe, audio_bit_rate) == 296);
        assert!(offset_of!(RawProbe, audio_duration) == 304);
    }
};

impl RawProbe {
    /// Zero-initialized probe output struct constructed without `unsafe`.
    const fn zeroed() -> Self {
        Self {
            format_name: [0; 128],
            has_video: 0,
            video_codec: [0; 32],
            pixel_format: [0; 32],
            width: 0,
            height: 0,
            sample_aspect_num: 0,
            sample_aspect_den: 0,
            average_rate_num: 0,
            average_rate_den: 0,
            base_rate_num: 0,
            base_rate_den: 0,
            has_rotation: 0,
            rotation: 0.0,
            frames: 0,
            has_audio: 0,
            audio_codec: [0; 32],
            audio_rate: 0,
            audio_channels: 0,
            audio_bit_rate: 0,
            audio_duration: 0,
        }
    }
}

unsafe extern "C" {
    fn usv_probe_media(
        data: *const u8,
        size: usize,
        formats: *const c_char,
        timeout_ms: i64,
        probe: *mut RawProbe,
    ) -> c_int;
    fn usv_error() -> *const c_char;
    fn usv_free(pointer: *mut c_void);
    fn usv_require_codecs(video: *const RawEncoder, audio: *const RawEncoder) -> c_int;
    fn usv_encode_video_unit(
        settings: *const RawEncoder,
        rgb24: *const u8,
        frames: c_int,
        width: c_int,
        height: c_int,
        frame_rate: c_int,
        max_output_bytes: usize,
        timeout_ms: i64,
        data: *mut *mut u8,
        size: *mut usize,
    ) -> c_int;
    fn usv_encode_audio_track(
        settings: *const RawEncoder,
        pcm: *const i16,
        samples: c_int,
        rate: c_int,
        max_output_bytes: usize,
        timeout_ms: i64,
        data: *mut *mut u8,
        size: *mut usize,
    ) -> c_int;
    fn usv_mux_open(
        first_unit: *const u8,
        first_size: usize,
        audio_template: *const u8,
        audio_size: usize,
        formats: *const c_char,
        max_output_bytes: usize,
        timeout_ms: i64,
        muxer: *mut *mut Muxer,
    ) -> c_int;
    fn usv_mux_append(
        muxer: *mut Muxer,
        unit: *const u8,
        size: usize,
        offset: i64,
        formats: *const c_char,
        timeout_ms: i64,
        next: *mut i64,
    ) -> c_int;
    fn usv_mux_finish(
        muxer: *mut Muxer,
        audio: *const u8,
        size: usize,
        formats: *const c_char,
        timeout_ms: i64,
        data: *mut *mut u8,
        out_size: *mut usize,
    ) -> c_int;
    fn usv_mux_close(muxer: *mut Muxer);
    fn usv_decode_audio(
        data: *const u8,
        size: usize,
        formats: *const c_char,
        max_samples: i64,
        decoder_threads: c_int,
        max_output_bytes: usize,
        timeout_ms: i64,
        rate: *mut c_int,
        channels: *mut c_int,
        planar: *mut *mut f32,
        samples: *mut i64,
    ) -> c_int;
    fn usv_count_audio_samples(
        data: *const u8,
        size: usize,
        formats: *const c_char,
        max_samples: i64,
        decoder_threads: c_int,
        timeout_ms: i64,
        rate: *mut c_int,
        channels: *mut c_int,
        samples: *mut i64,
    ) -> c_int;
    fn usv_decode_video(
        fd: c_int,
        formats: *const c_char,
        video_codecs: *const c_char,
        frame_rate: c_int,
        start_frame: c_int,
        frames: c_int,
        width: c_int,
        height: c_int,
        decoder_threads: c_int,
        timeout_ms: i64,
        rgb24: *mut u8,
        size: usize,
        decoded: *mut c_int,
    ) -> c_int;
}

/// The shim's message for the failure it just reported on this thread.
fn last_error() -> String {
    // SAFETY: `usv_error` returns a pointer to a thread-local NUL-terminated buffer valid
    // until the next shim call on this thread; we guard null and copy immediately.
    let pointer = unsafe { usv_error() };
    if pointer.is_null() {
        return "the media shim failed without reporting an error message".to_owned();
    }
    // SAFETY: `pointer` is non-null and NUL-terminated for the duration of this copy.
    let message = unsafe { CStr::from_ptr(pointer) };
    message.to_string_lossy().into_owned()
}

/// Shim status codes locked against `USV_*` constants in `src/ffi/shim.c`.
const USV_OK: c_int = 0;
const USV_INVALID: c_int = -2;
const USV_MISSING_CODEC: c_int = -3;

/// Turns a shim return code into a result, reading the message it left.
///
/// The shim reports a failure of the media itself (a unit without a video
/// stream, a track without audio) with its own code, which is an invalid
/// input here.
fn check(code: c_int) -> Result<()> {
    match code {
        USV_OK => Ok(()),
        USV_INVALID => Err(Error::Invalid(last_error())),
        USV_MISSING_CODEC => Err(Error::MissingCodec(last_error())),
        _ => Err(Error::Codec(last_error())),
    }
}

/// Validated RAII owner for heap buffers allocated by the C FFmpeg shim (`usv_free` on drop).
///
/// Once constructed via [`ShimBuffer::from_raw_parts`], borrowing (`as_slice`) or copying
/// (`into_vec`) the elements is safe, and dropping the guard always releases the allocation even
/// if validation fails.
pub(crate) struct ShimBuffer<T> {
    ptr: Option<NonNull<T>>,
    len: usize,
}

impl<T> ShimBuffer<T> {
    /// Takes ownership of `pointer` and validates `len` elements in one step, ensuring `usv_free`
    /// runs even when validation fails.
    ///
    /// # Safety
    ///
    /// `pointer` must be null or a live shim allocation containing at least `len` initialized `T`
    /// elements when `len > 0`.
    unsafe fn from_raw_parts(pointer: *mut T, len: usize) -> Result<Self> {
        let mut owned = Self {
            ptr: NonNull::new(pointer),
            len: 0,
        };
        if len == 0 {
            return Ok(owned);
        }
        let Some(ptr) = owned.ptr else {
            return Err(Error::Codec(
                "the media shim returned a null buffer for a non-empty extent".to_owned(),
            ));
        };
        if !ptr.as_ptr().is_aligned() {
            return Err(Error::Codec(
                "the media shim returned an unaligned buffer".to_owned(),
            ));
        }
        if len
            .checked_mul(size_of::<T>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(Error::Codec(
                "the media shim returned a buffer extent exceeding isize::MAX".into(),
            ));
        }
        owned.len = len;
        Ok(owned)
    }

    /// Borrows the validated shim buffer directly without copying.
    pub(crate) fn as_slice(&self) -> &[T] {
        match self.ptr {
            Some(ptr) if self.len > 0 => {
                // SAFETY: `from_raw_parts` verified non-null, alignment, and byte-length bounds,
                // and construction guaranteed `self.len` initialized elements live until drop.
                unsafe { std::slice::from_raw_parts(ptr.as_ptr(), self.len) }
            }
            _ => &[],
        }
    }

    /// Copies the validated shim buffer into an owned `Vec<T>` and frees the shim allocation.
    pub(crate) fn into_vec(self) -> Vec<T>
    where
        T: Copy,
    {
        self.as_slice().to_vec()
    }
}

impl<T> Drop for ShimBuffer<T> {
    fn drop(&mut self) {
        if let Some(ptr) = self.ptr.take() {
            // SAFETY: `ptr` was allocated by the shim and is owned exclusively by `self`.
            unsafe { usv_free(ptr.as_ptr().cast::<c_void>()) };
        }
    }
}

/// Verifies that the FFmpeg runtime provides and opens both encoders.
pub(crate) fn require_codecs(video: EncoderConfig, audio: EncoderConfig) -> Result<()> {
    let (video, audio) = (RawEncoder::new(video), RawEncoder::new(audio));
    // SAFETY: both descriptions point at static strings that outlive the call.
    check(unsafe { usv_require_codecs(&video, &audio) })
}

/// Encodes `count` RGB24 frames into a self-contained MP4 with `encoder`.
pub(crate) fn encode_video_unit(
    encoder: EncoderConfig,
    frames: Rgb24Frames<'_>,
    count: u32,
    frame_rate: u32,
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> Result<ShimBuffer<u8>> {
    let c_frames = checked_positive_c_int(count, "frame count")?;
    let c_width = checked_positive_c_int(frames.width, "width")?;
    let c_height = checked_positive_c_int(frames.height, "height")?;
    let c_frame_rate = checked_positive_c_int(frame_rate, "frame rate")?;
    let expected_bytes = checked_rgb24_bytes(count, frames.width, frames.height)?;
    if frames.pixels.len() != expected_bytes {
        return Err(Error::Invalid(format!(
            "RGB24 buffer holds {} bytes, expected {expected_bytes} for {count}x{}x{}",
            frames.pixels.len(),
            frames.width,
            frames.height
        )));
    }
    let timeout = deadline.remaining_ms("encoding a video unit")?;
    let settings = RawEncoder::new(encoder);
    let mut data: *mut u8 = ptr::null_mut();
    let mut size: usize = 0;
    // SAFETY: `frames.pixels` is verified above to contain exactly `count * width * height * 3`
    // readable bytes with positive `c_int` dimensions, and `settings` points to static C strings;
    // the shim writes a freshly allocated buffer into `data`/`size` on success and leaves
    // `data == NULL` on failure.
    let code = unsafe {
        usv_encode_video_unit(
            &settings,
            frames.pixels.as_ptr(),
            c_frames,
            c_width,
            c_height,
            c_frame_rate,
            limits.output_bytes,
            timeout,
            &mut data,
            &mut size,
        )
    };
    check(code)?;
    // SAFETY: on success the shim handed ownership of `size` initialized bytes at `data`.
    unsafe { ShimBuffer::from_raw_parts(data, size) }
}

/// Encodes interleaved stereo int16 samples into a self-contained MP4 with
/// `encoder`.
pub(crate) fn encode_audio_track(
    encoder: EncoderConfig,
    pcm: &[i16],
    samples: u32,
    rate: u32,
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> Result<ShimBuffer<u8>> {
    let c_samples = checked_positive_c_int(samples, "audio sample count")?;
    let c_rate = checked_positive_c_int(rate, "audio sample rate")?;
    let expected_len = (samples as usize)
        .checked_mul(2)
        .ok_or_else(|| Error::Invalid("stereo PCM sample count overflows usize".to_owned()))?;
    if pcm.len() != expected_len {
        return Err(Error::Invalid(format!(
            "stereo PCM buffer holds {} i16 elements, expected {expected_len} for {samples} samples",
            pcm.len()
        )));
    }
    let timeout = deadline.remaining_ms("encoding an audio track")?;
    let settings = RawEncoder::new(encoder);
    let mut data: *mut u8 = ptr::null_mut();
    let mut size: usize = 0;
    // SAFETY: `pcm` is verified above to hold exactly `samples * 2` readable `i16` elements with
    // positive `c_int` `samples`/`rate`, and `settings` points to static C strings; the shim
    // writes a freshly allocated buffer into `data`/`size` on success and leaves `data == NULL`
    // on failure.
    let code = unsafe {
        usv_encode_audio_track(
            &settings,
            pcm.as_ptr(),
            c_samples,
            c_rate,
            limits.output_bytes,
            timeout,
            &mut data,
            &mut size,
        )
    };
    check(code)?;
    // SAFETY: on success the shim handed ownership of `size` initialized bytes at `data`.
    unsafe { ShimBuffer::from_raw_parts(data, size) }
}

/// An MP4 under assembly, owned by the shim.
///
/// The handle is always non-null while live and closed exactly once in [`Drop`].
pub(crate) struct OpenMuxer {
    pointer: NonNull<Muxer>,
}

// SAFETY: the handle owns an AVFormatContext and the streams inside it. FFmpeg
// contexts have no thread affinity, and the session holding the handle is guarded
// by a Mutex whose every use takes the lock, so moving the handle between threads
// transfers exclusive ownership.
unsafe impl Send for OpenMuxer {}

impl OpenMuxer {
    /// Opens an assembly whose streams match `first_unit`'s video stream and
    /// `audio_template`'s audio stream.
    pub(crate) fn open(
        first_unit: &[u8],
        audio_template: &[u8],
        limits: &ChildLimits,
        deadline: CallDeadline,
    ) -> Result<Self> {
        let timeout = deadline.remaining_ms("opening a media container")?;
        let mut pointer: *mut Muxer = ptr::null_mut();
        // SAFETY: both slices outlive the call; the shim copies the stream
        // parameters it needs and writes its own non-null handle into `pointer` on success.
        let code = unsafe {
            usv_mux_open(
                first_unit.as_ptr(),
                first_unit.len(),
                audio_template.as_ptr(),
                audio_template.len(),
                UNIT_DEMUXERS.as_ptr(),
                limits.output_bytes,
                timeout,
                &mut pointer,
            )
        };
        check(code)?;
        let pointer = NonNull::new(pointer).ok_or_else(|| {
            Error::Codec("the muxer shim returned a null handle on success".to_owned())
        })?;
        Ok(Self { pointer })
    }

    /// Muxes one unit's video packets at decode time `offset`, returning the
    /// decode time where the next unit starts.
    pub(crate) fn append(
        &mut self,
        unit: &[u8],
        offset: i64,
        deadline: CallDeadline,
    ) -> Result<i64> {
        let timeout = deadline.remaining_ms("appending to a media container")?;
        let mut next = offset;
        // SAFETY: `self.pointer` is a live open assembly and `unit` outlives the
        // call; the shim writes the next decode time into `next`.
        let code = unsafe {
            usv_mux_append(
                self.pointer.as_ptr(),
                unit.as_ptr(),
                unit.len(),
                offset,
                UNIT_DEMUXERS.as_ptr(),
                timeout,
                &mut next,
            )
        };
        check(code)?;
        Ok(next)
    }

    /// Muxes the encoded audio track and finalizes the container; `self` drops
    /// and closes the shim assembly on both success and failure.
    pub(crate) fn finish(self, audio: &[u8], deadline: CallDeadline) -> Result<ShimBuffer<u8>> {
        let timeout = deadline.remaining_ms("finalizing a media container")?;
        let mut data: *mut u8 = ptr::null_mut();
        let mut size: usize = 0;
        // SAFETY: `self.pointer` is a live open assembly and `audio` outlives the
        // call; the shim writes its own allocation into `data`/`size` on success and leaves
        // `self.pointer` valid for `usv_mux_close` in `Drop`.
        let code = unsafe {
            usv_mux_finish(
                self.pointer.as_ptr(),
                audio.as_ptr(),
                audio.len(),
                UNIT_DEMUXERS.as_ptr(),
                timeout,
                &mut data,
                &mut size,
            )
        };
        check(code)?;
        // SAFETY: on success the shim handed ownership of `size` initialized bytes at `data`.
        unsafe { ShimBuffer::from_raw_parts(data, size) }
    }
}

impl Drop for OpenMuxer {
    fn drop(&mut self) {
        // SAFETY: `self.pointer` is exclusively owned by `self` and closed exactly once here.
        unsafe { usv_mux_close(self.pointer.as_ptr()) };
    }
}

/// Decodes the first audio stream of `data` to planar float, one channel
/// plane after another (`channels * samples` floats).
///
/// The track is read through the demuxers of audio conditions and of reference videos, whose
/// soundtracks are read too ([`readable::AUDIO_DEMUXERS`], [`readable::VIDEO_DEMUXERS`]), and is
/// refused as invalid past [`readable::AUDIO_SAMPLES`] samples per channel.
pub(crate) fn decode_audio(
    data: &[u8],
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> Result<DecodedAudio> {
    let formats =
        demuxers(&[&readable::AUDIO_DEMUXERS[..], &readable::VIDEO_DEMUXERS[..]].concat())?;
    let max_samples = i64::try_from(readable::AUDIO_SAMPLES).unwrap_or(i64::MAX);
    let timeout = deadline.remaining_ms("decoding an audio track")?;
    let mut rate: c_int = 0;
    let mut channels: c_int = 0;
    let mut samples: i64 = 0;
    let mut planar: *mut f32 = ptr::null_mut();
    // SAFETY: `data` and `formats` outlive the call; on success the shim writes a freshly
    // allocated `channels * samples` float buffer (or NULL when empty) into `planar`.
    let code = unsafe {
        usv_decode_audio(
            data.as_ptr(),
            data.len(),
            formats.as_ptr(),
            max_samples,
            decoder_threads(limits),
            limits.output_bytes,
            timeout,
            &mut rate,
            &mut channels,
            &mut planar,
            &mut samples,
        )
    };
    check(code)?;
    let count = if rate <= 0 || channels <= 0 || samples < 0 {
        Err(Error::Codec(
            "the audio decoder reported an invalid track extent".to_owned(),
        ))
    } else {
        (channels as usize)
            .checked_mul(samples as usize)
            .ok_or_else(|| {
                Error::Codec("the audio decoder reported an overflowing track extent".to_owned())
            })
    };
    let count = match count {
        Ok(count) => count,
        Err(error) => {
            if !planar.is_null() {
                // SAFETY: `planar` was allocated by the shim on success and has not been freed.
                unsafe { usv_free(planar.cast::<c_void>()) };
            }
            return Err(error);
        }
    };
    // SAFETY: the shim allocated `count` initialized floats when `count > 0`; `from_raw_parts`
    // owns `planar` (freeing it on validation error or drop) and verifies non-null, alignment,
    // and byte-length bounds.
    let values = unsafe { ShimBuffer::from_raw_parts(planar, count) }?.into_vec();
    Ok(DecodedAudio {
        rate: rate as u32,
        channels: channels as usize,
        samples: samples as usize,
        planar: values,
    })
}

/// Counts the decoded samples of the first audio stream of `data` without retaining PCM planes.
pub(crate) fn count_audio_samples(
    data: &[u8],
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> Result<DecodedTrack> {
    let formats =
        demuxers(&[&readable::AUDIO_DEMUXERS[..], &readable::VIDEO_DEMUXERS[..]].concat())?;
    let max_samples = i64::try_from(readable::AUDIO_SAMPLES).unwrap_or(i64::MAX);
    let timeout = deadline.remaining_ms("counting audio samples")?;
    let mut rate: c_int = 0;
    let mut channels: c_int = 0;
    let mut samples: i64 = 0;
    // SAFETY: `data` and `formats` outlive the call; the shim writes scalar counts only.
    let code = unsafe {
        usv_count_audio_samples(
            data.as_ptr(),
            data.len(),
            formats.as_ptr(),
            max_samples,
            decoder_threads(limits),
            timeout,
            &mut rate,
            &mut channels,
            &mut samples,
        )
    };
    check(code)?;
    if rate <= 0 || channels <= 0 || samples < 0 {
        return Err(Error::Codec(
            "the audio decoder reported an invalid track extent".to_owned(),
        ));
    }
    Ok(DecodedTrack {
        rate: rate as u32,
        channels: channels as usize,
        samples: samples as usize,
    })
}

/// The text of a terminated C string field.
fn field(text: &[c_char]) -> String {
    let bytes: Vec<u8> = text
        .iter()
        .take_while(|&&byte| byte != 0)
        // `c_char` is signed on some targets; the byte is the same either way.
        .map(|&byte| byte.to_ne_bytes()[0])
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Probes `data` through the demuxers `formats` names, within `timeout_ms`; nothing is decoded.
pub(crate) fn probe_media(
    data: &[u8],
    formats: &[&str],
    timeout_ms: i64,
) -> Result<ContainerFormat> {
    let formats = demuxers(formats)?;
    let mut raw = RawProbe::zeroed();
    // SAFETY: `data` and `formats` outlive the call; the shim writes `raw`
    // and keeps no pointer.
    let code = unsafe {
        usv_probe_media(
            data.as_ptr(),
            data.len(),
            formats.as_ptr(),
            timeout_ms,
            &mut raw,
        )
    };
    check(code)?;
    let unsigned = |value: c_int| u32::try_from(value).unwrap_or(0);
    let ratio = |numerator: c_int, denominator: c_int| {
        let numerator = u32::try_from(numerator).ok().filter(|&value| value > 0)?;
        let denominator = u32::try_from(denominator).ok().filter(|&value| value > 0)?;
        Some((numerator, denominator))
    };
    let video = (raw.has_video != 0).then(|| VideoStream {
        codec: field(&raw.video_codec),
        pixel_format: field(&raw.pixel_format),
        width: unsigned(raw.width),
        height: unsigned(raw.height),
        sample_aspect: ratio(raw.sample_aspect_num, raw.sample_aspect_den),
        frame_rate: ratio(raw.average_rate_num, raw.average_rate_den)
            .or_else(|| ratio(raw.base_rate_num, raw.base_rate_den)),
        rotation: (raw.has_rotation != 0).then_some(raw.rotation),
        frames: u64::try_from(raw.frames).unwrap_or(0),
    });
    if let Some(stream) = &video
        && !readable::VIDEO_CODECS.contains(&stream.codec.as_str())
    {
        return Err(Error::Invalid(format!(
            "video codec {:?} is not supported; supported codecs are {}",
            stream.codec,
            readable::VIDEO_CODECS.join(", ")
        )));
    }
    Ok(ContainerFormat {
        format_name: field(&raw.format_name),
        video,
        audio: (raw.has_audio != 0).then(|| AudioStream {
            codec: field(&raw.audio_codec),
            rate: unsigned(raw.audio_rate),
            channels: unsigned(raw.audio_channels),
            bit_rate: u64::try_from(raw.audio_bit_rate)
                .ok()
                .filter(|&rate| rate > 0),
            duration: u64::try_from(raw.audio_duration)
                .ok()
                .map(Duration::from_micros),
        }),
    })
}

/// Decodes `clip.frames` frames starting at `clip.start_frame` (at `clip.frame_rate` and
/// `clip.resolution`) of the reference video `source` holds, read through
/// [`readable::VIDEO_DEMUXERS`] and validated against [`readable::VIDEO_CODECS`], into `rgb24`,
/// which must be exactly the clip's RGB24 frames. Returns the clip frames the video produced,
/// fewer than `clip.frames` when the video ends first. The file's offset is not moved.
pub(crate) fn decode_video(
    source: &std::fs::File,
    clip: &VideoClip,
    rgb24: &mut [u8],
    limits: &ChildLimits,
    deadline: CallDeadline,
) -> Result<u32> {
    let c_frame_rate = checked_positive_c_int(clip.frame_rate, "frame rate")?;
    let c_start_frame = checked_c_int(clip.start_frame, "start frame")?;
    let c_frames = checked_positive_c_int(clip.frames, "frame count")?;
    let c_width = checked_positive_c_int(clip.resolution.0, "width")?;
    let c_height = checked_positive_c_int(clip.resolution.1, "height")?;
    let expected_bytes = checked_rgb24_bytes(clip.frames, clip.resolution.0, clip.resolution.1)?;
    if rgb24.len() != expected_bytes {
        return Err(Error::Invalid(format!(
            "a reference video's RGB24 buffer holds {} bytes, expected {expected_bytes}",
            rgb24.len()
        )));
    }
    let timeout = deadline.remaining_ms("decoding a reference video")?;
    let formats = demuxers(&readable::VIDEO_DEMUXERS)?;
    let video_codecs = demuxers(&readable::VIDEO_CODECS)?;
    let mut decoded: c_int = 0;
    // SAFETY: the descriptor stays open for the call; `rgb24` is verified above to match
    // `frames * width * height * 3` writable bytes (also checked by the shim), and `decoded` is a
    // live writable `c_int`.
    let code = unsafe {
        usv_decode_video(
            source.as_raw_fd(),
            formats.as_ptr(),
            video_codecs.as_ptr(),
            c_frame_rate,
            c_start_frame,
            c_frames,
            c_width,
            c_height,
            decoder_threads(limits),
            timeout,
            rgb24.as_mut_ptr(),
            rgb24.len(),
            &mut decoded,
        )
    };
    check(code)?;
    let decoded = u32::try_from(decoded)
        .ok()
        .filter(|&count| count <= clip.frames)
        .ok_or_else(|| {
            Error::Codec(format!(
                "the video decoder reported an out-of-range frame count {decoded} for {} requested frames",
                clip.frames
            ))
        })?;
    Ok(decoded)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DUMMY_ENCODER: EncoderConfig = (c"libx264", c"", 1, 1_000_000);

    #[test]
    fn encode_video_unit_rejects_short_buffer_and_overflow_before_c() {
        let limits = ChildLimits::for_host();
        let deadline = CallDeadline::after(limits.call_deadline);
        let short = Rgb24Frames {
            pixels: &[0u8; 5],
            height: 2,
            width: 2,
        };
        let err = encode_video_unit(DUMMY_ENCODER, short, 1, 24, &limits, deadline)
            .err()
            .expect("short RGB24 slice must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");

        let empty = Rgb24Frames {
            pixels: &[],
            height: 2,
            width: 2,
        };
        let err = encode_video_unit(DUMMY_ENCODER, empty, 0, 24, &limits, deadline)
            .err()
            .expect("zero frames must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");

        let err = encode_video_unit(DUMMY_ENCODER, empty, u32::MAX, 24, &limits, deadline)
            .err()
            .expect("frames exceeding c_int::MAX must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");
    }

    #[test]
    fn encode_audio_track_rejects_mismatched_pcm_and_invalid_extents_before_c() {
        let limits = ChildLimits::for_host();
        let deadline = CallDeadline::after(limits.call_deadline);
        let err = encode_audio_track(DUMMY_ENCODER, &[0i16; 3], 2, 48_000, &limits, deadline)
            .err()
            .expect("short stereo PCM buffer must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");

        let err = encode_audio_track(DUMMY_ENCODER, &[], 0, 48_000, &limits, deadline)
            .err()
            .expect("zero samples must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");

        let err = encode_audio_track(DUMMY_ENCODER, &[0i16; 2], 1, u32::MAX, &limits, deadline)
            .err()
            .expect("rate exceeding c_int::MAX must be rejected before FFI");
        assert!(matches!(err, Error::Invalid(_)), "got {err:?}");
    }
}
