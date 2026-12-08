//! The safe Rust side of the FFmpeg shim (`ffi/shim.c`).
//!
//! Every function here copies what the shim produced into owned Rust values
//! and frees the shim's allocation, so no libav* pointer survives a call. The
//! shim reports failures with a negative code and a message in a thread-local
//! buffer, which becomes [`Error::Codec`].

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::fd::AsRawFd as _;
use std::ptr;
use std::time::Duration;

use crate::limits::CALL_DEADLINE;
use crate::types::{AudioStream, ContainerFormat, DecodedTrack, VideoStream, readable};
use crate::{Error, Result};

/// The deadline, in milliseconds, of every shim call that reads media but states none of its
/// own: [`CALL_DEADLINE`], after which the shim stops reading and decoding and fails the call.
const CALL_TIMEOUT_MS: i64 = CALL_DEADLINE.as_millis() as i64;

/// The demuxer the crate's own encoded units and tracks are read back through when they are
/// assembled: they are MP4, which FFmpeg's ISO-BMFF demuxer reads.
const UNIT_DEMUXERS: &CStr = c"mov";

/// `names` as the shim takes a demuxer whitelist: FFmpeg's names, comma-separated.
fn demuxers(names: &[&str]) -> Result<CString> {
    CString::new(names.join(","))
        .map_err(|_| Error::Codec("a demuxer name holds a NUL byte".to_owned()))
}

/// An encoder as the shim's `UsvEncoder` lays it out.
#[repr(C)]
struct RawEncoder {
    name: *const c_char,
    options: *const c_char,
    threads: c_int,
    bit_rate: i64,
}

/// The parameters of an FFmpeg encoder passed into the shim: `(name, options, threads, bit_rate)`.
pub(crate) type EncoderSpec = (&'static CStr, &'static CStr, u32, u32);

impl RawEncoder {
    /// The shim's view of an encoder's static parameters; its strings are static,
    /// so the view stays valid for any call.
    fn new((name, options, threads, bit_rate): EncoderSpec) -> Self {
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
        timeout_ms: i64,
        data: *mut *mut u8,
        size: *mut usize,
    ) -> c_int;
    fn usv_encode_audio_track(
        settings: *const RawEncoder,
        pcm: *const i16,
        samples: c_int,
        rate: c_int,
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
        timeout_ms: i64,
        rate: *mut c_int,
        channels: *mut c_int,
        samples: *mut i64,
    ) -> c_int;
    fn usv_decode_video(
        fd: c_int,
        formats: *const c_char,
        frame_rate: c_int,
        start_frame: c_int,
        frames: c_int,
        width: c_int,
        height: c_int,
        timeout_ms: i64,
        rgb24: *mut u8,
        size: usize,
        decoded: *mut c_int,
    ) -> c_int;
}

/// The shim's message for the failure it just reported on this thread.
fn last_error() -> String {
    // SAFETY: the shim returns a pointer to a thread-local buffer that is
    // valid until the next shim call on this thread, and we copy it here.
    let message = unsafe { CStr::from_ptr(usv_error()) };
    message.to_string_lossy().into_owned()
}

/// Turns a shim return code into a result, reading the message it left.
///
/// The shim reports a failure of the media itself (a unit without a video
/// stream, a track without audio) with its own code, which is an invalid
/// input here.
fn check(code: c_int) -> Result<()> {
    const INVALID: c_int = -2;
    const MISSING_CODEC: c_int = -3;
    if code == 0 {
        Ok(())
    } else if code == INVALID {
        Err(Error::Invalid(last_error()))
    } else if code == MISSING_CODEC {
        Err(Error::MissingCodec(last_error()))
    } else {
        Err(Error::Codec(last_error()))
    }
}

/// RAII owner for heap buffers allocated by the C FFmpeg shim (`usv_free` on drop).
struct ShimBuffer<T>(*mut T);

impl<T> ShimBuffer<T> {
    /// Takes ownership of `pointer` returned by the shim (null is allowed and drops as a no-op).
    ///
    /// # Safety
    ///
    /// `pointer` must be null or a live allocation returned by the shim that has not been freed.
    unsafe fn from_raw(pointer: *mut T) -> Self {
        Self(pointer)
    }

    fn is_null(&self) -> bool {
        self.0.is_null()
    }

    /// Borrows `len` elements from the shim allocation.
    ///
    /// # Safety
    ///
    /// When `self` is non-null, it must point to at least `len` initialized `T` elements.
    unsafe fn as_slice(&self, len: usize) -> &[T] {
        if self.0.is_null() {
            &[]
        } else {
            // SAFETY: caller guarantees `len` initialized elements at `self.0`.
            unsafe { std::slice::from_raw_parts(self.0, len) }
        }
    }
}

impl<T> Drop for ShimBuffer<T> {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was allocated by the shim and is owned exclusively by `self`.
            unsafe { usv_free(self.0.cast::<c_void>()) };
        }
    }
}

/// Copies the shim's allocation at `data`/`size` into a vector and frees it.
///
/// # Safety
///
/// `data` must be null or an allocation of `size` bytes from the shim, which
/// hands ownership of its buffers to the caller.
unsafe fn take_bytes(data: *mut u8, size: usize) -> Vec<u8> {
    // SAFETY: caller guarantees `data` is null or a shim-owned allocation of `size` bytes.
    let buffer = unsafe { ShimBuffer::from_raw(data) };
    // SAFETY: `buffer` holds `size` readable bytes whenever non-null.
    unsafe { buffer.as_slice(size) }.to_vec()
}

/// Verifies that the FFmpeg runtime provides and opens both encoders.
pub(crate) fn require_codecs(video: EncoderSpec, audio: EncoderSpec) -> Result<()> {
    let (video, audio) = (RawEncoder::new(video), RawEncoder::new(audio));
    // SAFETY: both descriptions point at static strings that outlive the call.
    check(unsafe { usv_require_codecs(&video, &audio) })
}

/// Encodes `frames` RGB24 frames into a self-contained MP4 with `encoder`.
pub(crate) fn encode_video_unit(
    encoder: EncoderSpec,
    rgb24: &[u8],
    frames: u32,
    height: u32,
    width: u32,
    frame_rate: u32,
) -> Result<Vec<u8>> {
    let frame_bytes = rgb24.len() / frames.max(1) as usize;
    debug_assert_eq!(frame_bytes, height as usize * width as usize * 3);
    let settings = RawEncoder::new(encoder);
    let mut data: *mut u8 = ptr::null_mut();
    let mut size: usize = 0;
    // SAFETY: `rgb24` holds `frames` frames of `width * height * 3` bytes,
    // checked by the caller, and the encoder's strings are static; the shim
    // writes its own allocation into `data`/`size` on success and leaves
    // `data == NULL` on failure.
    let code = unsafe {
        usv_encode_video_unit(
            &settings,
            rgb24.as_ptr(),
            frames as c_int,
            width as c_int,
            height as c_int,
            frame_rate as c_int,
            CALL_TIMEOUT_MS,
            &mut data,
            &mut size,
        )
    };
    check(code)?;
    // SAFETY: on success the shim set `data` to an allocation of `size` bytes.
    Ok(unsafe { take_bytes(data, size) })
}

/// Encodes interleaved stereo int16 samples into a self-contained MP4 with
/// `encoder`.
pub(crate) fn encode_audio_track(
    encoder: EncoderSpec,
    pcm: &[i16],
    samples: u32,
    rate: u32,
) -> Result<Vec<u8>> {
    let settings = RawEncoder::new(encoder);
    let mut data: *mut u8 = ptr::null_mut();
    let mut size: usize = 0;
    // SAFETY: `pcm` holds `samples` interleaved stereo pairs and the
    // encoder's strings are static; the shim writes its own allocation into
    // `data`/`size` on success and leaves `data == NULL` on failure.
    let code = unsafe {
        usv_encode_audio_track(
            &settings,
            pcm.as_ptr(),
            samples as c_int,
            rate as c_int,
            CALL_TIMEOUT_MS,
            &mut data,
            &mut size,
        )
    };
    check(code)?;
    // SAFETY: on success the shim set `data` to an allocation of `size` bytes.
    Ok(unsafe { take_bytes(data, size) })
}

/// An MP4 under assembly, owned by the shim.
pub(crate) struct OpenMuxer {
    pointer: *mut Muxer,
}

// SAFETY: the handle owns an AVFormatContext and the streams inside it. FFmpeg
// contexts have no thread affinity, and the session holding the handle is guarded
// by a Mutex whose every use takes the lock, so moving the handle between threads
// transfers exclusive ownership.
unsafe impl Send for OpenMuxer {}

impl OpenMuxer {
    /// Opens an assembly whose streams match `first_unit`'s video stream and
    /// `audio_template`'s audio stream.
    pub(crate) fn open(first_unit: &[u8], audio_template: &[u8]) -> Result<Self> {
        let mut pointer: *mut Muxer = ptr::null_mut();
        // SAFETY: both slices outlive the call; the shim copies the stream
        // parameters it needs and writes its own handle into `pointer`.
        let code = unsafe {
            usv_mux_open(
                first_unit.as_ptr(),
                first_unit.len(),
                audio_template.as_ptr(),
                audio_template.len(),
                UNIT_DEMUXERS.as_ptr(),
                CALL_TIMEOUT_MS,
                &mut pointer,
            )
        };
        check(code)?;
        Ok(Self { pointer })
    }

    /// Muxes one unit's video packets at decode time `offset`, returning the
    /// decode time where the next unit starts.
    pub(crate) fn append(&mut self, unit: &[u8], offset: i64) -> Result<i64> {
        let mut next = offset;
        // SAFETY: `self.pointer` is an open assembly and `unit` outlives the
        // call; the shim writes the next decode time into `next`.
        let code = unsafe {
            usv_mux_append(
                self.pointer,
                unit.as_ptr(),
                unit.len(),
                offset,
                UNIT_DEMUXERS.as_ptr(),
                CALL_TIMEOUT_MS,
                &mut next,
            )
        };
        check(code)?;
        Ok(next)
    }

    /// Muxes the encoded audio track and finalizes the container.
    pub(crate) fn finish(mut self, audio: &[u8]) -> Result<Vec<u8>> {
        let mut data: *mut u8 = ptr::null_mut();
        let mut size: usize = 0;
        // SAFETY: `self.pointer` is an open assembly and `audio` outlives the
        // call; the shim writes its own allocation into `data`/`size`.
        let code = unsafe {
            usv_mux_finish(
                self.pointer,
                audio.as_ptr(),
                audio.len(),
                UNIT_DEMUXERS.as_ptr(),
                CALL_TIMEOUT_MS,
                &mut data,
                &mut size,
            )
        };
        check(code)?;
        // SAFETY: on success the shim set `data` to an allocation of `size`
        // bytes and the assembly is emptied.
        let bytes = unsafe { take_bytes(data, size) };
        self.release();
        Ok(bytes)
    }

    /// Releases the shim's assembly without writing a trailer.
    fn release(&mut self) {
        if !self.pointer.is_null() {
            // SAFETY: `self.pointer` is a live assembly, closed exactly once
            // because `release` clears it.
            unsafe { usv_mux_close(self.pointer) };
            self.pointer = ptr::null_mut();
        }
    }
}

impl Drop for OpenMuxer {
    fn drop(&mut self) {
        self.release();
    }
}

/// Decodes the first audio stream of `data` to planar float, one channel
/// plane after another (`channels * samples` floats).
///
/// The track is read through the demuxers of audio conditions and of reference videos, whose
/// soundtracks are read too ([`readable::AUDIO_DEMUXERS`], [`readable::VIDEO_DEMUXERS`]), and is
/// refused as invalid past [`readable::AUDIO_SAMPLES`] samples per channel.
pub(crate) fn decode_audio(data: &[u8]) -> Result<DecodedAudio> {
    let formats =
        demuxers(&[&readable::AUDIO_DEMUXERS[..], &readable::VIDEO_DEMUXERS[..]].concat())?;
    let max_samples = i64::try_from(readable::AUDIO_SAMPLES).unwrap_or(i64::MAX);
    let mut rate: c_int = 0;
    let mut channels: c_int = 0;
    let mut samples: i64 = 0;
    let mut planar: *mut f32 = ptr::null_mut();
    // SAFETY: `data` outlives the call; the shim writes its own allocation
    // into `planar` with `channels * samples` floats.
    let code = unsafe {
        usv_decode_audio(
            data.as_ptr(),
            data.len(),
            formats.as_ptr(),
            max_samples,
            CALL_TIMEOUT_MS,
            &mut rate,
            &mut channels,
            &mut planar,
            &mut samples,
        )
    };
    check(code)?;
    // SAFETY: on success the shim hands ownership of `planar` (null or `channels * samples`
    // floats) to the caller; wrapping it immediately guarantees `usv_free` on every exit path.
    let planar = unsafe { ShimBuffer::from_raw(planar) };
    if rate <= 0 || channels <= 0 || samples < 0 {
        return Err(Error::Codec(
            "the audio decoder reported an invalid track extent".to_owned(),
        ));
    }
    let count = (channels as usize)
        .checked_mul(samples as usize)
        .ok_or_else(|| {
            Error::Codec("the audio decoder reported an overflowing track extent".to_owned())
        })?;
    if samples > 0 && planar.is_null() {
        return Err(Error::Codec(
            "the audio decoder returned a null buffer for non-empty samples".to_owned(),
        ));
    }
    let values = if planar.is_null() {
        Vec::new()
    } else {
        // SAFETY: the shim allocated `count` floats at `planar` and handed ownership to `planar`.
        unsafe { planar.as_slice(count) }.to_vec()
    };
    Ok(DecodedAudio {
        rate: rate as u32,
        channels: channels as usize,
        samples: samples as usize,
        planar: values,
    })
}

/// Counts the decoded samples of the first audio stream of `data` without retaining PCM planes.
pub(crate) fn count_audio_samples(data: &[u8]) -> Result<DecodedTrack> {
    let formats =
        demuxers(&[&readable::AUDIO_DEMUXERS[..], &readable::VIDEO_DEMUXERS[..]].concat())?;
    let max_samples = i64::try_from(readable::AUDIO_SAMPLES).unwrap_or(i64::MAX);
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
            CALL_TIMEOUT_MS,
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
    // SAFETY: all-zero is a valid value of the plain C struct.
    let mut raw: RawProbe = unsafe { std::mem::zeroed() };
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
    Ok(ContainerFormat {
        format_name: field(&raw.format_name),
        video: (raw.has_video != 0).then(|| VideoStream {
            codec: field(&raw.video_codec),
            pixel_format: field(&raw.pixel_format),
            width: unsigned(raw.width),
            height: unsigned(raw.height),
            sample_aspect: ratio(raw.sample_aspect_num, raw.sample_aspect_den),
            frame_rate: ratio(raw.average_rate_num, raw.average_rate_den)
                .or_else(|| ratio(raw.base_rate_num, raw.base_rate_den)),
            rotation: (raw.has_rotation != 0).then_some(raw.rotation),
            frames: u64::try_from(raw.frames).unwrap_or(0),
        }),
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

/// Decodes `frames` frames starting at `start_frame` (at `frame_rate` and `resolution`) of the
/// reference video `source` holds, read through [`readable::VIDEO_DEMUXERS`], into `rgb24`, which
/// must be exactly the clip's RGB24 frames. Returns the clip frames the video produced, fewer
/// than `frames` when the video ends first. The file's offset is not moved.
pub(crate) fn decode_video(
    source: &std::fs::File,
    frame_rate: u32,
    start_frame: u32,
    frames: u32,
    resolution: (u32, u32),
    rgb24: &mut [u8],
) -> Result<u32> {
    let int = |value: u32, what: &str| {
        c_int::try_from(value).map_err(|_| {
            Error::Invalid(format!(
                "a reference video's {what} of {value} is out of range"
            ))
        })
    };
    let formats = demuxers(&readable::VIDEO_DEMUXERS)?;
    let mut decoded: c_int = 0;
    // SAFETY: the descriptor stays open for the call; `rgb24` is writable for
    // its length, which the shim checks against the clip before writing; the
    // shim writes one count into `decoded`.
    let code = unsafe {
        usv_decode_video(
            source.as_raw_fd(),
            formats.as_ptr(),
            int(frame_rate, "frame rate")?,
            int(start_frame, "start frame")?,
            int(frames, "frame count")?,
            int(resolution.0, "width")?,
            int(resolution.1, "height")?,
            CALL_TIMEOUT_MS,
            rgb24.as_mut_ptr(),
            rgb24.len(),
            &mut decoded,
        )
    };
    check(code)?;
    Ok(u32::try_from(decoded).unwrap_or(0))
}
