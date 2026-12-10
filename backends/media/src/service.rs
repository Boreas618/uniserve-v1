//! Child-side request dispatcher (`Service`) running inside the `hlse-media` subprocess.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Write as _};
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::Mutex;
use std::time::Duration;

use proto::media::ArtifactMedia as _;
use service::Connection;

use crate::codec;
use crate::limits::{ChildLimits, STREAM_CHUNK_BYTES, elements_within};
use crate::mux::Mp4Muxer;
use crate::probe;
use crate::read;
use crate::subprocess::{
    Request, Response, ensure_no_descriptors, error_response, extract_optional_fd,
    map_optional_payload, seal_from_writer, seal_to_memfd,
};
use crate::types::{AudioTransform, Rgb24Frames, VideoClip};
use crate::{Error, Result};

/// Stateful dispatcher executing [`Request`]s inside the long-lived `hlse-media` process.
#[derive(Default)]
pub struct Service {
    containers: Mutex<BTreeMap<u64, Mp4Muxer>>,
    /// The CPU time each request may use, armed before it runs; `None` arms nothing.
    cpu_per_call: Option<Duration>,
    limits: ChildLimits,
}

impl Service {
    /// Creates a new media subprocess service with no open containers.
    pub fn new() -> Self {
        Self::default()
    }

    /// Configures the resource limits enforced by this service.
    #[must_use]
    pub fn with_limits(mut self, limits: ChildLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Before each request, limits this process's CPU time (`RLIMIT_CPU`) to what earlier
    /// requests used plus `limit`, so one request that runs away is killed by the kernel
    /// (`SIGXCPU`) however its deadline fares. For the process the service owns: the
    /// `hlse-media` binary arms [`crate::limits::ChildLimits::cpu_limit`].
    #[must_use]
    pub fn cpu_per_call(mut self, limit: Duration) -> Self {
        self.cpu_per_call = Some(limit);
        self
    }

    /// Dispatches one request and its attached `SCM_RIGHTS` `memfd` descriptors, returning the
    /// response envelope and any output `memfd` descriptors.
    pub fn dispatch(
        &self,
        request: Request,
        descriptors: Vec<OwnedFd>,
    ) -> (Response, Vec<OwnedFd>) {
        match self.dispatch_inner(request, descriptors) {
            Ok(reply) => reply,
            Err(error) => (error_response(error), Vec::new()),
        }
    }

    /// Serves requests on `connection` until the peer closes it or `stop` fires.
    ///
    /// # Errors
    ///
    /// Returns any unexpected socket or frame decoding failure.
    pub fn serve(
        &self,
        mut connection: Connection,
        stop: Option<BorrowedFd<'_>>,
    ) -> io::Result<()> {
        loop {
            let (request, descriptors) = match recv_request(&mut connection, stop) {
                Ok(Some(frame)) => frame,
                Ok(None) => return Ok(()),
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(error) => return Err(error),
            };
            if let Some(limit) = self.cpu_per_call {
                arm_cpu_limit(limit)?;
            }
            let (response, out_fds) = self.dispatch(request, descriptors);
            if out_fds.is_empty() {
                connection.deliver(&response)?;
            } else {
                let borrowed: Vec<BorrowedFd<'_>> = out_fds.iter().map(OwnedFd::as_fd).collect();
                connection.send_with(&response, &borrowed)?;
                connection.flush()?;
            }
        }
    }

    fn dispatch_inner(
        &self,
        request: Request,
        descriptors: Vec<OwnedFd>,
    ) -> Result<(Response, Vec<OwnedFd>)> {
        match request {
            Request::Ping => {
                ensure_no_descriptors(&descriptors)?;
                Ok((Response::Pong, Vec::new()))
            }
            Request::RequireCodecs => {
                ensure_no_descriptors(&descriptors)?;
                codec::require_codecs_with_limits(&self.limits)?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::ProbeContainer {
                bytes,
                formats,
                timeout_ms,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let refs: Vec<&str> = formats.iter().map(String::as_str).collect();
                let timeout = Duration::from_millis(timeout_ms).min(self.limits.call_deadline);
                let container = probe::probe_container(slice, &refs, timeout)?;
                Ok((Response::Container(container), Vec::new()))
            }
            Request::DecodedTrack { bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let track = probe::decoded_track_with_limits(slice, &self.limits)?;
                Ok((Response::AudioTrack(track), Vec::new()))
            }
            Request::EncodeVideoUnit {
                bytes,
                width,
                height,
                frame_rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let pixels = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let unit = codec::encode_video_unit_with_limits(
                    Rgb24Frames {
                        pixels,
                        width,
                        height,
                    },
                    frame_rate,
                    &self.limits,
                )?;
                media_reply(&unit)
            }
            Request::EncodeAudioTrack {
                bytes,
                samples,
                rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let raw = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let channels = codec::PCM_CHANNELS as usize;
                let frame_bytes = channels * size_of::<i16>();
                if !raw.len().is_multiple_of(frame_bytes) {
                    return Err(Error::invalid(
                        "audio capture has invalid stereo dimensions",
                    ));
                }
                if samples < 1 || rate < 1 || samples > i32::MAX as usize || rate > i32::MAX as u32
                {
                    return Err(Error::invalid(
                        "audio track length and rate must be positive",
                    ));
                }
                // Decode directly into the exact target sample count (truncating or zero-padding
                // in one allocation) so `codec::encode_audio_track` never makes a second padded copy.
                let total_elements = elements_within::<i16>(
                    "an audio track",
                    &[samples, channels],
                    self.limits.output_bytes,
                )?;
                let mut pcm = vec![0_i16; total_elements];
                for (slot, chunk) in pcm.iter_mut().zip(raw.as_chunks::<2>().0) {
                    *slot = i16::from_le_bytes(*chunk);
                }
                let track =
                    codec::encode_audio_track_with_limits(&pcm, samples, rate, &self.limits)?;
                media_reply(&track)
            }
            Request::OpenContainer {
                id,
                first_unit_bytes,
                frame_rate,
                audio_rate,
            } => {
                let mapped = map_optional_payload(first_unit_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                // Check duplicate ID before opening FFmpeg / encoding the silence audio template.
                {
                    let containers = self
                        .containers
                        .lock()
                        .unwrap_or_else(|error| error.into_inner());
                    if containers.contains_key(&id) {
                        return Err(Error::invalid(format!("container {id} is already open")));
                    }
                }
                let container =
                    Mp4Muxer::open_with_limits(slice, frame_rate, audio_rate, &self.limits)?;
                let mut containers = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                if containers.contains_key(&id) {
                    return Err(Error::invalid(format!("container {id} is already open")));
                }
                containers.insert(id, container);
                Ok((Response::Ok, Vec::new()))
            }
            Request::AppendContainer {
                id,
                unit_bytes,
                offset,
            } => {
                let mapped = map_optional_payload(unit_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let mut containers = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let container = containers
                    .get_mut(&id)
                    .ok_or_else(|| Error::invalid(format!("container {id} is not open")))?;
                let next = container.append_with_limits(slice, offset, &self.limits)?;
                Ok((Response::Offset { next }, Vec::new()))
            }
            Request::FinishContainer { id, audio_bytes } => {
                let mapped = map_optional_payload(audio_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let container = self
                    .containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .remove(&id)
                    .ok_or_else(|| Error::invalid(format!("container {id} is not open")))?;
                let mp4 = container.finish_with_limits(slice, &self.limits)?;
                media_reply(&mp4)
            }
            Request::CloseContainer { id } => {
                ensure_no_descriptors(&descriptors)?;
                self.containers
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .remove(&id);
                Ok((Response::Ok, Vec::new()))
            }
            Request::ReadAudio {
                bytes,
                native_rate,
                start,
                source_samples,
                samples,
                rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let transform = AudioTransform {
                    native_rate,
                    start,
                    source_samples,
                    samples,
                    rate,
                };
                let out_samples = elements_within::<f32>(
                    "a stereo audio track",
                    &[samples, codec::PCM_CHANNELS as usize],
                    self.limits.output_bytes,
                )?;
                let mut pcm = vec![0.0_f32; out_samples];
                read::read_audio_with_limits(slice, &transform, &mut pcm, &self.limits)?;
                f32_media_reply(&pcm)
            }
            Request::ReadVideo {
                bytes,
                frame_rate,
                resolution,
                frames,
                vae_frames,
                start_frame,
            } => {
                // Take the raw descriptor directly without `mmap`ping the entire container into
                // the child's bounded `RLIMIT_AS` address space: `decode_video` reads via `pread`.
                let file_fd = extract_optional_fd(bytes, descriptors)?
                    .ok_or_else(|| Error::invalid("reference video is empty"))?;
                let file = File::from(file_fd);
                let clip = VideoClip {
                    frame_rate,
                    resolution,
                    frames,
                    vae_frames,
                    start_frame,
                };
                let out_bytes = elements_within::<u8>(
                    "a video clip",
                    &[
                        frames as usize,
                        resolution.0 as usize,
                        resolution.1 as usize,
                        3,
                    ],
                    self.limits.output_bytes,
                )?;
                let mut pixels = vec![0_u8; out_bytes];
                read::read_video_with_limits(&file, &clip, &mut pixels, &self.limits)?;
                media_reply(&pixels)
            }
        }
    }
}

fn media_reply(bytes: &[u8]) -> Result<(Response, Vec<OwnedFd>)> {
    if bytes.is_empty() {
        return Ok((Response::Media { bytes: 0 }, Vec::new()));
    }
    let fd = seal_to_memfd(bytes)?;
    Ok((
        Response::Media {
            bytes: bytes.len() as u64,
        },
        vec![fd],
    ))
}

/// Streams little-endian `f32` samples directly into a sealed `memfd` in fixed-size stack chunks
/// to avoid allocating a full intermediate `Vec<u8>`.
fn f32_media_reply(samples: &[f32]) -> Result<(Response, Vec<OwnedFd>)> {
    if samples.is_empty() {
        return Ok((Response::Media { bytes: 0 }, Vec::new()));
    }
    let byte_len = samples
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| Error::invalid("audio reply byte count exceeds address space"))?;
    let fd = seal_from_writer(byte_len, |file| {
        const CHUNK_FLOATS: usize = STREAM_CHUNK_BYTES / size_of::<f32>();
        let mut scratch = [0_u8; STREAM_CHUNK_BYTES];
        for chunk in samples.chunks(CHUNK_FLOATS) {
            for (slot, &sample) in scratch
                .as_chunks_mut::<{ size_of::<f32>() }>()
                .0
                .iter_mut()
                .zip(chunk.iter())
            {
                *slot = sample.to_le_bytes();
            }
            file.write_all(&scratch[..std::mem::size_of_val(chunk)])?;
        }
        Ok(())
    })?;
    Ok((
        Response::Media {
            bytes: byte_len as u64,
        },
        vec![fd],
    ))
}

/// Limits this process's CPU time (`RLIMIT_CPU`'s soft limit, which counts the process's whole
/// life) to what it used so far plus `limit`, within the hard limit its parent set.
fn arm_cpu_limit(limit: Duration) -> io::Result<()> {
    // SAFETY: all-zero is a valid `rusage`, which `getrusage` fills.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a live, writable `rusage` for the call.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // Whole seconds used, rounded up, as the kernel compares them.
    let used = u64::try_from(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec)
        .unwrap_or(0)
        .saturating_add(1);
    let mut current = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `current` is a live, writable `rlimit` for the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_CPU, &mut current) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let armed = libc::rlimit {
        rlim_cur: used.saturating_add(limit.as_secs()).min(current.rlim_max),
        rlim_max: current.rlim_max,
    };
    // SAFETY: `armed` is a valid `rlimit` that raises no hard limit.
    if unsafe { libc::setrlimit(libc::RLIMIT_CPU, &armed) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn recv_request(
    connection: &mut Connection,
    stop: Option<BorrowedFd<'_>>,
) -> io::Result<Option<(Request, Vec<OwnedFd>)>> {
    loop {
        if let Some(frame) = connection.try_recv_with::<Request>()? {
            return Ok(Some(frame));
        }
        match stop {
            Some(interrupt) => {
                if connection.wait_or(interrupt, Duration::MAX)? {
                    return Ok(None);
                }
            }
            None => connection.wait(Duration::MAX)?,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subprocess::{ErrorKind, expect_media};
    use std::os::unix::net::UnixStream;

    #[test]
    fn subprocess_service_handles_ping_memfd_probe_and_errors() {
        let service = Service::new();
        assert_eq!(
            service.dispatch(Request::Ping, Vec::new()).0,
            Response::Pong
        );

        let wav = crate::stereo_wav(16_000, 100);
        let fd = seal_to_memfd(&wav).unwrap();
        let (reply, out_fds) = service.dispatch(
            Request::DecodedTrack {
                bytes: wav.len() as u64,
            },
            vec![fd],
        );
        assert!(out_fds.is_empty());
        assert_eq!(
            reply,
            Response::AudioTrack(probe::DecodedTrack {
                rate: 16_000,
                channels: 2,
                samples: 100,
            })
        );

        let (bad, _) = service.dispatch(
            Request::FinishContainer {
                id: 999,
                audio_bytes: 0,
            },
            Vec::new(),
        );
        assert!(matches!(
            bad,
            Response::Error {
                kind: ErrorKind::Invalid,
                ..
            }
        ));
    }

    #[test]
    fn service_serves_memfd_roundtrip_over_socketpair() {
        let (client_sock, server_sock) = UnixStream::pair().unwrap();
        let server_conn = Connection::new(server_sock).unwrap();
        let mut client_conn = Connection::new(client_sock).unwrap();

        let server_thread = std::thread::spawn(move || {
            Service::new().serve(server_conn, None).unwrap();
        });

        // Four samples kept at the track's own rate: interleaved stereo `f32`, the first pair
        // at half of full scale.
        let wav = crate::stereo_wav(16_000, 100);
        let input_fd = seal_to_memfd(&wav).unwrap();
        client_conn
            .send_with(
                &Request::ReadAudio {
                    bytes: wav.len() as u64,
                    native_rate: 16_000,
                    start: 0,
                    source_samples: 4,
                    samples: 4,
                    rate: 16_000,
                },
                &[input_fd.as_fd()],
            )
            .unwrap();
        client_conn.flush().unwrap();

        let (response, out_fds) = client_conn.recv_next_with::<Response>().unwrap();
        let mapped = expect_media((response, out_fds)).unwrap();
        assert_eq!(mapped.bytes().len(), 4 * 2 * size_of::<f32>());
        let first: Vec<f32> = mapped.bytes()[..8]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(first, [-0.5, 0.5]);

        client_conn.shutdown();
        server_thread.join().unwrap();
    }
}
