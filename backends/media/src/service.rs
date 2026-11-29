//! Child-side request dispatcher (`Service`) running inside the `evoserve-media` subprocess.

use std::collections::BTreeMap;
use std::fs::File;
use std::io;
use std::os::fd::{AsFd as _, BorrowedFd, OwnedFd};
use std::sync::Mutex;
use std::time::Duration;

use proto::MappedMedia;
use proto::media::ArtifactMedia as _;
use service::Connection;

use crate::codec;
use crate::limits::{CALL_DEADLINE, elements};
use crate::mux::Container;
use crate::probe;
use crate::read;
use crate::runner::MediaRunner;
use crate::subprocess::{
    Request, Response, ensure_no_descriptors, error_response, map_optional_payload, seal_to_memfd,
};
use crate::types::{AudioTransform, Rgb24Frames, VideoClip};
use crate::{Error, Result};

/// Stateful dispatcher executing [`Request`]s inside the long-lived `evoserve-media` process.
#[derive(Default)]
pub struct Service {
    runner: MediaRunner,
    containers: Mutex<BTreeMap<u64, Container>>,
    /// The CPU time each request may use, armed before it runs; `None` arms nothing.
    cpu_per_call: Option<Duration>,
}

impl Service {
    /// Creates a new media subprocess service with no open mux sessions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Before each request, limits this process's CPU time (`RLIMIT_CPU`) to what earlier
    /// requests used plus `limit`, so one request that runs away is killed by the kernel
    /// (`SIGXCPU`) however its deadline fares. For the process the service owns: the
    /// `evoserve-media` binary arms [`CALL_CPU`].
    #[must_use]
    pub fn cpu_per_call(mut self, limit: Duration) -> Self {
        self.cpu_per_call = Some(limit);
        self
    }

    /// Dispatches one request and its attached `SCM_RIGHTS` `memfd` descriptors against the
    /// embedded [`MediaRunner`], returning the response envelope and any output `memfd` descriptors.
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
                self.runner.require_codecs()?;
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
                let timeout = Duration::from_millis(timeout_ms).min(CALL_DEADLINE);
                let container = probe::probe_container(slice, &refs, timeout)?;
                Ok((Response::Container(container), Vec::new()))
            }
            Request::DecodedTrack { bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let track = probe::decoded_track(slice)?;
                Ok((Response::AudioTrack(track), Vec::new()))
            }
            Request::EncodeVideoUnit {
                bytes,
                frames: _,
                width,
                height,
                frame_rate,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let pixels = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let unit = codec::encode_video_unit(
                    Rgb24Frames {
                        pixels,
                        width,
                        height,
                    },
                    frame_rate,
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
                if !raw.len().is_multiple_of(2) {
                    return Err(Error::invalid("PCM byte length must be even"));
                }
                let pcm: Vec<i16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i16::from_le_bytes(pair))
                    .collect();
                let track = self.runner.encode_audio(&pcm, samples, rate)?;
                media_reply(&track)
            }
            Request::OpenMux {
                request,
                width,
                height,
                frame_rate,
                audio_rate,
                unit_frames,
            } => {
                ensure_no_descriptors(&descriptors)?;
                self.runner.open_mux(
                    request,
                    width,
                    height,
                    frame_rate,
                    audio_rate,
                    &unit_frames,
                )?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::AppendUnits {
                request,
                unit_bytes,
            } => {
                let mut fds = descriptors.into_iter();
                let mut units = Vec::with_capacity(unit_bytes.len());
                for len in unit_bytes {
                    if len == 0 {
                        units.push(Vec::new());
                    } else {
                        let fd = fds.next().ok_or_else(|| {
                            Error::invalid(format!(
                                "missing memfd descriptor for {len}-byte encoded unit"
                            ))
                        })?;
                        let mapped = MappedMedia::map(fd, len).map_err(|error| {
                            Error::invalid(format!("mapping unit memfd: {error}"))
                        })?;
                        units.push(mapped.bytes().to_vec());
                    }
                }
                if fds.next().is_some() {
                    return Err(Error::invalid(
                        "extra descriptors attached to append_units request",
                    ));
                }
                self.runner.append_units(request, &units)?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::SetAudio { request, bytes } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let audio = mapped
                    .as_ref()
                    .map_or_else(Vec::new, |media| media.bytes().to_vec());
                self.runner.set_audio(request, audio)?;
                Ok((Response::Ok, Vec::new()))
            }
            Request::FinishMux { request } => {
                ensure_no_descriptors(&descriptors)?;
                let mp4 = self.runner.finish_mux(request)?;
                media_reply(&mp4)
            }
            Request::CloseMux { request } => {
                ensure_no_descriptors(&descriptors)?;
                self.runner.close_mux(request);
                Ok((Response::Ok, Vec::new()))
            }
            Request::OpenContainer {
                id,
                first_unit_bytes,
                frame_rate,
                audio_rate,
            } => {
                let mapped = map_optional_payload(first_unit_bytes, descriptors)?;
                let slice = mapped.as_ref().map_or(&[][..], |media| media.bytes());
                let container = Container::open(slice, frame_rate, audio_rate)?;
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
                let next = container.append(slice, offset)?;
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
                let mp4 = container.finish(slice)?;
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
                let out_samples = elements::<f32>("a stereo audio track", &[samples, 2])?;
                let mut pcm = vec![0.0_f32; out_samples];
                read::read_audio(slice, &transform, &mut pcm)?;
                let mut raw = Vec::with_capacity(pcm.len() * size_of::<f32>());
                for sample in pcm {
                    raw.extend_from_slice(&sample.to_le_bytes());
                }
                media_reply(&raw)
            }
            Request::ReadVideo {
                bytes,
                frame_rate,
                resolution,
                frames,
                vae_frames,
                start_frame,
            } => {
                let mapped = map_optional_payload(bytes, descriptors)?;
                let mapped = mapped.ok_or_else(|| Error::invalid("reference video is empty"))?;
                let file_fd = mapped
                    .descriptor()
                    .ok_or_else(|| Error::invalid("mapped video missing descriptor"))?
                    .try_clone_to_owned()
                    .map_err(|error| Error::io("cloning video memfd", error))?;
                let file = File::from(file_fd);
                let clip = VideoClip {
                    frame_rate,
                    resolution,
                    frames,
                    vae_frames,
                    start_frame,
                };
                let out_bytes = elements::<u8>(
                    "a video clip",
                    &[
                        frames as usize,
                        resolution.0 as usize,
                        resolution.1 as usize,
                        3,
                    ],
                )?;
                let mut pixels = vec![0_u8; out_bytes];
                read::read_video(&file, &clip, &mut pixels)?;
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

    /// A stereo 16-bit PCM WAV of `samples` samples at `rate`: the left channel's first sample
    /// is -16384 and the right's 16384, half of full scale.
    fn stereo_wav(rate: u32, samples: usize) -> Vec<u8> {
        // Two channels of two bytes: four bytes per sample.
        let data_bytes = u32::try_from(samples * 4).unwrap();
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

    #[test]
    fn subprocess_service_handles_ping_memfd_probe_and_errors() {
        let service = Service::new();
        assert_eq!(
            service.dispatch(Request::Ping, Vec::new()).0,
            Response::Pong
        );

        let wav = stereo_wav(16_000, 100);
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

        let (bad, _) = service.dispatch(Request::FinishMux { request: 999 }, Vec::new());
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
        let wav = stereo_wav(16_000, 100);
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
