//! Subprocess IPC protocol for running FFmpeg codecs, probing, and MP4 muxing inside a
//! dedicated `uniserve-media` child process (`specs/core.md` §2.3, §8 C6).

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::Path;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};

use crate::codec::{self, Rgb24Frames};
use crate::probe;
use crate::runner::MediaRunner;
use crate::{Error, Result};

/// One codec/probe/mux request sent over stdin to `uniserve-media`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    Ping,
    RequireCodecs,
    ProbeImage {
        data_base64: String,
    },
    ProbeContainer {
        data_base64: String,
        formats: Vec<String>,
        timeout_ms: u64,
    },
    EncodeVideoUnit {
        rgb_base64: String,
        frames: usize,
        width: u32,
        height: u32,
        frame_rate: u32,
    },
    EncodeAudioTrack {
        pcm_le_base64: String,
        samples: usize,
        rate: u32,
    },
    OpenMux {
        request: u64,
        width: u32,
        height: u32,
        frame_rate: u32,
        audio_rate: u32,
        unit_frames: Vec<u32>,
    },
    AppendUnits {
        request: u64,
        units_base64: Vec<String>,
    },
    SetAudio {
        request: u64,
        audio_base64: String,
    },
    FinishMux {
        request: u64,
    },
    CloseMux {
        request: u64,
    },
}

/// One response written over stdout by `uniserve-media`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response {
    Pong,
    Ok,
    ImageFacts {
        format: String,
        width: u32,
        height: u32,
    },
    Container {
        format_name: String,
        video_width: Option<u32>,
        video_height: Option<u32>,
        video_frames: Option<u64>,
        audio_rate: Option<u32>,
        audio_channels: Option<u32>,
    },
    Bytes {
        data_base64: String,
    },
    Error {
        message: String,
    },
}

/// Stateful dispatcher executing [`Request`]s inside the `uniserve-media` child process.
#[derive(Default)]
pub struct Service {
    runner: MediaRunner,
}

impl Service {
    /// Creates a new media subprocess service with no open mux sessions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Dispatches one request against the embedded [`MediaRunner`].
    pub fn dispatch(&self, request: Request) -> Response {
        match self.dispatch_inner(request) {
            Ok(response) => response,
            Err(error) => Response::Error {
                message: error.to_string(),
            },
        }
    }

    fn dispatch_inner(&self, request: Request) -> Result<Response> {
        match request {
            Request::Ping => Ok(Response::Pong),
            Request::RequireCodecs => {
                self.runner.require_codecs()?;
                Ok(Response::Ok)
            }
            Request::ProbeImage { data_base64 } => {
                let bytes = decode_b64(&data_base64)?;
                let facts = probe::probe_image(&bytes)?;
                Ok(Response::ImageFacts {
                    format: format!("{:?}", facts.format),
                    width: facts.width,
                    height: facts.height,
                })
            }
            Request::ProbeContainer {
                data_base64,
                formats,
                timeout_ms,
            } => {
                let bytes = decode_b64(&data_base64)?;
                let refs: Vec<&str> = formats.iter().map(String::as_str).collect();
                let container =
                    probe::probe_container(&bytes, &refs, Duration::from_millis(timeout_ms))?;
                Ok(Response::Container {
                    format_name: container.format_name,
                    video_width: container.video.as_ref().map(|v| v.width),
                    video_height: container.video.as_ref().map(|v| v.height),
                    video_frames: container.video.as_ref().map(|v| v.frames),
                    audio_rate: container.audio.as_ref().map(|a| a.rate),
                    audio_channels: container.audio.as_ref().map(|a| a.channels),
                })
            }
            Request::EncodeVideoUnit {
                rgb_base64,
                frames: _,
                width,
                height,
                frame_rate,
            } => {
                let rgb = decode_b64(&rgb_base64)?;
                let unit = codec::encode_video_unit(
                    Rgb24Frames {
                        pixels: &rgb,
                        width,
                        height,
                    },
                    frame_rate,
                )?;
                Ok(Response::Bytes {
                    data_base64: STANDARD.encode(&unit),
                })
            }
            Request::EncodeAudioTrack {
                pcm_le_base64,
                samples,
                rate,
            } => {
                let raw = decode_b64(&pcm_le_base64)?;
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
                Ok(Response::Bytes {
                    data_base64: STANDARD.encode(&track),
                })
            }
            Request::OpenMux {
                request,
                width,
                height,
                frame_rate,
                audio_rate,
                unit_frames,
            } => {
                self.runner.open_mux(
                    request,
                    width,
                    height,
                    frame_rate,
                    audio_rate,
                    &unit_frames,
                )?;
                Ok(Response::Ok)
            }
            Request::AppendUnits {
                request,
                units_base64,
            } => {
                let units = units_base64
                    .iter()
                    .map(|encoded| decode_b64(encoded))
                    .collect::<Result<Vec<_>>>()?;
                self.runner.append_units(request, &units)?;
                Ok(Response::Ok)
            }
            Request::SetAudio {
                request,
                audio_base64,
            } => {
                let audio = decode_b64(&audio_base64)?;
                self.runner.set_audio(request, audio)?;
                Ok(Response::Ok)
            }
            Request::FinishMux { request } => {
                let mp4 = self.runner.finish_mux(request)?;
                Ok(Response::Bytes {
                    data_base64: STANDARD.encode(&mp4),
                })
            }
            Request::CloseMux { request } => {
                self.runner.close_mux(request);
                Ok(Response::Ok)
            }
        }
    }
}

fn decode_b64(text: &str) -> Result<Vec<u8>> {
    STANDARD
        .decode(text)
        .map_err(|error| Error::invalid(format!("invalid base64 payload: {error}")))
}

/// Synchronous handle to a spawned `uniserve-media` child process.
pub struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Client {
    /// Spawns `executable` (`uniserve-media`) with stdin/stdout JSON-line pipes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] if the child process cannot be started.
    pub fn spawn(executable: &Path) -> Result<Self> {
        let mut child = Command::new(executable)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| Error::Codec(format!("spawning {}: {error}", executable.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Codec("media child stdin unavailable".to_owned()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Codec("media child stdout unavailable".to_owned()))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    /// Sends one [`Request`] and waits for its [`Response`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Codec`] on IPC failure or premature EOF.
    pub fn call(&mut self, request: &Request) -> Result<Response> {
        let mut line = serde_json::to_string(request)
            .map_err(|error| Error::Codec(format!("encoding request: {error}")))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
            .map_err(|error| Error::Codec(format!("writing request: {error}")))?;

        let mut reply = String::new();
        let read = self
            .stdout
            .read_line(&mut reply)
            .map_err(|error| Error::Codec(format!("reading response: {error}")))?;
        if read == 0 {
            return Err(Error::Codec(
                "media child closed stdout before responding".to_owned(),
            ));
        }
        serde_json::from_str(&reply)
            .map_err(|error| Error::Codec(format!("decoding response: {error}")))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 1x1 RGB PNG bytes for deterministic image probe round-trip.
    fn one_by_one_png() -> Vec<u8> {
        let mut out = Vec::new();
        let img = image::RgbImage::from_pixel(1, 1, image::Rgb([12, 34, 56]));
        img.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png)
            .unwrap();
        out
    }

    #[test]
    fn subprocess_service_handles_ping_probe_and_errors() {
        let service = Service::new();
        assert_eq!(service.dispatch(Request::Ping), Response::Pong);

        let png = one_by_one_png();
        assert_eq!(
            service.dispatch(Request::ProbeImage {
                data_base64: STANDARD.encode(&png),
            }),
            Response::ImageFacts {
                format: "Png".to_owned(),
                width: 1,
                height: 1,
            }
        );

        let bad = service.dispatch(Request::FinishMux { request: 999 });
        assert!(matches!(bad, Response::Error { .. }));
    }
}
