//! The runner side of media work: what the main process's worker calls.
//!
//! The worker runs every method of [`MediaRunner`] on its blocking thread
//! pool: media work touches no stream and
//! schedules no job on a device. The worker owns the copies around it: it
//! stages device frames and decoded audio in host storage, hands the host
//! bytes here, and copies what the readers produce to the device products on
//! its own stream. The crate therefore knows nothing about workers, jobs,
//! leases or completion reports.
//!
//! One request's mux calls are serialized by the caller, as they are today:
//! the engine hands a request's units, audio and finalization to one muxer
//! rank one call at a time. Sessions of different requests proceed
//! concurrently.

#[cfg(feature = "ffmpeg")]
use std::collections::BTreeMap;
#[cfg(not(feature = "ffmpeg"))]
use std::path::PathBuf;
#[cfg(feature = "ffmpeg")]
use std::sync::{Arc, Mutex};

#[cfg(not(feature = "ffmpeg"))]
use proto::media::ArtifactMedia as _;

use crate::Result;
use crate::codec::{self, Rgb24Frames};
#[cfg(feature = "ffmpeg")]
use crate::mux::MuxSession;
use crate::read::{ConditionProducts, ConditionRead, DecodedVideo};
#[cfg(not(feature = "ffmpeg"))]
use crate::subprocess::SupervisedClient;

/// The main process's media runner: encoders, muxers and readers.
///
/// When built with the `ffmpeg` feature (inside `evoserve-media`), it holds the
/// request MP4 assemblies in-process against the linked FFmpeg libraries. Without
/// the `ffmpeg` feature, it delegates FFmpeg codec and mux calls to a resident
/// supervised `evoserve-media` subprocess over `service::Connection` + `memfd`.
/// Every method blocks for its work's duration and is safe to call from several
/// blocking-pool threads at once; calls for one request are the caller's to
/// serialize.
#[derive(Default)]
pub struct MediaRunner {
    #[cfg(feature = "ffmpeg")]
    sessions: Mutex<BTreeMap<u64, Arc<Mutex<MuxSession>>>>,
    #[cfg(not(feature = "ffmpeg"))]
    client: SupervisedClient,
}

impl MediaRunner {
    /// A runner with no assembly open.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a runner backed by an explicit `evoserve-media` executable path.
    #[cfg(not(feature = "ffmpeg"))]
    pub fn with_executable(executable: impl Into<PathBuf>) -> Self {
        Self {
            client: SupervisedClient::with_executable(executable),
        }
    }

    /// Verifies that the FFmpeg runtime provides and opens the serving
    /// encoders.
    ///
    /// # Errors
    ///
    /// The errors of [`codec::require_codecs`].
    pub fn require_codecs(&self) -> Result<()> {
        #[cfg(feature = "ffmpeg")]
        {
            codec::require_codecs()
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            self.client.require_codecs()
        }
    }

    /// Encodes one media unit into its framed row.
    ///
    /// The unit's MP4 is written behind its native-endian `u64` length into
    /// `row`; the framed length is returned and the rest of the row is left
    /// untouched, so only that prefix is published.
    ///
    /// # Errors
    ///
    /// The errors of [`codec::encode_video_unit`] and [`codec::frame_unit`].
    pub fn encode_unit(
        &self,
        frames: Rgb24Frames<'_>,
        frame_rate: u32,
        row: &mut [u8],
    ) -> Result<usize> {
        #[cfg(feature = "ffmpeg")]
        {
            let unit = codec::encode_video_unit(frames, frame_rate)?;
            codec::frame_unit(&unit, row)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let unit = self.client.encode_video_unit(frames, frame_rate)?;
            codec::frame_unit(unit.bytes(), row)
        }
    }

    /// Encodes one request's `[samples, 2]` int16 soundtrack into an AAC MP4.
    ///
    /// # Errors
    ///
    /// The errors of [`codec::encode_audio_track`].
    pub fn encode_audio(&self, pcm: &[i16], samples: usize, rate: u32) -> Result<Vec<u8>> {
        #[cfg(feature = "ffmpeg")]
        {
            codec::encode_audio_track(pcm, samples, rate)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let track = self.client.encode_audio_track(pcm, samples, rate)?;
            Ok(track.bytes().to_vec())
        }
    }

    /// Opens the MP4 assembly of `request`.
    ///
    /// `unit_frames` is the frame count of each unit in request order; it fixes
    /// the timeline the units cover and the soundtrack's sample count.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the request already has assembly, the
    /// dimensions or rates are not positive, or the units cover no frames.
    pub fn open_mux(
        &self,
        request: u64,
        width: u32,
        height: u32,
        frame_rate: u32,
        audio_rate: u32,
        unit_frames: &[u32],
    ) -> Result<()> {
        #[cfg(feature = "ffmpeg")]
        {
            let session = MuxSession::open(width, height, frame_rate, audio_rate, unit_frames)?;
            let mut sessions = self.lock_sessions();
            if sessions.contains_key(&request) {
                return Err(crate::Error::invalid(format!(
                    "request {request} already has a media assembly"
                )));
            }
            sessions.insert(request, Arc::new(Mutex::new(session)));
            Ok(())
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            self.client
                .open_mux(request, width, height, frame_rate, audio_rate, unit_frames)
        }
    }

    /// Appends encoded units to `request`'s assembly, in request order.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the request has no assembly or the units
    /// exceed it; the muxer's own errors otherwise.
    pub fn append_units(&self, request: u64, units: &[Vec<u8>]) -> Result<()> {
        #[cfg(feature = "ffmpeg")]
        {
            let session = self.session(request)?;
            let mut session = session.lock().unwrap_or_else(|error| error.into_inner());
            session.append(units)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let slices: Vec<&[u8]> = units.iter().map(Vec::as_slice).collect();
            self.client.append_unit_bytes(request, &slices)
        }
    }

    /// Keeps `request`'s encoded audio track until finalization.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the request has no assembly or already has
    /// its audio.
    pub fn set_audio(&self, request: u64, audio: Vec<u8>) -> Result<()> {
        #[cfg(feature = "ffmpeg")]
        {
            let session = self.session(request)?;
            let mut session = session.lock().unwrap_or_else(|error| error.into_inner());
            session.set_audio(audio)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            self.client.set_audio_bytes(request, &audio)
        }
    }

    /// Finalizes `request`'s MP4 and forgets its assembly.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the request has no assembly, a unit or the
    /// audio is missing; the muxer's own errors otherwise.
    pub fn finish_mux(&self, request: u64) -> Result<Vec<u8>> {
        #[cfg(feature = "ffmpeg")]
        {
            let mut sessions = self.lock_sessions();
            let session = sessions.remove(&request).ok_or_else(|| {
                crate::Error::invalid(format!("request {request} has no media assembly"))
            })?;
            let mut session = session.lock().unwrap_or_else(|error| error.into_inner());
            session.finish()
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let mp4 = self.client.finish_mux(request)?;
            Ok(mp4.bytes().to_vec())
        }
    }

    /// Discards `request`'s unfinished assembly.
    pub fn close_mux(&self, request: u64) {
        #[cfg(feature = "ffmpeg")]
        {
            let mut sessions = self.lock_sessions();
            if let Some(session) = sessions.remove(&request) {
                let mut session = session.lock().unwrap_or_else(|error| error.into_inner());
                session.close();
            }
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let _ = self.client.close_mux(request);
        }
    }

    /// Decodes a request's conditions into its products.
    ///
    /// Returns each reference video's decoded frames, in request order, for
    /// the vision packer; see [`crate::read::read_conditions`].
    ///
    /// # Errors
    ///
    /// The errors of [`crate::read::read_conditions`].
    pub fn read_conditions(
        &self,
        conditions: &[ConditionRead<'_>],
        products: &mut ConditionProducts<'_>,
    ) -> Result<Vec<Option<DecodedVideo>>> {
        crate::read::read_conditions(conditions, products)
    }

    /// The assembly of `request`, shared so that its own calls serialize while
    /// other requests proceed.
    #[cfg(feature = "ffmpeg")]
    fn session(&self, request: u64) -> Result<Arc<Mutex<MuxSession>>> {
        self.lock_sessions().get(&request).cloned().ok_or_else(|| {
            crate::Error::invalid(format!("request {request} has no media assembly"))
        })
    }

    /// The session map, surviving a panic of a previous holder: the map holds
    /// no invariant that a panic can break.
    #[cfg(feature = "ffmpeg")]
    fn lock_sessions(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Arc<Mutex<MuxSession>>>> {
        self.sessions
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}
