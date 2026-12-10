//! MP4 assembly from independently encoded units and one audio track.
//!
//! A request's MP4 is assembled without decoding: the video stream is
//! templated from the first unit's stream, the audio stream from a one-video-
//! frame silence track, and every unit's packets are remuxed at the decode
//! time the caller assigns. The caller orders the units and owns their
//! offsets; these types hold the codec work and the assembly's state only.

use crate::codec;
#[cfg(feature = "ffmpeg")]
use crate::ffi;
#[cfg(feature = "ffmpeg")]
use crate::limits::ChildLimits;
#[cfg(not(feature = "ffmpeg"))]
use crate::subprocess::{Client, shared_client};
use crate::{Error, Result};

/// Fixed per-child container slot ID used when each [`Mp4Muxer`] owns its own dedicated
/// `hlse-media` child process.
#[cfg(not(feature = "ffmpeg"))]
const CONTAINER_SLOT_ID: u64 = 1;

/// An MP4 being assembled from encoded units and one audio track.
///
/// The container's video stream is templated from the first unit and its
/// audio stream from a one-frame silent AAC encoding, because both streams
/// must exist before the MP4 header is written. [`Mp4Muxer::append`] shifts
/// one unit's packets by the offset it is given and returns where the unit
/// ends, the offset of the unit that follows.
///
/// Without the `ffmpeg` feature, each [`Mp4Muxer`] owns its own isolated `hlse-media` child
/// handle rather than multiplexing onto a shared global session child: a slow or crashing muxer
/// never blocks or invalidates concurrent requests, and dropping a failed muxer never spawns a
/// fresh child just to send `CloseContainer`.
pub struct Mp4Muxer {
    #[cfg(feature = "ffmpeg")]
    muxer: ffi::OpenMuxer,
    #[cfg(not(feature = "ffmpeg"))]
    client: Option<Client>,
    #[cfg(not(feature = "ffmpeg"))]
    active: bool,
}

impl Mp4Muxer {
    /// Opens an empty container whose streams match the request's codecs.
    ///
    /// The audio template encodes one video frame's duration of silence.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when `first_unit` has no video stream, the frame
    /// rate is not positive, or the audio rate is not positive;
    /// [`crate::Error::Codec`] when the muxer fails.
    pub fn open(first_unit: &[u8], frame_rate: u32, audio_rate: u32) -> Result<Self> {
        #[cfg(feature = "ffmpeg")]
        {
            Self::open_with_limits(first_unit, frame_rate, audio_rate, &ChildLimits::for_host())
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            if frame_rate < 1 || audio_rate < 1 {
                return Err(Error::invalid(
                    "media mux dimensions and rates must be positive",
                ));
            }
            // The template's duration is one video frame, rounded half to even.
            let samples = codec::audio_samples(1, frame_rate, audio_rate);
            if samples < 1 {
                return Err(Error::invalid(
                    "audio track length and rate must be positive",
                ));
            }
            let mut client = shared_client().take_container_client()?;
            match client.open_container_transport(
                CONTAINER_SLOT_ID,
                first_unit,
                frame_rate,
                audio_rate,
            ) {
                Ok(Ok(())) => Ok(Self {
                    client: Some(client),
                    active: true,
                }),
                Ok(Err(domain_error)) => {
                    shared_client().return_container_client(client);
                    Err(domain_error)
                }
                Err(transport_error) => Err(transport_error),
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn open_with_limits(
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
        limits: &ChildLimits,
    ) -> Result<Self> {
        if frame_rate < 1 || audio_rate < 1 {
            return Err(Error::invalid(
                "media mux dimensions and rates must be positive",
            ));
        }
        let samples = codec::audio_samples(1, frame_rate, audio_rate);
        if samples < 1 {
            return Err(Error::invalid(
                "audio track length and rate must be positive",
            ));
        }
        let silence = vec![0i16; samples * codec::PCM_CHANNELS as usize];
        let audio_template =
            codec::encode_audio_track_with_limits(&silence, samples, audio_rate, limits)?;
        let muxer = ffi::OpenMuxer::open(first_unit, &audio_template, limits)?;
        Ok(Self { muxer })
    }

    /// Muxes one unit's packets at decode-time `offset`.
    ///
    /// Returns the decode time after the unit's last packet: its largest
    /// `dts + duration` (a zero duration counts one tick).
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when `unit` has no video stream;
    /// [`crate::Error::Codec`] when demuxing or muxing fails.
    pub fn append(&mut self, unit: &[u8], offset: i64) -> Result<i64> {
        #[cfg(feature = "ffmpeg")]
        {
            self.append_with_limits(unit, offset, &ChildLimits::for_host())
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let Some(client) = self.client.as_mut() else {
                return Err(Error::Codec(
                    "media muxer child process is no longer available".to_owned(),
                ));
            };
            match client.append_container_transport(CONTAINER_SLOT_ID, unit, offset) {
                Ok(domain_result) => domain_result,
                Err(transport_error) => {
                    // Transport failed and `client` was ended; drop it now so Drop never spawns.
                    self.active = false;
                    self.client = None;
                    Err(transport_error)
                }
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn append_with_limits(
        &mut self,
        unit: &[u8],
        offset: i64,
        limits: &ChildLimits,
    ) -> Result<i64> {
        self.muxer.append(unit, offset, limits)
    }

    /// Muxes the encoded audio track and closes the container.
    ///
    /// Returns the complete MP4.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the track has no audio or the container
    /// came out empty; [`crate::Error::Codec`] when demuxing or muxing fails.
    pub fn finish(mut self, audio: &[u8]) -> Result<Vec<u8>> {
        #[cfg(feature = "ffmpeg")]
        {
            let _ = &mut self;
            self.finish_with_limits(audio, &ChildLimits::for_host())
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            use proto::media::ArtifactMedia as _;
            self.active = false;
            let Some(mut client) = self.client.take() else {
                return Err(Error::Codec(
                    "media muxer child process is no longer available".to_owned(),
                ));
            };
            match client.finish_container_transport(CONTAINER_SLOT_ID, audio) {
                Ok(Ok(mapped)) => {
                    let bytes = mapped.bytes().to_vec();
                    shared_client().return_container_client(client);
                    if bytes.is_empty() {
                        return Err(Error::invalid("media mux produced an empty container"));
                    }
                    Ok(bytes)
                }
                Ok(Err(domain_error)) => {
                    shared_client().return_container_client(client);
                    Err(domain_error)
                }
                Err(transport_error) => Err(transport_error),
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn finish_with_limits(self, audio: &[u8], limits: &ChildLimits) -> Result<Vec<u8>> {
        let bytes = self.muxer.finish(audio, limits)?;
        if bytes.is_empty() {
            return Err(Error::invalid("media mux produced an empty container"));
        }
        Ok(bytes)
    }
}

#[cfg(not(feature = "ffmpeg"))]
impl Drop for Mp4Muxer {
    fn drop(&mut self) {
        if let Some(mut client) = self.client.take()
            && self.active
            && client.is_alive()
        {
            self.active = false;
            if client.close_container(CONTAINER_SLOT_ID).is_ok() {
                shared_client().return_container_client(client);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Mp4Muxer;
    use crate::Error;

    #[test]
    fn a_container_needs_positive_rates() {
        assert!(matches!(
            Mp4Muxer::open(&[], 0, 24_000),
            Err(Error::Invalid(_))
        ));
        assert!(matches!(Mp4Muxer::open(&[], 24, 0), Err(Error::Invalid(_))));
        // `audio_rate / frame_rate` rounding to 0 samples is also rejected.
        assert!(matches!(Mp4Muxer::open(&[], 2, 1), Err(Error::Invalid(_))));
    }
}
