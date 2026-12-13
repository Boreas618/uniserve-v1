//! MP4 assembly from independently encoded units and one audio track.
//!
//! A request's MP4 is assembled without decoding: the video stream is
//! templated from the first unit's stream, the audio stream from a one-video-
//! frame silence track, and every unit's packets are remuxed at the decode
//! time the caller assigns. The caller orders the units and owns their
//! offsets; these types hold the codec work and the assembly's state only.

use crate::codec;
#[cfg(feature = "ffmpeg")]
use crate::ffi::{self, ShimBuffer};
#[cfg(feature = "ffmpeg")]
use crate::limits::{CallDeadline, ChildLimits};
#[cfg(not(feature = "ffmpeg"))]
use crate::subprocess::{ContainerLease, shared_client};
use crate::{Error, Result};

/// Validates muxer video and audio rates and returns the one-frame silence sample count.
fn validate_mux_rates(frame_rate: u32, audio_rate: u32) -> Result<usize> {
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
    Ok(samples)
}

/// An MP4 being assembled from encoded units and one audio track.
///
/// The container's video stream is templated from the first unit and its
/// audio stream from a one-frame silent AAC encoding, because both streams
/// must exist before the MP4 header is written. [`Mp4Muxer::append`] shifts
/// one unit's packets by the offset it is given and returns where the unit
/// ends, the offset of the unit that follows.
///
/// Without the `ffmpeg` feature, each [`Mp4Muxer`] leases a pooled `hlse-media` child from
/// [`crate::subprocess::SupervisedClient`] (counted against `ChildLimits::max_processes`): a slow
/// or crashing muxer never blocks or invalidates concurrent requests, and dropping a failed muxer
/// releases its pool slot cleanly without spawning a child.
pub struct Mp4Muxer {
    #[cfg(feature = "ffmpeg")]
    muxer: ffi::OpenMuxer,
    #[cfg(not(feature = "ffmpeg"))]
    lease: Option<ContainerLease>,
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
            let limits = ChildLimits::for_host();
            let deadline = CallDeadline::after(limits.call_deadline);
            Self::open_with_limits(first_unit, frame_rate, audio_rate, &limits, deadline)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            validate_mux_rates(frame_rate, audio_rate)?;
            let mut lease = shared_client().checkout_container()?;
            let result = lease
                .client_mut()?
                .open_container(first_unit, frame_rate, audio_rate);
            match result {
                Ok(()) => Ok(Self {
                    lease: Some(lease),
                    active: true,
                }),
                Err(error) => {
                    if lease.is_client_healthy() {
                        lease.mark_healthy();
                    }
                    Err(error)
                }
            }
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn open_with_limits(
        first_unit: &[u8],
        frame_rate: u32,
        audio_rate: u32,
        limits: &ChildLimits,
        deadline: CallDeadline,
    ) -> Result<Self> {
        let samples = validate_mux_rates(frame_rate, audio_rate)?;
        let silence = vec![0i16; samples * codec::PCM_CHANNELS as usize];
        let audio_template =
            codec::encode_audio_track_shim(&silence, samples, audio_rate, limits, deadline)?;
        let muxer = ffi::OpenMuxer::open(first_unit, audio_template.as_slice(), limits, deadline)?;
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
            let deadline = CallDeadline::after(ChildLimits::for_host().call_deadline);
            self.append_with_deadline(unit, offset, deadline)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            let Some(lease) = self.lease.as_mut() else {
                return Err(Error::Codec(
                    "media muxer child process is no longer available".to_owned(),
                ));
            };
            let result = lease.client_mut()?.append_container(unit, offset);
            if result.is_err() && !lease.is_client_healthy() {
                // Transport failed and the child was ended; release the pool slot immediately.
                self.active = false;
                self.lease = None;
            }
            result
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn append_with_deadline(
        &mut self,
        unit: &[u8],
        offset: i64,
        deadline: CallDeadline,
    ) -> Result<i64> {
        self.muxer.append(unit, offset, deadline)
    }

    /// Muxes the encoded audio track and closes the container.
    ///
    /// Returns the complete MP4.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Invalid`] when the track has no audio or the container
    /// came out empty; [`crate::Error::Codec`] when demuxing or muxing fails.
    pub fn finish(self, audio: &[u8]) -> Result<Vec<u8>> {
        #[cfg(feature = "ffmpeg")]
        {
            let deadline = CallDeadline::after(ChildLimits::for_host().call_deadline);
            self.finish_shim(audio, deadline).map(ShimBuffer::into_vec)
        }
        #[cfg(not(feature = "ffmpeg"))]
        {
            use proto::media::ArtifactMedia as _;
            let mut this = self;
            this.active = false;
            let Some(mut lease) = this.lease.take() else {
                return Err(Error::Codec(
                    "media muxer child process is no longer available".to_owned(),
                ));
            };
            let result = lease.client_mut()?.finish_container(audio);
            if lease.is_client_healthy() {
                lease.mark_healthy();
            }
            let mapped = result?;
            let bytes = mapped.bytes().to_vec();
            if bytes.is_empty() {
                return Err(Error::invalid("media mux produced an empty container"));
            }
            Ok(bytes)
        }
    }

    #[cfg(feature = "ffmpeg")]
    pub(crate) fn finish_shim(
        self,
        audio: &[u8],
        deadline: CallDeadline,
    ) -> Result<ShimBuffer<u8>> {
        let buffer = self.muxer.finish(audio, deadline)?;
        if buffer.as_slice().is_empty() {
            return Err(Error::invalid("media mux produced an empty container"));
        }
        Ok(buffer)
    }
}

#[cfg(not(feature = "ffmpeg"))]
impl Drop for Mp4Muxer {
    fn drop(&mut self) {
        if let Some(mut lease) = self.lease.take()
            && self.active
            && lease.is_client_healthy()
        {
            self.active = false;
            if let Ok(client) = lease.client_mut()
                && client.is_alive()
                && client.close_container().is_ok()
                && client.is_healthy()
            {
                lease.mark_healthy();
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
