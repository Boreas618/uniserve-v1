//! A video job's retained artifact streamed as a response body, one chunk at a time, so that an
//! exec can take it over between two chunks.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use bytes::Bytes;
use proto::handoff;
use proto::handoff::stream::Application;

use crate::api::body::{Session, Step};

/// A video job's retained artifact streamed as a response body, one chunk of
/// bytes per step so that an exec can stop it between two chunks.
pub(crate) struct VideoContentRun<M: AsRef<[u8]> + Send + Sync + 'static> {
    /// The job whose retained media the body streams.
    job_id: String,
    /// The artifact's content type.
    content_type: String,
    /// The retained media, which keeps its retained-byte share until the
    /// body ends.
    media: Arc<M>,
    /// Bytes of the body written so far.
    offset: usize,
    /// Whether the body ended.
    ended: bool,
}

impl<M: AsRef<[u8]> + Send + Sync + 'static> VideoContentRun<M> {
    /// The body streaming `media` for the job `job_id`, from its first byte.
    pub(crate) fn new(job_id: String, content_type: String, media: Arc<M>) -> Self {
        Self {
            job_id,
            content_type,
            media,
            offset: 0,
            ended: false,
        }
    }

    /// The same body, going on at the byte `offset` the process that passed
    /// it over reached.
    pub(crate) fn resumed_at(mut self, offset: usize) -> Self {
        self.offset = offset.min(self.media.as_ref().as_ref().len());
        self
    }

    /// How many bytes the body writes in one frame.
    const CHUNK: usize = 64 * 1024;
}

impl<M: AsRef<[u8]> + Send + Sync + 'static> Session for VideoContentRun<M> {
    fn poll_step(&mut self, _cx: &mut Context<'_>) -> Poll<Step> {
        if self.ended {
            return Poll::Ready(Step::Ended);
        }
        let media = Arc::clone(&self.media);
        let bytes = media.as_ref().as_ref();
        if self.offset >= bytes.len() {
            self.ended = true;
            return Poll::Ready(Step::Ended);
        }
        let count = (bytes.len() - self.offset).min(Self::CHUNK);
        let frame = Bytes::copy_from_slice(&bytes[self.offset..self.offset + count]);
        self.offset += count;
        Poll::Ready(Step::Frames(vec![frame]))
    }

    fn migrate(&mut self) -> Pin<Box<dyn Future<Output = ()> + Send + '_>> {
        Box::pin(async {})
    }

    fn freeze(&mut self) -> Option<Application> {
        Some(Application::VideoContent(handoff::VideoContent {
            job_id: self.job_id.clone(),
            content_type: self.content_type.clone(),
            offset: self.offset as u64,
        }))
    }

    /// The client is gone: nothing of the artifact was computed for it.
    fn abort(&mut self) {}

    /// The next image owns the body from `offset` on.
    fn detach(&mut self) {}
}

#[cfg(test)]
mod tests {
    use std::task::Context;

    use super::*;

    /// Polls a body to its end and responds to the bytes it wrote.
    fn written(run: &mut impl Session) -> Vec<u8> {
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        let mut bytes = Vec::new();
        loop {
            match run.poll_step(&mut cx) {
                Poll::Ready(Step::Frames(frames)) => {
                    for frame in frames {
                        bytes.extend_from_slice(&frame);
                    }
                }
                Poll::Ready(Step::Ended) => return bytes,
                Poll::Ready(Step::Document(_)) => panic!("a video body states no document"),
                Poll::Ready(Step::Migrate) => panic!("a video body performs no migration"),
                Poll::Pending => panic!("a video body never waits on anything"),
            }
        }
    }

    /// An artifact of three and a half chunks, so the last frame is short.
    fn artifact() -> Arc<Vec<u8>> {
        let len = VideoContentRun::<Vec<u8>>::CHUNK * 3 + VideoContentRun::<Vec<u8>>::CHUNK / 2;
        Arc::new((0..len).map(|byte| (byte % 251) as u8).collect())
    }

    fn body(media: &Arc<Vec<u8>>) -> VideoContentRun<Vec<u8>> {
        VideoContentRun::new(
            "job-1".to_owned(),
            "video/mp4".to_owned(),
            Arc::clone(media),
        )
    }

    #[test]
    fn a_video_body_writes_the_artifact_once() {
        let media = artifact();
        assert_eq!(written(&mut body(&media)), media.as_slice());
    }

    /// The state a handoff carries is the byte the previous image reached, and a
    /// next that resumes from it writes exactly the rest: no byte twice,
    /// none missing.
    #[test]
    fn an_adopted_video_body_writes_only_the_bytes_after_the_offset() {
        let media = artifact();
        let mut first = body(&media);
        let waker = futures::task::noop_waker();
        let mut cx = Context::from_waker(&waker);
        let Poll::Ready(Step::Frames(frames)) = first.poll_step(&mut cx) else {
            panic!("the first step writes a frame");
        };
        let first_frame = frames.iter().map(Bytes::len).sum::<usize>();
        assert_eq!(first_frame, VideoContentRun::<Vec<u8>>::CHUNK);

        let Some(Application::VideoContent(state)) = first.freeze() else {
            panic!("a video body states itself");
        };
        assert_eq!(state.offset, first_frame as u64);
        assert_eq!(state.job_id, "job-1");
        assert_eq!(state.content_type, "video/mp4");

        let mut next = body(&media).resumed_at(state.offset as usize);
        assert_eq!(written(&mut next), &media.as_slice()[first_frame..]);
    }

    /// A body frozen at its last byte, and one passed on beyond it, write
    /// nothing and end: the next image of a finished download does not repeat
    /// it.
    #[test]
    fn a_video_body_at_or_past_its_end_writes_nothing() {
        let media = artifact();
        let len = media.len();
        assert!(written(&mut body(&media).resumed_at(len)).is_empty());
        assert!(written(&mut body(&media).resumed_at(len + 1024)).is_empty());
    }
}
