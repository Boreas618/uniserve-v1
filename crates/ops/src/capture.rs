//! Capture and replay on the CUDA device: the device work of a forward recorded as CUDA graphs,
//! and performed again by launching them (`tensor::backend::BackendDevice::capture`,
//! `BackendDevice::replay`).
//!
//! A capture runs a forward once on the stream of the context installed on its thread, in
//! relaxed mode, so the work other threads issue on their own streams meanwhile (a device's
//! serving forwards) is neither captured nor disturbs the capture: its launches become the nodes
//! of the stream's graph, and nothing runs. A graph break ([`crate::graph_break`]) ends the
//! segment being captured and begins the next; the host work it states is kept with the segment
//! before it, and a replay runs it between the two segments' launches.
//!
//! The capture in progress is this thread's ([`SESSION`]): a capture is begun, recorded and
//! ended on one thread, and the driver's capture object is bound to that thread.

use std::cell::RefCell;
use std::sync::Arc;

use platform::{Capture, CaptureMode, Graph, GraphExec, GraphNodeKind, Stream};
use tensor::backend::Recording;

use crate::breaks::HostWork;
use crate::context;
use crate::{Error, Result};

thread_local! {
    /// The capture in progress on this thread, or none.
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

/// One capture in progress: the segment being captured and the segments already ended.
struct Session {
    stream: Stream,
    /// The driver's capture of the current segment; `None` once a failure ended it.
    capture: Option<Capture>,
    /// The segments a graph break ended, each with the break's host work.
    ended: Vec<(Graph, HostWork)>,
}

impl Session {
    /// Ends the current segment at a graph break stating `work`, and begins the next.
    fn broken(&mut self, work: HostWork) -> platform::Result<()> {
        let Some(capture) = self.capture.take() else {
            return Ok(());
        };

        self.ended.push((capture.end()?, work));
        self.capture = Some(Capture::begin(&self.stream, CaptureMode::Relaxed)?);
        Ok(())
    }
}

/// The break taker of a capture: ends the segment being captured on this thread and begins the
/// next, keeping the break's host work.
fn take_break(work: HostWork) -> Result<()> {
    SESSION.with(|session| match session.borrow_mut().as_mut() {
        Some(session) => session.broken(work).map_err(Error::Platform),
        None => Err(Error::Break(
            "a graph break was stated on a thread that captures nothing".into(),
        )),
    })
}

/// One captured segment: the kernels and copies between two graph breaks.
///
/// The fields are declared in the order they are released: the executable first, then the
/// template it was instantiated from.
struct Segment {
    /// The executable a replay launches; `None` until the recording is instantiated.
    exec: Option<GraphExec>,
    /// The graph the executable is instantiated from.
    template: Graph,
    /// The host work of the graph break that ends the segment; `None` for the last segment.
    then: Option<HostWork>,
}

/// A forward captured on the CUDA device: one graph per stretch between graph breaks, each with
/// the host work of the break that ends it.
pub(crate) struct CudaRecording {
    segments: Vec<Segment>,
    /// The kernel nodes of the templates, over every segment: what one replay launches.
    kernel_nodes: u64,
}

impl std::fmt::Debug for CudaRecording {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaRecording")
            .field("segments", &self.segments.len())
            .field("kernel_nodes", &self.kernel_nodes)
            .finish_non_exhaustive()
    }
}

// SAFETY: the driver's graphs and executables may be used from any thread; host work is `Send`
// and `Sync` by its type.
unsafe impl Send for CudaRecording {}
// SAFETY: as above; a recording is only read once made, but by `instantiate`.
unsafe impl Sync for CudaRecording {}

impl CudaRecording {
    /// Captures `forward` on the stream of the context installed on this thread.
    ///
    /// # Errors
    ///
    /// When the thread has no context, its context launches nothing (a meta context), another
    /// capture is in progress on the thread, `forward` fails, or the driver refuses the capture.
    pub(crate) fn capture(forward: &mut dyn FnMut() -> tensor::Result<()>) -> Result<Self> {
        let context = context::current("a capture")?;
        let stream = context.stream().cloned().ok_or(Error::Break(
            "a meta context records no device work to replay".into(),
        ))?;

        let capture = Capture::begin(&stream, CaptureMode::Relaxed)?;
        let began = SESSION.with(|session| {
            let mut session = session.borrow_mut();
            if session.is_some() {
                return false;
            }

            *session = Some(Session {
                stream: stream.clone(),
                capture: Some(capture),
                ended: Vec::new(),
            });
            true
        });
        if !began {
            return Err(Error::Break(
                "a capture is already in progress on this thread".into(),
            ));
        }

        // The forward's graph breaks end the segment being captured, for as long as it runs.
        let breaks: Arc<dyn Fn(HostWork) -> Result<()> + Send + Sync> = Arc::new(take_break);
        context.set_breaks(Some(breaks));
        let output = forward();
        context.set_breaks(None);

        // The session is taken back whatever the forward returned: dropping it ends the
        // driver's capture, so a failed forward leaves the stream usable.
        let Some(mut session) = SESSION.with(|session| session.borrow_mut().take()) else {
            return Err(Error::Break(
                "the capture's session was taken during its forward".into(),
            ));
        };
        output.map_err(|error| Error::Break(Box::new(error)))?;

        let last = session
            .capture
            .take()
            .ok_or_else(|| Error::Break("the capture ended before its forward did".into()))?
            .end()?;

        let mut segments: Vec<Segment> = session
            .ended
            .into_iter()
            .map(|(template, work)| Segment {
                exec: None,
                template,
                then: Some(work),
            })
            .collect();
        segments.push(Segment {
            exec: None,
            template: last,
            then: None,
        });

        let mut kernel_nodes = 0;
        for segment in &segments {
            for node in segment.template.nodes()? {
                if node.kind()? == GraphNodeKind::Kernel {
                    kernel_nodes += 1;
                }
            }
        }
        Ok(Self {
            segments,
            kernel_nodes,
        })
    }

    /// Launches every segment on `stream`, after the work already queued on it, and between two
    /// segments runs the host work of the break that separates them.
    ///
    /// # Errors
    ///
    /// A recording not instantiated, a launch the driver refuses, or host work that fails.
    pub(crate) fn launch(&self, stream: &Stream) -> Result<()> {
        for segment in &self.segments {
            let exec = segment.exec.as_ref().ok_or(Error::Break(
                "the recording is replayed before it is instantiated".into(),
            ))?;
            exec.launch(stream)?;

            if let Some(work) = &segment.then {
                work().map_err(Error::Break)?;
            }
        }
        Ok(())
    }
}

impl Recording for CudaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn instantiate(&mut self) -> tensor::Result<()> {
        // Every executable is made before any replaces the one it renews, so a refusal leaves
        // the recording as it was. An executable still in flight is released by the driver when
        // it completes.
        let mut made = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            made.push(segment.template.instantiate().map_err(Error::Platform)?);
        }
        for (segment, exec) in self.segments.iter_mut().zip(made) {
            segment.exec = Some(exec);
        }
        Ok(())
    }

    fn launches(&self) -> u64 {
        self.kernel_nodes
    }

    fn segments(&self) -> usize {
        self.segments.len()
    }
}

/// What a meta forward records: nothing, since it launches nothing. Its replay performs nothing.
#[derive(Debug)]
pub(crate) struct MetaRecording;

impl Recording for MetaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn instantiate(&mut self) -> tensor::Result<()> {
        Ok(())
    }

    fn launches(&self) -> u64 {
        0
    }

    fn segments(&self) -> usize {
        1
    }
}
