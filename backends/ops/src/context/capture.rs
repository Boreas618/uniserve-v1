//! CUDA graph capture, instantiation, retargeting, and replay for [`super::Context`].

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use platform::{
    Capture, CaptureMode, Function, Graph, GraphExec, GraphNodeKind, Lease, Point, Retarget, Stream,
};
use tensor::backend::Recording;

use crate::base::CaptureSession;
use crate::kernel::Image;
use crate::{Error, Result};

use super::current;

/// One captured segment.
///
/// The fields are declared in the order they are released: the executable first, then the
/// template it was instantiated from.
struct Segment {
    /// The executable a replay launches; `None` until the recording is instantiated.
    exec: Option<GraphExec>,
    /// The graph the executable is instantiated from.
    template: Graph,
}

/// A forward captured on the CUDA device with the leases of every range of device memory its
/// nodes address.
///
/// ## Leases
///
/// The capture held the lease of every operand its forward made or launched, and of the
/// context's allocator region (`hold`): the recording keeps them, and so does every copy of its
/// templates ([`clone_templates`], [`retarget`]), for as long as it can be replayed. Its drop
/// returns them only after its last replay completed on the device: it records an event on each
/// stream it was launched on, and the reclaimer waits for those events before it drops the
/// leases (`platform::reclaim`). A recording never launched returns them at once. An owner whose
/// release is the drop of its last share therefore releases nothing a replay may still read.
pub(crate) struct CudaRecording {
    segments: Vec<Segment>,
    /// The kernel nodes of the templates: what one replay launches.
    kernel_nodes: u64,
    /// The leases of the memory the nodes address, one per owner.
    leases: Vec<Lease>,
    /// Lock-free fast-path cache of the first stream raw handle this recording launched on (`0`
    /// while never launched), avoiding a mutex lock on every steady-state replay step.
    first_stream: AtomicUsize,
    /// The streams the recording was launched on, each once: what its drop orders the return of
    /// its leases after.
    launched: Mutex<Vec<Stream>>,
}

impl std::fmt::Debug for CudaRecording {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CudaRecording")
            .field("segments", &self.segments.len())
            .field("kernel_nodes", &self.kernel_nodes)
            .field("leases", &self.leases.len())
            .finish_non_exhaustive()
    }
}

impl Drop for CudaRecording {
    fn drop(&mut self) {
        // The executables and templates are queued for destruction first; the driver releases an
        // executable still in flight once it completes.
        drop(std::mem::take(&mut self.segments));

        let leases = std::mem::take(&mut self.leases);
        let launched = std::mem::take(
            &mut *self
                .launched
                .get_mut()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if leases.is_empty() || launched.is_empty() || platform::reclaim::discarding() {
            return;
        }

        // One point per stream marks the recording's last replay there: everything queued on
        // the stream so far, which every replay of the recording was. A stream on which no point
        // can be recorded (a context that faulted) is waited for whole instead.
        let mut marks = Vec::with_capacity(launched.len());
        for stream in launched {
            match Point::record(&stream) {
                Ok(point) => marks.push(Mark::Point(point)),
                Err(_) => marks.push(Mark::Stream(stream)),
            }
        }
        platform::reclaim::defer(move |_background| {
            let mut waited = Ok(());
            for mark in marks {
                let result = match mark {
                    Mark::Point(point) => point.wait().map(drop),
                    Mark::Stream(stream) => stream.synchronize(),
                };
                if waited.is_ok() {
                    waited = result;
                }
            }
            // The leases return only once every replay was observed ended; a failed wait leaves
            // that unknowable, and they are quarantined for the process's life.
            if waited.is_err() {
                platform::reclaim::quarantine(leases);
            }
            waited
        });
    }
}

/// What a dropped recording's leases are returned after: a point recorded behind its last
/// replay on a stream, or the stream itself when no point could be recorded there.
enum Mark {
    Point(Point),
    Stream(Stream),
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
    fn capture(
        background: &platform::Background,
        forward: &mut dyn FnMut() -> tensor::Result<()>,
    ) -> Result<Self> {
        let context = current("a capture")?;
        let stream = context.stream().cloned().ok_or(Error::Break(
            "a meta context records no device work to replay".into(),
        ))?;

        // The capture's first segment copies every offloaded layer it reads, and holds no copy
        // issued before it ([`crate::offload`]).
        context.end_offload_stretch()?;
        let capture = Capture::begin(background, &stream, CaptureMode::Relaxed)?;
        // The context's allocator region is every block a forward's tensors take, and the
        // destination of the input copies a replay issues before the graph.
        let began = CaptureSession::install(capture, context.allocator().region());
        if !began {
            return Err(Error::Break(
                "a capture is already in progress on this thread".into(),
            ));
        }

        let output = forward();

        // The offloaded-layer copies are joined before capture ends, which refuses work left on a
        // stream the capture forked.
        let joined = match &output {
            Ok(()) => context.end_offload_stretch(),
            Err(_) => Ok(()),
        };

        // The session is taken back whatever the forward returned: dropping it ends the
        // driver's capture, so a failed forward leaves the stream usable.
        let Some(session) = CaptureSession::take() else {
            context.discard_offload();
            return Err(Error::Break(
                "the capture's session was taken during its forward".into(),
            ));
        };
        if let Err(error) = output {
            context.discard_offload();
            return Err(Error::Break(Box::new(error)));
        }
        if let Err(error) = joined {
            context.discard_offload();
            return Err(error);
        }

        let (template, leases) = session.finish()?;
        let segments = vec![Segment {
            exec: None,
            template,
        }];

        let mut kernel_nodes = 0;
        for segment in &segments {
            for node in segment.template.nodes(background)? {
                if node.kind(background)? == GraphNodeKind::Kernel {
                    kernel_nodes += 1;
                }
            }
        }
        Ok(Self {
            segments,
            kernel_nodes,
            leases,
            first_stream: AtomicUsize::new(0),
            launched: Mutex::default(),
        })
    }

    /// A recording of the same forward whose kernel nodes launch other functions: each segment's
    /// template copied with the node of every pair's first function launching its second
    /// ([`platform::Graph::with_functions`]). The copy is not instantiated, and this recording
    /// and its executables are left as they are. Returns the copy and the number of kernel nodes
    /// whose function it replaced.
    fn with_functions(
        &self,
        background: &platform::Background,
        functions: &[(&Function, Retarget<'_>)],
    ) -> Result<(Self, usize)> {
        let mut segments = Vec::with_capacity(self.segments.len());
        let mut replaced = 0;
        for segment in &self.segments {
            let (template, nodes) = segment.template.with_functions(background, functions)?;
            replaced += nodes;
            segments.push(Segment {
                exec: None,
                template,
            });
        }
        Ok((
            Self {
                segments,
                kernel_nodes: self.kernel_nodes,
                leases: self.leases.clone(),
                first_stream: AtomicUsize::new(0),
                launched: Mutex::default(),
            },
            replaced,
        ))
    }

    /// Launches every segment on `stream`, after the work already queued on it.
    ///
    /// # Errors
    ///
    /// A recording not instantiated or a launch the driver refuses.
    pub(crate) fn launch(&self, stream: &Stream) -> Result<()> {
        let raw = stream.raw();
        if self.first_stream.load(Ordering::Acquire) != raw {
            let mut launched = self.launched.lock().unwrap_or_else(PoisonError::into_inner);
            if !launched.iter().any(|held| held.raw() == raw) {
                launched.push(stream.clone());
            }
            let _ =
                self.first_stream
                    .compare_exchange(0, raw, Ordering::Release, Ordering::Relaxed);
        }
        for segment in &self.segments {
            let exec = segment.exec.as_ref().ok_or(Error::Break(
                "the recording is replayed before it is instantiated".into(),
            ))?;
            exec.launch(stream)?;
        }
        Ok(())
    }

    /// Makes every segment's executable from its template ([`instantiate`]).
    fn instantiate(&mut self, background: &platform::Background) -> Result<()> {
        // Every executable is made before any replaces the one it renews, so a refusal leaves
        // the recording as it was. An executable still in flight is released by the driver when
        // it completes.
        let mut made = Vec::with_capacity(self.segments.len());
        for segment in &self.segments {
            made.push(segment.template.instantiate(background)?);
        }
        for (segment, exec) in self.segments.iter_mut().zip(made) {
            segment.exec = Some(exec);
        }
        Ok(())
    }
}

impl Recording for CudaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn launches(&self) -> u64 {
        self.kernel_nodes
    }

    fn segments(&self) -> usize {
        self.segments.len()
    }
}

/// Records the device work `forward` issues on the calling thread instead of performing it, for
/// [`tensor::backend::BackendDevice::replay`] to perform again once [`instantiate`] made it
/// replayable: what a runner captures once per shape. Under a meta context, which launches
/// nothing, `forward` runs and the recording holds nothing.
///
/// The work is recorded as the thread issues it; work other threads issue meanwhile is neither
/// recorded nor disturbed. A capture ends in a graph whose instantiation holds the driver's
/// resource lock, which only background work does ([`platform::Background`]).
///
/// # Errors
///
/// When the thread has no context, `forward` fails, the thread records already, or the driver
/// refuses the capture; the thread then issues work as before.
pub fn capture(
    background: &platform::Background,
    forward: &mut dyn FnMut() -> tensor::Result<()>,
) -> Result<Box<dyn Recording>> {
    let context = current("a capture")?;
    if context.stream().is_none() {
        forward().map_err(|error| Error::Break(Box::new(error)))?;
        return Ok(Box::new(MetaRecording));
    }
    Ok(Box::new(CudaRecording::capture(background, forward)?))
}

/// Makes `recording` replayable: what a replay performs. Called once after the capture, and again
/// when what the recorded work addresses was mapped anew or the way the device traces it changed,
/// which a replay of the earlier preparation would not follow. A meta recording needs nothing.
///
/// # Errors
///
/// A recording of no device this backend captures, or the driver's refusal; the recording then
/// stays as it was.
pub fn instantiate(background: &platform::Background, recording: &mut dyn Recording) -> Result<()> {
    if recording.as_any().is::<MetaRecording>() {
        return Ok(());
    }
    recording
        .as_any_mut()
        .downcast_mut::<CudaRecording>()
        .ok_or_else(|| Error::Break("a recording of no device this backend captures".into()))?
        .instantiate(background)
}

/// The recording of the forward `recording` captured with each pair of `replaced` taking effect:
/// every kernel node that launches the cubin of a pair's first module launches the second's, a
/// module compiled from another source for the same calls, with that module's own block and
/// dynamic shared memory over the node's grid and arguments ([`Image::replacement`] states when
/// it may). The recording itself, and every executable of it, is left as it is, so the copy is
/// instantiated beside it and the two serve their generations side by side. Returns the copy
/// and the number of kernel nodes whose function it replaced; a meta forward's recording, which
/// launches nothing, is copied as it is.
///
/// # Errors
///
/// [`Error::KernelForm`] for a pair of a native module, whose launches only a capture records;
/// the driver's refusal of a copy.
pub fn retarget(
    background: &platform::Background,
    recording: &dyn Recording,
    replaced: &[(Arc<Image>, Arc<Image>)],
) -> Result<(Box<dyn Recording>, usize)> {
    if recording.as_any().is::<MetaRecording>() {
        return Ok((Box::new(MetaRecording), 0));
    }
    let recording = recording
        .as_any()
        .downcast_ref::<CudaRecording>()
        .ok_or_else(|| Error::Break("a recording of no device this backend captures".into()))?;

    let mut functions = Vec::with_capacity(replaced.len());
    for (kept, next) in replaced {
        let native = |image: &Image| Error::KernelForm {
            operator: "launch",
            kernel: image.name().to_owned(),
            expected: "cubin",
            actual: "native",
        };
        let (function, _) = kept.retarget().ok_or_else(|| native(kept))?;
        let (_, retarget) = next.retarget().ok_or_else(|| native(next))?;
        functions.push((function, retarget));
    }
    let (copy, nodes) = recording.with_functions(background, &functions)?;
    Ok((Box::new(copy), nodes))
}

/// Clones the uninstantiated graph templates and host breaks of `recording` without calling CUDA,
/// so a background worker can retarget the templates concurrently while the serving executable
/// stays untouched on the serving thread.
///
/// # Errors
///
/// When `recording` is neither a meta recording nor a CUDA recording.
pub fn clone_templates(recording: &dyn Recording) -> Result<Box<dyn Recording>> {
    if recording.as_any().is::<MetaRecording>() {
        return Ok(Box::new(MetaRecording));
    }
    let recording = recording
        .as_any()
        .downcast_ref::<CudaRecording>()
        .ok_or_else(|| Error::Break("a recording of no device this backend captures".into()))?;
    let segments = recording
        .segments
        .iter()
        .map(|segment| Segment {
            exec: None,
            template: segment.template.clone(),
        })
        .collect();
    Ok(Box::new(CudaRecording {
        segments,
        kernel_nodes: recording.kernel_nodes,
        leases: recording.leases.clone(),
        first_stream: AtomicUsize::new(0),
        launched: Mutex::default(),
    }))
}

/// What a meta forward records: nothing, since it launches nothing. Its replay performs nothing.
#[derive(Debug)]
pub(crate) struct MetaRecording;

impl Recording for MetaRecording {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn launches(&self) -> u64 {
        0
    }

    fn segments(&self) -> usize {
        1
    }
}
