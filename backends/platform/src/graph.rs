//! CUDA graphs: stream capture, the template graph, executable graphs, and
//! their launch and update.
//!
//! Capture is the driver's stream capture: operations issued on the capturing
//! stream are recorded as nodes instead of executing, and the template graph
//! is returned when the capture ends. An executable graph is instantiated
//! from the template ([`Graph::instantiate`]), or an executable of the same
//! topology takes a new template's nodes and parameters in place
//! ([`GraphExec::update`]). The template stays alive as long as the executable
//! or any node handle does.
//!
//! A template is never changed once captured. The work of kernels whose launches
//! another capture would record otherwise (other host code, grids, arguments or
//! library kernels) is a new capture of the same forward under them; a kernel
//! compiled again from another source with the same parameters is the same launch
//! of another function, which a copy of the template takes at its kernel nodes
//! ([`Graph::with_functions`]), instantiated beside the executable of the
//! template it was copied from.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::driver::{self, Handle};
use crate::sys::cuda as sys;
use crate::{
    Background, DeviceGuard, DeviceId, Error, Function, PrimaryContext, Reclaim, Result, Stream,
    reclaim,
};

/// Process-wide leaf serializer for heavy CUDA graph driver operations
/// (`cuGraphInstantiateWithFlags`, `cuGraphExecUpdate_v2`, `cuGraphClone`, node retargeting,
/// `cuGraphExecDestroy`, `cuGraphDestroy`).
///
/// Lock ordering is strictly acyclic:
/// `LaunchBarrier < private::lock_device_window(device) < CAPTURE_PLAN_GATE < GRAPH_DRIVER_LOCK < GATE < CUDA driver locks`.
///
/// Placing `GRAPH_DRIVER_LOCK` below `CAPTURE_PLAN_GATE` and outside `GATE`
/// serializes multi-rank graph instantiations and deferred graph/exec destroys without ever
/// piling up `active_b > 1` on `GATE` or thrashing the driver's internal graph mutex.
/// Never hold this lock across `MeasuredWindow`, `reclaim::flush()`, or any Storage Server RPC.
static GRAPH_DRIVER_LOCK: Mutex<()> = Mutex::new(());

/// RAII guard for a single leaf CUDA graph driver call.
///
/// Acquires [`GRAPH_DRIVER_LOCK`] (rank 3) before `driver_gate::enter_driver_op` (rank 4), and
/// drops `driver_op` strictly BEFORE `_lock` and `graph_driver` (Rust field declaration drop order)
/// so any waiting foreground collective submit / graph launch (Side A) always preempts ahead of
/// the next queued background graph driver op.
struct GraphDriverOpGuard {
    driver_op: crate::driver_gate::DriverOpGuard,
    _lock: MutexGuard<'static, ()>,
    graph_driver: crate::driver_gate::GraphDriverGuard,
}

impl GraphDriverOpGuard {
    fn proof(
        &self,
    ) -> (
        &crate::driver_gate::GraphDriverGuard,
        &crate::driver_gate::DriverOpGuard,
    ) {
        (&self.graph_driver, &self.driver_op)
    }
}

#[track_caller]
fn enter_graph_driver_op(reclaim: &Reclaim, tag: &'static str) -> GraphDriverOpGuard {
    // The wait for the slack of online steps comes before `GRAPH_DRIVER_LOCK`: a background
    // instantiation that waits for it keeps no other thread's graph call out meanwhile.
    let site = crate::driver_gate::await_step_slack(reclaim);
    let (lock, rank) =
        crate::driver_gate::enter_graph_driver(reclaim, || crate::lock(&GRAPH_DRIVER_LOCK));
    let gate = crate::driver_gate::enter_driver_op_admitted(reclaim, tag, site);
    GraphDriverOpGuard {
        driver_op: gate,
        _lock: lock,
        graph_driver: rank,
    }
}

/// What a template graph, its executable and its nodes share: the `CUgraph`,
/// the context it belongs to, and the device.
///
/// `owned` distinguishes a driver-owned in-flight capture graph (`false`) from
/// a completed or cloned `CUgraph` that this crate owns and must destroy on
/// drop (`true`). If a capture is invalidated mid-flight, `cuStreamEndCapture`
/// destroys the driver's graph and returns `NULL`; leaving `owned == false`
/// guarantees `Core::drop` never double-destroys a driver-freed handle.
struct Core {
    raw: Handle,
    owned: AtomicBool,
    context: PrimaryContext,
    device: DeviceId,
}

// SAFETY: a graph handle is a driver object usable from any thread, and the
// retained context is thread-safe.
unsafe impl Send for Core {}
// SAFETY: as for Send above; shared references only pass the immutable handle
// to driver calls that are themselves thread-safe.
unsafe impl Sync for Core {}

impl std::fmt::Debug for Core {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Core")
            .field("raw", &(self.raw as usize))
            .field("device", &self.device)
            .finish()
    }
}

impl Drop for Core {
    fn drop(&mut self) {
        if reclaim::discarding() || !self.owned.load(Ordering::Acquire) {
            return;
        }
        let (raw, context) = (self.raw as usize, self.context.clone());
        // The executable graphs' own releases are queued before this one, so
        // the template is destroyed after every executable of it.
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            driver::in_context(context.raw(), |driver| {
                let gate = enter_graph_driver_op(background, "cuGraphDestroy");
                driver.check(
                    // SAFETY: the graph is owned and destroyed once.
                    unsafe { driver.graph_destroy(gate.proof(), raw as Handle) },
                    "cuGraphDestroy",
                )
            })
        });
    }
}

/// A captured graph before instantiation (`CUgraph`).
///
/// It owns the graph: the last [`GraphExec`] or [`GraphNode`] taken from it
/// and the graph itself share its destruction, so node handles stay valid for
/// as long as anything refers to them. Dropping it destroys the graph once
/// nothing does.
#[derive(Clone, Debug)]
pub struct Graph {
    core: Arc<Core>,
}

// SAFETY: a graph is only shared driver state; every method passes immutable
// handles to thread-safe driver calls.
unsafe impl Send for Graph {}
// SAFETY: as for Send above.
unsafe impl Sync for Graph {}

impl Graph {
    /// Instantiates an executable graph from this template. The template has
    /// to stay alive for the executable's node parameters to be updatable,
    /// which the returned value guarantees by holding it.
    pub fn instantiate(&self, background: &Background) -> Result<GraphExec> {
        let driver = driver::driver()?;
        let _context = self.core.context.enter()?;
        let mut raw = std::ptr::null_mut();
        {
            let gate = enter_graph_driver_op(background, "cuGraphInstantiateWithFlags");
            driver.check(
                // SAFETY: the template graph is live; the driver writes one
                // executable handle to the local `raw`.
                unsafe { driver.graph_instantiate(gate.proof(), &mut raw, self.core.raw, 0) },
                "cuGraphInstantiateWithFlags",
            )?;
        }
        Ok(GraphExec {
            core: Arc::clone(&self.core),
            raw,
        })
    }

    /// The number of nodes in the graph.
    pub fn node_count(&self, background: &Background) -> Result<usize> {
        let nodes = self.nodes(background)?;
        Ok(nodes.len())
    }

    /// Every node of the graph.
    ///
    /// **The order is the driver's, and `cuGraphGetNodes` does not specify
    /// one.** Do not map an operation onto a range of indices here: a graph
    /// captured from two launches may list them in either order, and the order
    /// can differ between the capture that made it and a later read.
    pub fn nodes(&self, background: &Background) -> Result<Vec<GraphNode>> {
        let handles = self.node_handles(background)?;
        Ok(handles
            .into_iter()
            .map(|raw| GraphNode {
                core: Arc::clone(&self.core),
                raw,
            })
            .collect())
    }

    /// A copy of this template whose kernel nodes launch other functions: each kernel node
    /// whose function is the first of a pair of `functions` launches the second in the copy
    /// (`cuGraphClone`, then `cuGraphKernelNodeSetParams` on the copied node), with that
    /// function's own block and dynamic shared memory, over the node's grid and arguments.
    /// Every other node, every node attribute (a cluster, programmatic dependent launch) and
    /// every dependency is the template's. This template and every executable of it are left as
    /// they are, so the copy is instantiated beside them and either serves.
    ///
    /// Returns the copy and the number of kernel nodes whose function it replaced. The caller
    /// guarantees each replacing function takes the parameters of the function it replaces:
    /// the node's argument values are passed to it as they are.
    ///
    /// # Errors
    ///
    /// The driver's refusal of the copy, of a node's parameters, or of a function of another
    /// context than the template's.
    pub fn with_functions(
        &self,
        background: &Background,
        functions: &[(&Function, Retarget<'_>)],
    ) -> Result<(Self, usize)> {
        let driver = driver::driver()?;
        let _context = self.core.context.enter()?;
        let mut raw = std::ptr::null_mut();
        {
            let gate = enter_graph_driver_op(background, "cuGraphClone");
            driver.check(
                // SAFETY: the template is live; the driver writes the copy's handle to `raw`.
                unsafe { driver.graph_clone(gate.proof(), &mut raw, self.core.raw) },
                "cuGraphClone",
            )?;
        }
        let copy = Self {
            core: Arc::new(Core {
                raw,
                owned: AtomicBool::new(true),
                context: self.core.context.clone(),
                device: self.core.device,
            }),
        };

        let nodes = self.node_handles(background)?;
        let mut replaced = 0;
        for node in nodes {
            // Release `driver_gate` and `GRAPH_DRIVER_LOCK` after each template node so
            // multi-hundred-node retargets let foreground serving collectives interleave at
            // single-node granularity.
            let _gate = enter_graph_driver_op(background, "Graph::with_functions");
            let mut kind = 0;
            driver.check(
                // SAFETY: the node belongs to this live template.
                unsafe { (driver.graph_node_get_type)(node, &mut kind) },
                "cuGraphNodeGetType",
            )?;
            if kind != sys::CU_GRAPH_NODE_TYPE_KERNEL {
                continue;
            }
            let mut params = sys::CUDA_KERNEL_NODE_PARAMS::default();
            driver.check(
                // SAFETY: the node is a kernel node of this live template; the driver writes
                // its parameters, whose argument array stays the node's, into `params`.
                unsafe { (driver.graph_kernel_node_get_params)(node, &mut params) },
                "cuGraphKernelNodeGetParams",
            )?;
            let launched: Handle = params.func.cast();
            let Some((_, to)) = functions.iter().find(|(from, _)| from.raw() == launched) else {
                continue;
            };

            let mut copied = std::ptr::null_mut();
            driver.check(
                // SAFETY: `node` is a node of the template `copy` was cloned from.
                unsafe { (driver.graph_node_find_in_clone)(&mut copied, node, copy.core.raw) },
                "cuGraphNodeFindInClone",
            )?;
            params.func = to.function.raw().cast();
            params.kern = std::ptr::null_mut();
            params.blockDimX = to.block[0];
            params.blockDimY = to.block[1];
            params.blockDimZ = to.block[2];
            params.sharedMemBytes = to.shared_memory;
            driver.check(
                // SAFETY: `copied` is a kernel node of the live copy; the argument array is
                // the original node's, which the driver copies, and the function takes the
                // same parameters by the caller's guarantee.
                unsafe { driver.graph_kernel_node_set_params(copied, &params) },
                "cuGraphKernelNodeSetParams",
            )?;
            replaced += 1;
        }
        Ok((copy, replaced))
    }

    /// The graph's node handles, in the driver's order.
    fn node_handles(&self, background: &Background) -> Result<Vec<Handle>> {
        let driver = driver::driver()?;
        let _context = self.core.context.enter()?;
        let mut count = 0usize;
        {
            let _gate = enter_graph_driver_op(background, "cuGraphGetNodes");
            driver.check(
                // SAFETY: a null node array asks only for the count.
                unsafe {
                    (driver.graph_get_nodes)(self.core.raw, std::ptr::null_mut(), &mut count)
                },
                "cuGraphGetNodes",
            )?;
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut nodes = vec![std::ptr::null_mut(); count];
        {
            let _gate = enter_graph_driver_op(background, "cuGraphGetNodes");
            driver.check(
                // SAFETY: the array holds `count` handles, which the driver fills.
                unsafe { (driver.graph_get_nodes)(self.core.raw, nodes.as_mut_ptr(), &mut count) },
                "cuGraphGetNodes",
            )?;
        }
        nodes.truncate(count);
        Ok(nodes)
    }
}

/// What a kernel node launches in a copy of its template ([`Graph::with_functions`]): a function
/// of the parameters the node's function takes, with the launch configuration of its own module.
#[derive(Clone, Copy)]
pub struct Retarget<'a> {
    /// The function the copied node launches.
    pub function: &'a Function,
    /// Its thread block, `[x, y, z]`.
    pub block: [u32; 3],
    /// Its dynamic shared memory, in bytes.
    pub shared_memory: u32,
}

/// One node of a template graph (`CUgraphNode`).
///
/// The handle is valid while the graph is; the node keeps its graph alive.
/// Clone it to refer to the same node elsewhere.
#[derive(Clone, Debug)]
pub struct GraphNode {
    core: Arc<Core>,
    raw: Handle,
}

// SAFETY: the node is an immutable handle into a shared graph.
unsafe impl Send for GraphNode {}
// SAFETY: as for Send above.
unsafe impl Sync for GraphNode {}

impl GraphNode {
    /// What work the node does (`cuGraphNodeGetType`): the capture of an
    /// operation may add other nodes than kernels, such as a copy of a constant
    /// or the empty node that joins dependencies.
    pub fn kind(&self, background: &Background) -> Result<GraphNodeKind> {
        let driver = driver::driver()?;
        let _context = self.core.context.enter()?;
        let mut kind = 0;
        {
            let _gate = enter_graph_driver_op(background, "cuGraphNodeGetType");
            driver.check(
                // SAFETY: the node belongs to a graph that is live.
                unsafe { (driver.graph_node_get_type)(self.raw, &mut kind) },
                "cuGraphNodeGetType",
            )?;
        }
        Ok(match kind {
            sys::CU_GRAPH_NODE_TYPE_KERNEL => GraphNodeKind::Kernel,
            sys::CU_GRAPH_NODE_TYPE_MEMCPY => GraphNodeKind::Memcpy,
            sys::CU_GRAPH_NODE_TYPE_MEMSET => GraphNodeKind::Memset,
            sys::CU_GRAPH_NODE_TYPE_HOST => GraphNodeKind::Host,
            sys::CU_GRAPH_NODE_TYPE_GRAPH => GraphNodeKind::Graph,
            sys::CU_GRAPH_NODE_TYPE_EMPTY => GraphNodeKind::Empty,
            other => GraphNodeKind::Other(other),
        })
    }
}

/// The kind of work a graph node does (`CUgraphNodeType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphNodeKind {
    /// A kernel launch.
    Kernel,
    /// A memory copy.
    Memcpy,
    /// A memory set.
    Memset,
    /// Host code.
    Host,
    /// A nested graph.
    Graph,
    /// A node that only orders its dependencies.
    Empty,
    /// A kind this binding does not name, as the driver's number.
    Other(u32),
}

/// A captured graph instantiated for replay (`CUgraphExec`).
///
/// Each launch is ordered after the earlier launches of the same executable,
/// and after the work already queued on the stream it is launched on.
#[derive(Debug)]
pub struct GraphExec {
    core: Arc<Core>,
    raw: Handle,
}

// SAFETY: the driver accepts `cuGraphLaunch` from any thread and orders each
// launch behind the earlier launches of the same executable; the handle is
// never dereferenced by this crate.
unsafe impl Send for GraphExec {}
// SAFETY: as for Send above; a shared reference only passes the immutable
// handle to thread-safe driver calls.
unsafe impl Sync for GraphExec {}

impl GraphExec {
    /// Submits one execution of the graph to `stream` and returns without
    /// waiting for it. The graph may have been captured on another stream of
    /// the same device.
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        let driver = driver::driver()?;
        // The launch resolves the executable in the stream's context; the
        // calling thread may have none.
        let _context = stream.enter()?;
        let submit = crate::driver_gate::enter_graph_launch();
        driver.check(
            // SAFETY: the executable is live while this value is, and the
            // stream is a live handle.
            unsafe { driver.graph_launch(&submit, self.raw, stream.handle()) },
            "cuGraphLaunch",
        )
    }

    /// Writes `graph` into this executable in place (`cuGraphExecUpdate`): from the next launch
    /// on it runs `graph`'s nodes and parameters, without an instantiation. A launch already
    /// enqueued runs what it was enqueued with. The update holds only for a graph of this
    /// executable's topology, node kinds and kernel contexts; the driver refuses any other and
    /// the executable is left as it was.
    ///
    /// # Errors
    ///
    /// The driver's refusal, with the update's result code when it states one.
    pub fn update(&self, background: &Background, graph: &Graph) -> Result<()> {
        let driver = driver::driver()?;
        let _context = self.core.context.enter()?;
        let mut info = driver::ExecUpdateInfo {
            result: 0,
            error_node: std::ptr::null_mut(),
            error_from_node: std::ptr::null_mut(),
        };
        let checked = {
            let gate = enter_graph_driver_op(background, "cuGraphExecUpdate_v2");
            driver.check(
                // SAFETY: both handles are live while their values are; the driver writes the
                // result into the local `info`.
                unsafe {
                    driver.graph_exec_update(gate.proof(), self.raw, graph.core.raw, &mut info)
                },
                "cuGraphExecUpdate_v2",
            )
        };
        if checked.is_err() && info.result != 0 {
            return Err(Error::InvalidArgument(format!(
                "cuGraphExecUpdate refused the graph with update result {}",
                info.result
            )));
        }
        checked
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if reclaim::discarding() {
            return;
        }
        let (core, raw) = (Arc::clone(&self.core), self.raw as usize);
        // Queued before the template's own release, which the `core` clone
        // keeps from happening first.
        reclaim::defer(move |background| {
            if reclaim::discarding() {
                return Ok(());
            }
            let result = driver::in_context(core.context.raw(), |driver| {
                let gate = enter_graph_driver_op(background, "cuGraphExecDestroy");
                driver.check(
                    // SAFETY: the executable is owned and destroyed once.
                    unsafe { driver.graph_exec_destroy(gate.proof(), raw as Handle) },
                    "cuGraphExecDestroy",
                )
            });
            drop(core);
            result
        });
    }
}

/// A capture in progress on one stream.
///
/// It begins the driver's stream capture and keeps the device's context
/// current on this thread until it ends, so it is not `Send`: a capture is
/// begun, recorded and ended on one thread, as the worker that runs it is
/// one thread per device.
pub struct Capture {
    stream: Stream,
    core: Arc<Core>,
    ended: bool,
    // Keeps the context current on this thread for the capture's lifetime,
    // and makes the capture thread-bound.
    _context: DeviceGuard,
    // Keeps active stream captures mutually exclusive with native planning and
    // library loads until `cuStreamEndCapture` finishes in `end()` or `Drop`.
    capture_gate: crate::driver_gate::CaptureGuard,
}

/// `CUstreamCaptureMode`: how a capture interacts with CUDA calls from other
/// threads of the process, such as the other devices' workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    /// `CU_STREAM_CAPTURE_MODE_GLOBAL`: an unsafe call from any thread
    /// invalidates the capture. The strictest mode, which catches a thread
    /// that issues CUDA work while this one captures.
    Global,
    /// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: only the capturing thread's
    /// unsafe calls invalidate the capture.
    ThreadLocal,
    /// `CU_STREAM_CAPTURE_MODE_RELAXED`: other threads' calls are neither
    /// captured nor invalidating. The worker captures in this mode: its
    /// device's stream is its own, and the process's other workers keep
    /// working meanwhile.
    Relaxed,
}

impl CaptureMode {
    fn raw(self) -> sys::CUstreamCaptureMode {
        match self {
            Self::Global => sys::CU_STREAM_CAPTURE_MODE_GLOBAL,
            Self::ThreadLocal => sys::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            Self::Relaxed => sys::CU_STREAM_CAPTURE_MODE_RELAXED,
        }
    }
}

impl Capture {
    /// Begins capturing `stream` in `mode`.
    pub fn begin(background: &Background, stream: &Stream, mode: CaptureMode) -> Result<Self> {
        if stream.is_green_context() {
            return Err(Error::invalid(
                "CUDA graph capture is prohibited on background Green Context streams \
                 (serving graphs must capture on primary-context streams)",
            ));
        }
        let context = PrimaryContext::retain(stream.device())?;
        let guard = context.enter()?;
        let capture_gate = crate::driver_gate::enter_capture(background);
        let driver = driver::driver()?;
        // RAII guard ensures `stream` is never left stuck in capture mode if
        // `capture_info` fails or reports a non-active capture status.
        struct EndOnError<'a> {
            driver: &'static driver::Driver,
            stream: &'a Stream,
            context: PrimaryContext,
            capture_gate: &'a crate::driver_gate::CaptureGuard,
            active: bool,
        }
        impl Drop for EndOnError<'_> {
            fn drop(&mut self) {
                if !self.active {
                    return;
                }
                let mut raw = std::ptr::null_mut();
                // SAFETY: capture began on this stream above; end it and release
                // any returned graph so the stream returns to normal execution.
                let status = unsafe {
                    self.driver.stream_end_capture(
                        self.capture_gate,
                        self.stream.handle(),
                        &mut raw,
                    )
                };
                if status == sys::CUDA_SUCCESS && !raw.is_null() {
                    // `cuStreamEndCapture` transferred ownership of `raw` to us on unwind.
                    destroy_later(raw, self.context.clone());
                }
            }
        }

        driver.check(
            // SAFETY: the stream is live and not capturing, by this type's
            // invariant.
            unsafe { driver.stream_begin_capture(&capture_gate, stream.handle(), mode.raw()) },
            "cuStreamBeginCapture",
        )?;
        let mut rollback = EndOnError {
            driver,
            stream,
            context: context.clone(),
            capture_gate: &capture_gate,
            active: true,
        };

        let (status, graph) = capture_info(stream)?;
        if status != sys::CU_STREAM_CAPTURE_STATUS_ACTIVE {
            return Err(Error::invalid(format!(
                "the stream's capture is in status {status} right after it began"
            )));
        }
        rollback.active = false;
        drop(rollback);
        Ok(Self {
            stream: stream.clone(),
            core: Arc::new(Core {
                raw: graph,
                owned: AtomicBool::new(false),
                context,
                device: stream.device(),
            }),
            ended: false,
            _context: guard,
            capture_gate,
        })
    }

    /// Ends the capture and returns the template graph. `stream` is usable
    /// again afterwards.
    pub fn end(mut self) -> Result<Graph> {
        let driver = driver::driver()?;
        let mut raw = std::ptr::null_mut();
        // Mark ended before invoking `cuStreamEndCapture`: even when capture
        // was invalidated, `cuStreamEndCapture` ends capture mode and frees the
        // driver's graph, so `Drop` must not end the capture a second time.
        self.ended = true;
        driver.check(
            // SAFETY: the capture is active on this stream, on this thread.
            unsafe {
                driver.stream_end_capture(&self.capture_gate, self.stream.handle(), &mut raw)
            },
            "cuStreamEndCapture",
        )?;
        if raw.is_null() {
            return Err(Error::invalid(
                "cuStreamEndCapture succeeded but returned a null graph handle",
            ));
        }
        // The driver promises the same graph at the end of the capture; a
        // different handle would leave the template's node handles dangling.
        debug_assert_eq!(raw, self.core.raw);
        self.core.owned.store(true, Ordering::Release);
        Ok(Graph {
            core: Arc::clone(&self.core),
        })
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        // Ends the capture so the stream can be used again. Only claim
        // destruction ownership when the driver returns a valid graph handle;
        // on invalidated capture `raw` is null and the driver already freed it.
        if let Ok(driver) = driver::driver() {
            let mut raw = std::ptr::null_mut();
            // SAFETY: the capture is active on this stream, on this thread.
            let status = unsafe {
                driver.stream_end_capture(&self.capture_gate, self.stream.handle(), &mut raw)
            };
            if status == sys::CUDA_SUCCESS && !raw.is_null() {
                if raw == self.core.raw {
                    self.core.owned.store(true, Ordering::Release);
                } else {
                    // `raw` is a newly returned owned graph handle distinct from `self.core`.
                    destroy_later(raw, self.core.context.clone());
                }
            }
        }
    }
}

/// Destroys `raw`, a graph a capture ended with that nothing owns, on the release thread: a
/// capture's guard drops on its capturing thread, which `cuGraphDestroy` must not hold the
/// driver's resource lock on ([`crate::Background`]).
fn destroy_later(raw: Handle, context: PrimaryContext) {
    let raw = raw as usize;
    reclaim::defer(move |background| {
        if reclaim::discarding() {
            return Ok(());
        }
        driver::in_context(context.raw(), |driver| {
            let gate = enter_graph_driver_op(background, "cuGraphDestroy");
            driver.check(
                // SAFETY: the capture's end transferred the graph to this call, which destroys
                // it once.
                unsafe { driver.graph_destroy(gate.proof(), raw as Handle) },
                "cuGraphDestroy",
            )
        })
    });
}

/// Snapshot of a capturing stream's status, template graph, frontier nodes, and dependency edges.
struct CaptureEdges {
    status: sys::CUstreamCaptureStatus,
    graph: Handle,
    nodes: Vec<Handle>,
    edges: Vec<sys::CUgraphEdgeData>,
}

/// The stream's capture status and the graph being captured
/// (`cuStreamGetCaptureInfo_v3`).
fn capture_info(stream: &Stream) -> Result<(sys::CUstreamCaptureStatus, Handle)> {
    let info = capture_edges(stream)?;
    Ok((info.status, info.graph))
}

/// The stream's capture status, the graph being captured and the nodes the next operation
/// captured on the stream depends on (`cuStreamGetCaptureInfo_v3`).
fn capture_state(stream: &Stream) -> Result<(sys::CUstreamCaptureStatus, Handle, Vec<Handle>)> {
    let info = capture_edges(stream)?;
    Ok((info.status, info.graph, info.nodes))
}

/// As [`capture_state`], with the edge data each dependency gives the edge into the next
/// operation, one per node; empty when every one is the default.
///
/// The driver refuses a query that asks for a capture's dependencies without their edge data
/// when one of them carries non-default data (`CUDA_ERROR_LOSSY_QUERY`), as a programmatic
/// dependent launch's does, so the edge data is always asked for.
fn capture_edges(stream: &Stream) -> Result<CaptureEdges> {
    let driver = driver::driver()?;
    let mut status = 0;
    let mut id = 0u64;
    let mut graph: Handle = std::ptr::null_mut();
    let mut dependencies: *const Handle = std::ptr::null();
    let mut edge_data: *const sys::CUgraphEdgeData = std::ptr::null();
    let mut count = 0usize;
    driver.check(
        // SAFETY: the stream is live; each pointer addresses a local the
        // driver writes, and the dependency array is copied below while it is
        // valid.
        unsafe {
            (driver.stream_get_capture_info)(
                stream.handle(),
                &mut status,
                &mut id,
                &mut graph,
                &mut dependencies,
                &mut edge_data,
                &mut count,
            )
        },
        "cuStreamGetCaptureInfo_v3",
    )?;

    let nodes = if dependencies.is_null() || count == 0 {
        Vec::new()
    } else {
        // SAFETY: the driver states `count` node handles at `dependencies`, valid until the
        // next capture call on the stream, and they are copied here before any.
        unsafe { std::slice::from_raw_parts(dependencies, count) }.to_vec()
    };
    // A null edge-data array states default data for every dependency.
    let edges = if edge_data.is_null() || nodes.is_empty() {
        Vec::new()
    } else {
        // SAFETY: with a non-null array the driver states one edge datum per dependency, valid
        // as the dependency array is, and they are copied here before the next capture call.
        unsafe { std::slice::from_raw_parts(edge_data, nodes.len()) }.to_vec()
    };
    Ok(CaptureEdges {
        status,
        graph,
        nodes,
        edges,
    })
}

/// A node of a graph that streams are being captured into: a point of the capture that work
/// captured later, on any stream of the same capture, is ordered after ([`fence`], [`join`]),
/// or that an earlier point is ordered before ([`CaptureNode::precede`]).
///
/// A fence names an empty node, which orders its dependencies and does no work; a stream's
/// [`frontier`] names the nodes it captured last, kernels among them. The handle is valid while
/// the capture is in progress and in the template the capture ends with; it is used only during
/// the capture, on the capturing thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureNode {
    graph: Handle,
    node: Handle,
}

// SAFETY: the node is an immutable pair of driver handles, passed only to graph calls that the
// driver accepts from any thread.
unsafe impl Send for CaptureNode {}
// SAFETY: as for Send above.
unsafe impl Sync for CaptureNode {}

/// Ends what `stream` captured so far at one point: adds an empty node to the graph the stream
/// is being captured into, depending on every node the stream's next operation would depend on
/// and on `after`, and makes it the stream's only dependency, so every operation captured on the
/// stream from here on follows it (`cuGraphAddEmptyNode`, `cuStreamUpdateCaptureDependencies`).
///
/// Its edges are full dependencies: a programmatic dependent launch's early start does not reach
/// across a fence.
///
/// # Errors
///
/// [`Error::InvalidArgument`] for a stream that is not being captured or a node of `after` that
/// belongs to another capture's graph; the driver's refusal.
pub fn fence(stream: &Stream, after: &[CaptureNode]) -> Result<CaptureNode> {
    let (status, graph, mut dependencies) = capture_state(stream)?;
    if status != sys::CU_STREAM_CAPTURE_STATUS_ACTIVE {
        return Err(Error::invalid(format!(
            "a fence on a stream whose capture is in status {status}"
        )));
    }
    for earlier in after {
        if earlier.graph != graph {
            return Err(Error::invalid(
                "a fence after a node of another capture's graph",
            ));
        }
        if !dependencies.contains(&earlier.node) {
            dependencies.push(earlier.node);
        }
    }

    let driver = driver::driver()?;
    let mut node: Handle = std::ptr::null_mut();
    driver.check(
        // SAFETY: the graph is the one being captured, to which the driver allows adding nodes
        // during the capture; the dependency array holds `len` nodes of it, and the driver
        // writes the new node's handle to the local `node`.
        unsafe {
            (driver.graph_add_empty_node)(
                &mut node,
                graph,
                dependencies.as_ptr(),
                dependencies.len(),
            )
        },
        "cuGraphAddEmptyNode",
    )?;
    driver.check(
        // SAFETY: the stream is being captured into `graph`, of which `node` is a node; a null
        // edge-data array gives the edge default data.
        unsafe {
            (driver.stream_update_capture_dependencies)(
                stream.handle(),
                &mut node,
                std::ptr::null(),
                1,
                sys::CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            )
        },
        "cuStreamUpdateCaptureDependencies_v2",
    )?;
    Ok(CaptureNode { graph, node })
}

/// Resumes `stream`'s capture from `nodes`: the next operation captured on the stream depends on
/// exactly those nodes, whatever it captured since (`cuStreamUpdateCaptureDependencies`). Work
/// captured on one stream from two such points forms two branches of the graph, which only the
/// nodes between them order.
///
/// # Errors
///
/// [`Error::InvalidArgument`] for a stream that is not being captured, no node, or a node of
/// another capture's graph; the driver's refusal.
pub fn resume(stream: &Stream, nodes: &[CaptureNode]) -> Result<()> {
    let (status, graph, _) = capture_state(stream)?;
    if status != sys::CU_STREAM_CAPTURE_STATUS_ACTIVE {
        return Err(Error::invalid(format!(
            "a capture resumed on a stream whose capture is in status {status}"
        )));
    }
    if nodes.is_empty() || nodes.iter().any(|node| node.graph != graph) {
        return Err(Error::invalid(
            "a capture resumes from nodes of its own graph",
        ));
    }

    let mut handles: Vec<Handle> = nodes.iter().map(|node| node.node).collect();
    let driver = driver::driver()?;
    driver.check(
        // SAFETY: the stream is being captured into `graph`, of which every handle is a node; a
        // null edge-data array gives every edge default data.
        unsafe {
            (driver.stream_update_capture_dependencies)(
                stream.handle(),
                handles.as_mut_ptr(),
                std::ptr::null(),
                handles.len(),
                sys::CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            )
        },
        "cuStreamUpdateCaptureDependencies_v2",
    )
}

/// The nodes the next operation captured on `stream` would depend on: where the stream's captured
/// work stands, for a [`join`] of another stream of the capture to it
/// (`cuStreamGetCaptureInfo_v3`). Empty for a stream that is not being captured.
///
/// # Errors
///
/// The driver's refusal of the query.
pub fn frontier(stream: &Stream) -> Result<Vec<CaptureNode>> {
    let (status, graph, nodes) = capture_state(stream)?;
    if status != sys::CU_STREAM_CAPTURE_STATUS_ACTIVE {
        return Ok(Vec::new());
    }
    Ok(nodes
        .into_iter()
        .map(|node| CaptureNode { graph, node })
        .collect())
}

/// Orders the next operation captured on `stream` after `branch`, the [`frontier`] of another
/// stream of the capture that `stream` already waited for (`Stream::wait_event`), through one
/// empty node added now: among the stream's dependencies the empty node takes the place of the
/// branch's nodes, and every other dependency keeps its edge data
/// (`cuGraphAddEmptyNode`, `cuStreamUpdateCaptureDependencies`).
///
/// The kernel captured next then depends on the stream's own predecessor through the edge its
/// launch makes (programmatic for a programmatic dependent launch) and on the branch through the
/// empty node's full edge, instead of through a programmatic edge to the branch's kernel as well.
/// The order of execution is the same either way: the empty node ends once the branch's nodes
/// ended. In the decode graphs' kernel records, no kernel node with programmatic edges from two
/// or more kernels ever started before the last of them ended, while kernels with one such edge
/// mostly started ahead of their predecessor's end; the empty node, created after the stream's
/// own predecessor, leaves the joining kernel one programmatic edge.
///
/// Nothing changes when none of the branch's nodes is among the stream's dependencies (an
/// earlier join or a fence ordered them already) or when the stream is not being captured.
///
/// # Errors
///
/// [`Error::InvalidArgument`] for a node of `branch` of another capture's graph; the driver's
/// refusal.
pub fn join(stream: &Stream, branch: &[CaptureNode]) -> Result<()> {
    let CaptureEdges {
        status,
        graph,
        nodes: dependencies,
        edges,
    } = capture_edges(stream)?;
    if status != sys::CU_STREAM_CAPTURE_STATUS_ACTIVE || branch.is_empty() {
        return Ok(());
    }
    if branch.iter().any(|node| node.graph != graph) {
        return Err(Error::invalid(
            "a join of a branch of another capture's graph",
        ));
    }

    // The stream's dependencies apart from the branch's nodes, with their edge data.
    let joined = |node: &Handle| branch.iter().any(|ended| ended.node == *node);
    if !dependencies.iter().any(joined) {
        return Ok(());
    }
    let mut kept: Vec<Handle> = Vec::with_capacity(dependencies.len());
    let mut kept_edges: Vec<sys::CUgraphEdgeData> = Vec::with_capacity(dependencies.len());
    for (index, node) in dependencies.iter().enumerate() {
        if !joined(node) {
            kept.push(*node);
            kept_edges.push(edges.get(index).copied().unwrap_or_default());
        }
    }

    let driver = driver::driver()?;
    let ends: Vec<Handle> = branch.iter().map(|node| node.node).collect();
    let mut empty: Handle = std::ptr::null_mut();
    driver.check(
        // SAFETY: the graph is the one being captured, to which the driver allows adding nodes
        // during the capture; the dependency array holds `len` nodes of it, and the driver
        // writes the new node's handle to the local `empty`.
        unsafe { (driver.graph_add_empty_node)(&mut empty, graph, ends.as_ptr(), ends.len()) },
        "cuGraphAddEmptyNode",
    )?;

    // The empty node's edge into the next operation takes default data: a full dependency.
    kept.push(empty);
    kept_edges.push(sys::CUgraphEdgeData::default());
    driver.check(
        // SAFETY: the stream is being captured into `graph`, of which every handle is a node;
        // the edge-data array holds one datum per handle.
        unsafe {
            (driver.stream_update_capture_dependencies)(
                stream.handle(),
                kept.as_mut_ptr(),
                kept_edges.as_ptr(),
                kept.len(),
                sys::CU_STREAM_SET_CAPTURE_DEPENDENCIES,
            )
        },
        "cuStreamUpdateCaptureDependencies_v2",
    )
}

impl CaptureNode {
    /// Orders `later` after this node (`cuGraphAddDependencies`), whichever of the two was
    /// captured first: what a capture's streams can order only once both points exist.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] for nodes of two graphs; the driver's refusal. An edge that
    /// closes a cycle is refused at the latest when the graph is instantiated.
    pub fn precede(&self, later: &CaptureNode) -> Result<()> {
        if self.graph != later.graph {
            return Err(Error::invalid("an order between nodes of two graphs"));
        }

        let driver = driver::driver()?;
        driver.check(
            // SAFETY: both nodes belong to the live graph under capture, to which the driver
            // allows adding edges during the capture; a null edge-data array gives the edge
            // default data.
            unsafe {
                (driver.graph_add_dependencies)(
                    self.graph,
                    &self.node,
                    &later.node,
                    std::ptr::null(),
                    1,
                )
            },
            "cuGraphAddDependencies_v2",
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Condvar, Mutex};

    use super::enter_graph_driver_op;
    use crate::DeviceId;

    #[test]
    fn graph_driver_op_serializes_concurrent_ranks_and_defers_to_collective_submit() {
        crate::background::run(crate::Admission::Immediate, |background| {
            const RANKS: usize = 4;
            const ROUNDS: usize = 32;

            // 1. Multi-rank serialization under distinct per-device measurement windows:
            //    proves `lock_device_window(device) < GRAPH_DRIVER_LOCK < driver_gate` is acyclic and
            //    never stacks `active_b > 1` on `driver_gate` when 4 local ranks instantiate together.
            let active = Arc::new(AtomicUsize::new(0));
            let peak = Arc::new(AtomicUsize::new(0));
            let start = Arc::new(Barrier::new(RANKS + 1));

            let test_scope = crate::context::TestDeviceScope::new();
            std::thread::scope(|scope| {
                let mut workers = Vec::with_capacity(RANKS);
                for ordinal in 0..RANKS {
                    let active = Arc::clone(&active);
                    let peak = Arc::clone(&peak);
                    let start = Arc::clone(&start);
                    let worker_scope = test_scope.clone();
                    workers.push(background.spawn_scoped(
                        std::thread::Builder::new(),
                        scope,
                        move |background| {
                            let _entered = worker_scope.enter();
                            let device = DeviceId(ordinal as i32);
                            start.wait();
                            for _ in 0..ROUNDS {
                                let _window =
                                    crate::memory::private::lock_device_window(background, device);
                                let _op = enter_graph_driver_op(
                                    background,
                                    "cuGraphInstantiateWithFlags",
                                );
                                let now = active.fetch_add(1, Ordering::AcqRel) + 1;
                                peak.fetch_max(now, Ordering::AcqRel);
                                active.fetch_sub(1, Ordering::AcqRel);
                            }
                        },
                    ));
                }

                // Concurrent foreground Side-A `GroupHold(GraphSubmit)` interleaved across the same rounds.
                let serving = scope.spawn(move || {
                    start.wait();
                    for _ in 0..ROUNDS {
                        let _hold = crate::driver_gate::GroupHold::enter(
                            crate::driver_gate::GroupMode::GraphSubmit,
                        );
                    }
                });

                for worker in workers {
                    worker
                        .expect("the operating system starts a rank graph worker")
                        .join()
                        .expect("rank graph worker must not panic");
                }
                serving
                    .join()
                    .expect("serving collective thread must not panic");
            });
            assert_eq!(peak.load(Ordering::Acquire), 1);

            // 2. Foreground Side-A priority: while a live `GroupHold(GraphSubmit)` holds Side A, an
            //    incoming `enter_graph_driver_op` must wait cleanly without starving a second Side-A
            //    `graph_launch` entry, then proceed immediately once Side A exits.
            let state = Arc::new((Mutex::new(false), Condvar::new()));
            let graph_entered = Arc::new(AtomicBool::new(false));

            let submit_hold =
                crate::driver_gate::GroupHold::acquire(crate::driver_gate::GroupMode::GraphSubmit);
            let bg_state = Arc::clone(&state);
            let bg_entered = Arc::clone(&graph_entered);
            let bg = crate::background::spawn_immediate(move |background| {
                {
                    let mut ready = bg_state.0.lock().unwrap();
                    *ready = true;
                    bg_state.1.notify_all();
                }
                let _op = enter_graph_driver_op(background, "cuGraphInstantiateWithFlags");
                bg_entered.store(true, Ordering::Release);
            });

            {
                let mut ready = state.0.lock().unwrap();
                while !*ready {
                    ready = state.1.wait(ready).unwrap();
                }
            }
            // A second concurrent Side-A graph launch must not block while `GroupHold` is held,
            // and the background graph op must not have entered yet.
            let _nested_launch = crate::driver_gate::enter_graph_launch();
            let entered_while_side_a_held = graph_entered.load(Ordering::Acquire);
            drop(_nested_launch);
            drop(submit_hold);

            bg.join()
                .expect("background graph op must finish after Side A exits");
            assert!(!entered_while_side_a_held);
            assert!(graph_entered.load(Ordering::Acquire));
        })
    }
}
