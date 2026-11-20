//! What the base serves a package: the base's side of every call a package makes to it.
//!
//! In a package's module the base functions are imports ([`crate::abi`]), which the base links
//! to a [`Host`]. A package compiled into the base itself, a built-in package, calls the same
//! functions natively: they reach the [`Host`] the base installed on the thread for the call it
//! made into the package ([`native::enter`]), and a registration reaches the registrar the base
//! installed while it runs the package's `register` ([`native::registering`]).

use crate::mesh::{Axis, DeviceMesh, Split};

/// Severity of a log record emitted by a package through [`crate::base::log`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Error = 1,
    Warn = 2,
    Info = 3,
    Debug = 4,
    Trace = 5,
}

impl Level {
    /// Decodes a wire severity code passed across the module boundary.
    pub const fn from_wire(level: u32) -> Option<Self> {
        match level {
            1 => Some(Self::Error),
            2 => Some(Self::Warn),
            3 => Some(Self::Info),
            4 => Some(Self::Debug),
            5 => Some(Self::Trace),
            _ => None,
        }
    }
}

/// One argument of an operator call to a kernel of the base, decoded from its
/// [`crate::abi::ArgEntry`]; a list of them is also what the base hands a module's kernel a call
/// in (`launch_arguments` of the `Kernel` interface).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum Argument {
    /// A tensor the kernel reads.
    Read(u32),
    /// A tensor the kernel writes.
    Write(u32),
    Float(f32),
    Integer(u64),
    /// A tensor the kernel makes: the kernel returns its handle, in the order of the outputs.
    Output,
    Text(String),
}

/// The base's side of an instance: what its embedder holds and serves. The engine's rank
/// serves tensors, kernels and checkpoints; the control thread serves request records and
/// time series. A function an embedder does not hold fails with the reason, and the package's
/// call fails with it.
///
/// Every handle is the embedder's; the registry passes them through.
pub trait Host: Send + 'static {
    /// What a host that does not hold `function` returns.
    fn absent(&self, function: &str) -> String {
        format!("this part of the base serves no `{function}`")
    }

    /// A file of the checkpoint `checkpoint`.
    fn checkpoint_file(&mut self, checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        let _ = (checkpoint, name);
        Err(self.absent("checkpoint_file"))
    }

    /// The tensor `name` of the checkpoint as it stores it, or this rank's part of it: along
    /// axis `axis`, the share `split` names (`crate::mesh::Split::range`), every other axis
    /// whole.
    fn checkpoint_tensor(
        &mut self,
        checkpoint: u32,
        name: &str,
        axis: u32,
        split: Split,
    ) -> Result<u32, String> {
        let _ = (checkpoint, name, axis, split);
        Err(self.absent("checkpoint_tensor"))
    }

    /// What a kernel of `operator` reads and writes of layer `layer` of the overwritten context
    /// whose present half is `present`, lent for the call in progress: the handles of the
    /// batch's offsets, lengths, blocks, checkpoints and checkpoint blocks and of the field's
    /// view of the pool, in that order (`crate::context::Field`).
    fn context_field(
        &mut self,
        present: u32,
        layer: u64,
        operator: &str,
    ) -> Result<Vec<u32>, String> {
        let _ = (present, layer, operator);
        Err(self.absent("context_field"))
    }

    /// Whether the checkpoint `checkpoint` stores a tensor named `name`.
    fn checkpoint_holds(&mut self, checkpoint: u32, name: &str) -> Result<bool, String> {
        let _ = (checkpoint, name);
        Err(self.absent("checkpoint_holds"))
    }

    /// This rank's place in the group of the block that computes the pipeline component
    /// `component` of the checkpoint `checkpoint`.
    fn checkpoint_mesh(&mut self, checkpoint: u32, component: &str) -> Result<DeviceMesh, String> {
        let _ = (checkpoint, component);
        Err(self.absent("checkpoint_mesh"))
    }

    /// The experts the slots of the routed block `block` hold, in slot order; empty for the
    /// checkpoint's order.
    fn expert_order(&mut self, block: &str) -> Vec<u32> {
        let _ = block;
        Vec::new()
    }

    /// The parts of the checkpoint's tensors that `parts` names, concatenated along their
    /// first axis: each a tensor by name and, along each axis its selection lists, the runs
    /// `(start, length)` of that axis in their order, every other axis whole.
    fn checkpoint_select(
        &mut self,
        checkpoint: u32,
        parts: &[crate::abi::Part],
    ) -> Result<u32, String> {
        let _ = (checkpoint, parts);
        Err(self.absent("checkpoint_select"))
    }

    /// The extents of `tensor`.
    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let _ = tensor;
        Err(self.absent("tensor_shape"))
    }

    /// The element type of `tensor` ([`crate::abi::dtype_code`]).
    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        let _ = tensor;
        Err(self.absent("tensor_dtype"))
    }

    /// A temporary of `shape` and `dtype`, whose storage the first kernel that writes it makes.
    fn tensor_temporary(&mut self, shape: &[u64], dtype: u32) -> Result<u32, String> {
        let _ = (shape, dtype);
        Err(self.absent("tensor_temporary"))
    }

    /// A tensor on the host of `shape` and `dtype` holding `bytes`, the elements in order, each
    /// little-endian: values a model computed on the host, which an operator moves to the device
    /// (`torch.tensor(values)`).
    fn tensor_host(&mut self, shape: &[u64], dtype: u32, bytes: &[u8]) -> Result<u32, String> {
        let _ = (shape, dtype, bytes);
        Err(self.absent("tensor_host"))
    }

    /// A tensor that lives as long as the model.
    fn tensor_new(&mut self, shape: &[u64], dtype: u32) -> Result<u32, String> {
        let _ = (shape, dtype);
        Err(self.absent("tensor_new"))
    }

    /// The package ended its hold of `tensor`.
    fn tensor_release(&mut self, tensor: u32) {
        let _ = tensor;
    }

    /// `tensor` viewed with the extents `shape`.
    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let _ = (tensor, shape);
        Err(self.absent("tensor_reshape"))
    }

    /// `len` entries of `tensor` along `axis` from `start`.
    fn tensor_narrow(
        &mut self,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let _ = (tensor, axis, start, len);
        Err(self.absent("tensor_narrow"))
    }

    /// Launches the base's kernel at `key` on `arguments`, and returns the handles of the
    /// tensors it made, one per [`Argument::Output`] in order.
    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        let _ = arguments;
        Err(format!("no kernel covers `{key}`"))
    }

    /// The kernel the module registered at `path` begins a call at `key`: what the base records
    /// and observes of the call begins. An error refuses the call.
    fn begin_call(&mut self, key: &str, path: &str) -> Result<(), String> {
        let _ = (key, path);
        Ok(())
    }

    /// The call [`Host::begin_call`] began ended. An error fails the call.
    fn end_call(&mut self, key: &str, path: &str) -> Result<(), String> {
        let _ = (key, path);
        Ok(())
    }

    /// Whether the call at `key` is computed by both sides of an update here: a call, in the
    /// paired forward of an update, of a function the update changed (`specs/design.md` §5.4).
    fn compares(&mut self, key: &str) -> bool {
        let _ = key;
        false
    }

    /// Lends the candidate side shadow outputs of the tensors `written`, each holding its
    /// tensor's bytes: the handles name the outputs until [`Host::restore`].
    fn lend(&mut self, written: &[u32]) -> Result<(), String> {
        let _ = written;
        Err(self.absent("lend"))
    }

    /// Gives the handles `written` their tensors back once the candidate ran.
    fn restore(&mut self, written: &[u32]) -> Result<(), String> {
        let _ = written;
        Err(self.absent("restore"))
    }

    /// Computes the call at `key` on `arguments` as the side the update replaces computes it,
    /// the reference, writing the tensors at the handles `written`: with the kernel the replaced
    /// side's module registers at the longest path covering the key, else with the base's. Then
    /// compares the shadow outputs the candidate wrote with what the reference wrote, and records
    /// the pair.
    fn compare(
        &mut self,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        let _ = (key, arguments, written);
        Err(self.absent("compare"))
    }

    /// The module of a kernel's source compiled with its constants, `message` being the
    /// `(Source, constants)` pair [`crate::compute::module`] encodes: the handle a launch names.
    fn module(&mut self, message: &[u8]) -> Result<u32, String> {
        let _ = message;
        Err(self.absent("module"))
    }

    /// Launches the module `module` over `grid` with `arguments`, in the kernel's parameter
    /// order.
    fn launch(
        &mut self,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        let _ = (module, grid, arguments);
        Err(self.absent("launch"))
    }

    /// The operator call `key` of a built-in package, whose typed arguments lie at `typed`
    /// and whose entries are `arguments`: a kernel registered natively at the longest path
    /// takes the typed arguments, and otherwise the base's kernel launches ([`Host::call`]).
    /// The base's registry of built-in packages overrides it; a host that holds no such
    /// registry launches its own kernels.
    fn call_operator(
        &mut self,
        key: &str,
        typed: usize,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        let _ = typed;
        self.call(key, arguments)
    }

    /// Copies `from` into `to`.
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        let _ = (to, from);
        Err(self.absent("copy"))
    }

    /// Sums `tensor` over the ranks of `axis`, in place.
    fn all_reduce(&mut self, axis: Axis, tensor: u32) -> Result<(), String> {
        let _ = (axis, tensor);
        Err(self.absent("all_reduce"))
    }

    /// Gathers the `send` of every rank of `axis` into `receive`.
    fn all_gather(&mut self, axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        let _ = (axis, send, receive);
        Err(self.absent("all_gather"))
    }

    /// Exchanges each rank's `send` with every rank of `axis` into `receive`.
    fn all_to_all(&mut self, axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        let _ = (axis, send, receive);
        Err(self.absent("all_to_all"))
    }

    /// Rank `root`'s `tensor` on every rank of `axis`: the handle of `tensor` on `root`, of a new
    /// tensor holding `root`'s elements on every other rank.
    fn broadcast(&mut self, axis: Axis, tensor: u32, root: u32) -> Result<u32, String> {
        let _ = (axis, tensor, root);
        Err(self.absent("broadcast"))
    }

    /// Starts exchanging `send` with every rank of `axis` into `receive` beside the forward: the
    /// handle of the work in flight.
    fn start_all_to_all(&mut self, axis: Axis, send: u32, receive: u32) -> Result<u32, String> {
        let _ = (axis, send, receive);
        Err(self.absent("start_all_to_all"))
    }

    /// Starts delivering rows `first..first + count` of this rank's `own` rows of `gathered` to
    /// every rank of `axis`, and theirs here: the handle of the work in flight.
    fn start_gather_rows(
        &mut self,
        axis: Axis,
        gathered: u32,
        own: u64,
        (first, count): (u64, u64),
    ) -> Result<u32, String> {
        let _ = (axis, gathered, own, first, count);
        Err(self.absent("start_gather_rows"))
    }

    /// Orders the forward after the work `work` started along `axis`.
    fn wait(&mut self, axis: Axis, work: u32) -> Result<(), String> {
        let _ = (axis, work);
        Err(self.absent("wait"))
    }

    /// Captures, on every rank of the runner's group, the model's function at the shape of the
    /// bucket `bucket` encodes (`crate::schedule::Bucket`): the handle of the graph a replay
    /// names. A shape the base did not prepare is refused.
    fn capture(&mut self, bucket: &[u8]) -> Result<u32, String> {
        let _ = bucket;
        Err(self.absent("capture"))
    }

    /// Replays the graph `graph` on the batch `batch` of the step being run.
    fn replay(&mut self, graph: u32, batch: u32) -> Result<(), String> {
        let _ = (graph, batch);
        Err(self.absent("replay"))
    }

    /// Executes the function the call `call` encodes (`crate::model::Call`) on the batch
    /// `batch` of the step being run, every kernel launched now.
    fn execute(&mut self, call: &[u8], batch: u32) -> Result<(), String> {
        let _ = (call, batch);
        Err(self.absent("execute"))
    }

    /// The field `field` of the record of request `request` (`crate::base::RequestField`).
    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let _ = (request, field);
        0
    }

    /// The output `name` of the last step of request `request`.
    fn request_output(&mut self, request: u64, name: &str) -> Vec<f32> {
        let _ = (request, name);
        Vec::new()
    }

    /// The extra field `name` the handler stored with request `request`.
    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        let _ = (request, name);
        None
    }

    /// The base's clock: nanoseconds since the UNIX epoch.
    fn now(&mut self) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
            })
    }

    /// The names a request may name the served model by, the served model name first.
    fn models(&mut self) -> Vec<String> {
        Vec::new()
    }

    /// What the base serves a video model with, as JSON; empty for any other model.
    fn capabilities(&mut self) -> Vec<u8> {
        Vec::new()
    }

    /// The message of the options that serve.
    fn queue_options(&mut self) -> Vec<u8> {
        Vec::new()
    }

    /// The positions request `request` reads next that group `group` holds.
    fn group_hit(&mut self, group: u32, request: u64) -> u32 {
        let _ = (group, request);
        0
    }

    /// The handle of the time series `name`.
    fn series(&mut self, name: &str) -> u32 {
        let _ = name;
        0
    }

    /// The `quantile` of the series `series` over its last `window_ns`.
    fn series_quantile(&mut self, series: u32, window_ns: u64, quantile: f64) -> f64 {
        let _ = (series, window_ns, quantile);
        f64::NAN
    }

    /// The rate per second of the counter `series` over its last `window_ns`.
    fn series_rate(&mut self, series: u32, window_ns: u64) -> f64 {
        let _ = (series, window_ns);
        f64::NAN
    }

    /// A metric the package recorded: `kind` is a counter, a gauge or a histogram
    /// (`crate::base::MetricKind`), `message` its name and labels.
    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let _ = (kind, message, value);
    }

    /// A structured log record emitted by the package.
    fn log(&mut self, level: Level, message: &str) {
        let _ = (level, message);
    }

    /// The field `field` of span `span`.
    fn span_field(&mut self, span: u64, field: u32) -> Vec<u8> {
        let _ = (span, field);
        Vec::new()
    }

    /// A function of the package that a probed copy of its module brackets entered (`exit`
    /// false) or returned: `function` is its position in the list of functions the copy was
    /// made for (`registry::Module::probed`). On the control thread the base reads its clock;
    /// on a rank, inside `forward`, it launches the `range_marker` operator, which a capture
    /// records with the graph.
    fn probe(&mut self, function: u32, exit: bool) {
        let _ = (function, exit);
    }
}

/// The base's side of a caller that reads nothing of the base, such as the daemon's calls of a
/// processor's `render` and `parse`: every function reports that it is absent.
impl Host for () {}

/// The native transport: a built-in package's calls to the base, on the thread the base called
/// it on.
#[cfg(not(target_arch = "wasm32"))]
pub mod native {
    use std::cell::Cell;

    use super::Host;
    use crate::abi::Dispatch;
    use crate::{Error, Result};

    /// What receives a built-in package's registrations: the interface, the key, the
    /// implementation and its dispatch.
    pub type Registrar = dyn FnMut(&str, &str, usize, Dispatch);

    thread_local! {
        static HOST: Cell<Option<*mut dyn Host>> = const { Cell::new(None) };
        static REGISTRAR: Cell<Option<*mut Registrar>> = const { Cell::new(None) };
    }

    /// Runs `call` with `host` serving the base functions it reaches on this thread.
    pub fn enter<R>(host: &mut dyn Host, call: impl FnOnce() -> R) -> R {
        // SAFETY: the pointer's lifetime is erased for the duration of `call`, after which the
        // previous host is restored; nothing keeps it past that.
        let host: *mut dyn Host =
            unsafe { std::mem::transmute::<*mut dyn Host, *mut dyn Host>(host) };
        let previous = HOST.with(|cell| cell.replace(Some(host)));
        let result = call();
        HOST.with(|cell| cell.set(previous));
        result
    }

    /// Runs `register`, a built-in package's registration, with `registrar` receiving every
    /// registration it makes on this thread.
    pub fn registering<R>(
        registrar: &mut (dyn FnMut(&str, &str, usize, Dispatch) + '_),
        register: impl FnOnce() -> R,
    ) -> R {
        // SAFETY: as for `enter`: the registrar's lifetime is erased for the duration of
        // `register`, after which the previous registrar is restored.
        let registrar: *mut Registrar = unsafe {
            std::mem::transmute::<*mut (dyn FnMut(&str, &str, usize, Dispatch) + '_), *mut Registrar>(
                registrar,
            )
        };
        let previous = REGISTRAR.with(|cell| cell.replace(Some(registrar)));
        let result = register();
        REGISTRAR.with(|cell| cell.set(previous));
        result
    }

    /// The error of a base function called where no base serves.
    fn outside(function: &str) -> Error {
        Error::new(format!(
            "uniserve::base::{function} is served by the base, which entered no call on this \
             thread"
        ))
    }

    /// `serve` of the host installed on this thread.
    ///
    /// # Errors
    ///
    /// No host is installed: the function `function` is called outside a call of the base.
    pub(crate) fn with<R>(function: &str, serve: impl FnOnce(&mut dyn Host) -> R) -> Result<R> {
        let host = HOST.with(Cell::get).ok_or_else(|| outside(function))?;

        // SAFETY: `enter` installed the host for the call in progress on this thread, which
        // holds it exclusively; the base functions do not nest.
        Ok(serve(unsafe { &mut *host }))
    }

    /// `serve` of the installed host, for a base function that cannot fail: a refusal ends
    /// the package's call, as a trap ends a module's.
    pub(crate) fn expect<R>(
        function: &str,
        serve: impl FnOnce(&mut dyn Host) -> std::result::Result<R, String>,
    ) -> R {
        match with(function, serve) {
            Ok(Ok(value)) => value,
            Ok(Err(refusal)) => panic!("uniserve::base::{function}: {refusal}"),
            Err(error) => panic!("{error}"),
        }
    }

    /// A registration of a built-in package, received by the installed registrar.
    pub(crate) fn register(interface: &str, key: &str, entry: usize, dispatch: Dispatch) {
        let registrar = REGISTRAR.with(Cell::get);
        match registrar {
            // SAFETY: `registering` installed the registrar for the registration in progress.
            Some(registrar) => unsafe { (*registrar)(interface, key, entry, dispatch) },
            None => panic!(
                "{interface} at `{key}` is registered outside the base's registration of a \
                 built-in package"
            ),
        }
    }
}
