//! What the base answers a package: the embedder of an instance.

use uniserve::mesh::DeviceMesh;

/// One argument of an operator call to a kernel of the base, decoded from its
/// [`uniserve::abi::ArgEntry`].
#[derive(Clone, Debug, PartialEq)]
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

/// The base's side of an instance: what its embedder holds and answers. The engine's rank
/// answers tensors, kernels and checkpoints; the control thread answers request records and
/// time series. A function an embedder does not hold fails with the reason, and the package's
/// call fails with it.
///
/// Every handle is the embedder's ([`crate::Handles`]); the registry passes them through.
pub trait Host: Send + 'static {
    /// What a host that does not hold `function` answers.
    fn absent(&self, function: &str) -> String {
        format!("this part of the base answers no `{function}`")
    }

    /// A file of the checkpoint `checkpoint`.
    fn checkpoint_file(&mut self, checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        let _ = (checkpoint, name);
        Err(self.absent("checkpoint_file"))
    }

    /// The tensor `name` of the checkpoint as it stores it, this rank's part under `mesh`.
    fn checkpoint_tensor(
        &mut self,
        checkpoint: u32,
        name: &str,
        mesh: &DeviceMesh,
    ) -> Result<u32, String> {
        let _ = (checkpoint, name, mesh);
        Err(self.absent("checkpoint_tensor"))
    }

    /// The extents of `tensor`.
    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let _ = tensor;
        Err(self.absent("tensor_shape"))
    }

    /// The element type of `tensor` ([`uniserve::abi::dtype_code`]).
    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        let _ = tensor;
        Err(self.absent("tensor_dtype"))
    }

    /// A temporary of `shape` and `dtype`, whose storage the first kernel that writes it makes.
    fn tensor_temporary(&mut self, shape: &[u64], dtype: u32) -> Result<u32, String> {
        let _ = (shape, dtype);
        Err(self.absent("tensor_temporary"))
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

    /// Copies `from` into `to`.
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        let _ = (to, from);
        Err(self.absent("copy"))
    }

    /// Sums `tensor` over the group's ranks, in place.
    fn all_reduce(&mut self, tensor: u32) -> Result<(), String> {
        let _ = tensor;
        Err(self.absent("all_reduce"))
    }

    /// Gathers every rank's `send` into `receive`.
    fn all_gather(&mut self, send: u32, receive: u32) -> Result<(), String> {
        let _ = (send, receive);
        Err(self.absent("all_gather"))
    }

    /// Exchanges each rank's `send` into `receive`.
    fn all_to_all(&mut self, send: u32, receive: u32) -> Result<(), String> {
        let _ = (send, receive);
        Err(self.absent("all_to_all"))
    }

    /// The field `field` of the record of request `request` (`uniserve::base::RequestField`).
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
    /// (`uniserve::base::MetricKind`), `message` its name and labels.
    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let _ = (kind, message, value);
    }

    /// The field `field` of span `span`.
    fn span_field(&mut self, span: u64, field: u32) -> Vec<u8> {
        let _ = (span, field);
        Vec::new()
    }
}
