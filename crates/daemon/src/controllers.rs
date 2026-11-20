//! The deployment's controllers on the leader daemon (`specs/design.md` §4.2, §8.1).
//!
//! A controller is an implementation of `uniserve::controller::Controller` a package registers
//! (`uniserve::register::controller`) under its name. The leader loads the deployment's module
//! into an instance of its own ([`registry::Registry`]), and runs one task per registered
//! controller: every `period` the task calls `tune` with the options that serve, and the
//! options it returns are the next package, which the node applies as an update whose revision
//! names the controller as its submitter ([`Output`], `Node::apply`). The options it changed
//! take its values; every other option keeps the value of the revision that serves when the
//! update is applied ([`merge`]), so submitters that change different options do not undo one
//! another. A controller reads the deployment's time series through `stats` ([`Host`], the
//! observation store's `stats` table).
//!
//! A controller's fields are soft state: they live as long as the instance. A change of the
//! deployment's module loads it again and starts its controllers anew; a trap ends the instance,
//! which is loaded again at the next period, as every package that traps after its commit is
//! (§8.4). Calls run one at a time: an update a controller submitted ends before its next call,
//! so the next call reads what the update did.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use registry::{
    Access, Budget, Handle, Handles, InterfaceBackend, ObjectEntry, Objects, Registry, ok_reply,
};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};
use uniserve::interface::Interface;
use uniserve::objects::{SeriesObject, StatsObject};
use uniserve::options::Options;

use crate::config::Config;
use crate::observation::{Stats, Store};
use crate::package::Package;

/// The interface a controller is registered under.
const CONTROLLER: &str = "Controller";

/// The methods of `Controller` in their declaration order.
const PERIOD: u32 = 0;
const TUNE: u32 = 1;

/// A submitter's options on their way to the node's apply: the configuration it read and the
/// one it returned, and where the node responds with the revision it converged to or why it did
/// not.
pub(crate) struct Output {
    /// The submitter's name, which the revision records: a controller's, or `dynamo` for the
    /// Dynamo sidecar's planner (`crate::sidecar`).
    pub(crate) submitter: String,
    pub(crate) input: Config,
    pub(crate) output: Config,
    pub(crate) done: oneshot::Sender<Result<u64, String>>,
}

/// Native `Stats` backend for controller instances: adopts read-only `Series` handles.
struct ControllerStats;

impl InterfaceBackend for ControllerStats {
    fn interface(&self) -> &'static str {
        <dyn StatsObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn StatsObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            // series(&mut self, name: &str) -> u32
            0 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                let handle = handles.adopt(
                    <dyn SeriesObject as Interface>::NAME,
                    ObjectEntry::Payload(Box::new(name)),
                    Access::Read,
                );
                ok_reply(&handle)
            }
            // metric(&mut self, ...)
            1 => ok_reply(&()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// Native `Series` backend for controller instances: reads quantiles and rates from `Stats`.
struct ControllerSeries(Stats);

impl InterfaceBackend for ControllerSeries {
    fn interface(&self) -> &'static str {
        <dyn SeriesObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn SeriesObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let name = handles
            .check(handle, self.interface(), Access::Read)
            .ok()
            .and_then(ObjectEntry::downcast_ref::<String>)
            .cloned();
        match method {
            0 => {
                let (window_ns, quantile): (u64, f64) = uniserve::abi::decode(input)?;
                let value = name
                    .and_then(|name| {
                        self.0
                            .series(&name)
                            .window(Duration::from_nanos(window_ns))
                            .quantile(quantile)
                    })
                    .unwrap_or(f64::NAN);
                ok_reply(&value)
            }
            1 => {
                let (window_ns,): (u64,) = uniserve::abi::decode(input)?;
                let value = name
                    .and_then(|name| {
                        self.0
                            .series(&name)
                            .window(Duration::from_nanos(window_ns))
                            .rate()
                    })
                    .unwrap_or(f64::NAN);
                ok_reply(&value)
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// The options a package reads ([`Options`]) of the deployment's configuration: the options of
/// the same names, the chunk being `scheduler_config.chunked_prefill_size`, and an option the
/// configuration leaves unset `0`, except the chunk, which unset is the step's whole token
/// budget.
pub(crate) fn options(config: &Config) -> Options {
    let budget = config.max_num_batched_tokens.map_or(0, count);

    Options {
        model: config.model.clone().unwrap_or_default(),
        max_model_len: config.max_model_len.map_or(0, NonZeroU32::get),
        max_num_batched_tokens: budget,
        max_running_requests: count(config.max_running_requests),
        chunked_prefill_size: config
            .scheduler_config
            .chunked_prefill_size
            .map_or(budget, count),
        tensor_parallel_size: count(config.tensor_parallel_size),
        data_parallel_size: count(config.data_parallel_size),
    }
}

/// A count of the configuration as the options carry it.
fn count(value: NonZeroUsize) -> u32 {
    u32::try_from(value.get()).unwrap_or(u32::MAX)
}

/// The configuration `config` with every option `output` changed of `input` at `output`'s
/// value: what a controller's returned options make of the configuration it read.
///
/// # Errors
///
/// An option a package cannot change (`model`) or a count it returned as zero.
fn take(config: &Config, input: &Options, output: &Options) -> Result<Config, String> {
    let mut next = config.clone();
    let positive = |name: &str, value: u32| {
        NonZeroUsize::new(value as usize).ok_or_else(|| format!("`{name}` is returned as 0"))
    };

    if output.model != input.model {
        return Err("`model` is the root package's: a controller does not change it".to_owned());
    }
    if output.max_model_len != input.max_model_len {
        next.max_model_len = NonZeroU32::new(output.max_model_len);
    }
    if output.max_num_batched_tokens != input.max_num_batched_tokens {
        next.max_num_batched_tokens = NonZeroUsize::new(output.max_num_batched_tokens as usize);
    }
    if output.max_running_requests != input.max_running_requests {
        next.max_running_requests = positive("max_running_requests", output.max_running_requests)?;
    }
    if output.chunked_prefill_size != input.chunked_prefill_size {
        next.scheduler_config.chunked_prefill_size = Some(positive(
            "chunked_prefill_size",
            output.chunked_prefill_size,
        )?);
    }
    if output.tensor_parallel_size != input.tensor_parallel_size {
        next.tensor_parallel_size = positive("tensor_parallel_size", output.tensor_parallel_size)?;
    }
    if output.data_parallel_size != input.data_parallel_size {
        next.data_parallel_size = positive("data_parallel_size", output.data_parallel_size)?;
    }
    Ok(next)
}

/// The deployment's module as the controllers call it: the instance of the module the current
/// revision builds, which every controller's task calls one call at a time.
struct Instance {
    /// What the module is built from; `None` for a deployment without a module.
    package: Option<proto::config::Package>,
    registry: Option<Registry>,
}

/// The controllers the leader runs.
pub(crate) struct Controllers {
    store: Store,
    current: watch::Sender<Arc<Package>>,
    outputs: mpsc::UnboundedSender<Output>,
    instance: Arc<Mutex<Instance>>,
    /// The running controllers' tasks, by name.
    tasks: tokio::sync::Mutex<BTreeMap<String, Task>>,
    /// Cancelled once every controller ended ([`Self::stop`]).
    ended: CancellationToken,
}

/// A running controller: what ends its task, and the task.
struct Task {
    cancel: CancellationToken,
    handle: tokio::task::JoinHandle<()>,
}

impl Controllers {
    /// The controllers of the deployment `current` serves, reading the time series of `store`
    /// and handing their options to `outputs`; none runs until [`Self::replace`] starts them.
    pub(crate) fn new(
        store: Store,
        current: Package,
        outputs: mpsc::UnboundedSender<Output>,
    ) -> Self {
        Self {
            store,
            current: watch::Sender::new(Arc::new(current)),
            outputs,
            instance: Arc::new(Mutex::new(Instance {
                package: None,
                registry: None,
            })),
            tasks: tokio::sync::Mutex::default(),
            ended: CancellationToken::new(),
        }
    }

    /// The package of the revision that serves from now on, as each change replaces it.
    pub(crate) fn subscribe(&self) -> watch::Receiver<Arc<Package>> {
        self.current.subscribe()
    }

    /// The package of the revision that serves.
    pub(crate) fn current(&self) -> Arc<Package> {
        Arc::clone(&self.current.borrow())
    }

    /// Makes `current` the deployment the controllers read from their next call on, and starts
    /// the controllers its module registers: the module is loaded again when what it is built
    /// from changed, and then its controllers start anew; otherwise they go on.
    pub(crate) async fn replace(&self, current: Package) {
        let package = current.config.package.clone();
        self.current.send_replace(Arc::new(current));

        let mut tasks = self.tasks.lock().await;
        let loaded = service::lock(&self.instance).package.clone();
        if loaded == package && !tasks.is_empty() {
            return;
        }
        for (_, task) in std::mem::take(&mut *tasks) {
            task.stop().await;
        }
        if self.ended.is_cancelled() {
            return;
        }

        let store = self.store.clone();
        let loading = package.clone();
        let loaded = tokio::task::spawn_blocking(move || load(loading.as_ref(), &store)).await;
        let registry = match loaded {
            Ok(Ok(registry)) => registry,
            Ok(Err(error)) => {
                warn!("the deployment's controllers do not run: {error}");
                None
            }
            Err(error) => {
                warn!("loading the deployment's controllers did not complete: {error}");
                None
            }
        };
        let names = registry
            .as_ref()
            .map(|registry| registry.keys(CONTROLLER))
            .unwrap_or_default();
        *service::lock(&self.instance) = Instance { package, registry };

        for name in names {
            info!(controller = name, "a controller starts");
            let cancel = CancellationToken::new();
            let handle = tokio::spawn(run(
                name.clone(),
                Arc::clone(&self.instance),
                self.store.clone(),
                self.current.subscribe(),
                self.outputs.clone(),
                cancel.clone(),
            ));
            tasks.insert(name, Task { cancel, handle });
        }
    }

    /// Ends every controller: the deployment comes down.
    pub(crate) async fn stop(&self) {
        self.ended.cancel();
        for (_, task) in std::mem::take(&mut *self.tasks.lock().await) {
            task.stop().await;
        }
    }
}

impl Task {
    /// Ends the controller between two calls and waits until it has.
    async fn stop(self) {
        self.cancel.cancel();
        if let Err(error) = self.handle.await {
            warn!("a controller's task did not end cleanly: {error}");
        }
    }
}

/// The registry of the module `package` builds, its controllers registered by its `main`;
/// `None` for a deployment without a module. Runs on a blocking thread: the module builds with
/// cargo and compiles.
fn load(
    package: Option<&proto::config::Package>,
    store: &Store,
) -> Result<Option<Registry>, String> {
    let Some(package) = package else {
        return Ok(None);
    };
    let module = crate::package::copy::module(package)?;
    let mut objects = Objects::new();
    objects.register_backend_service(ControllerStats, Access::Write);
    objects.register_backend(ControllerSeries(store.stats()));

    Registry::new(None, Some(&module), objects, Budget::DAEMON)
        .map(Some)
        .map_err(|error| error.to_string())
}

/// Calls method `method` of controller `name` on `arguments` in the shared instance, using
/// `Registry::reinstantiate_deployment` when a trap ended the deployment instance.
fn call<A: serde::Serialize, R: serde::de::DeserializeOwned>(
    instance: &Mutex<Instance>,
    _store: &Store,
    name: &str,
    method: u32,
    arguments: &A,
) -> Result<R, String> {
    let mut instance = service::lock(instance);
    let registry = instance
        .registry
        .as_mut()
        .ok_or("the deployment's module is not loaded")?;
    if registry.deployment_ended().is_some() {
        info!(
            controller = name,
            "the deployment's module trapped: re-instantiating via registry"
        );
        registry
            .reinstantiate_deployment()
            .map_err(|error| error.to_string())?;
    }

    registry
        .call(CONTROLLER, name, method, arguments)
        .map_err(|error| error.to_string())
}

/// The task of controller `name`: every period, `tune` with the options that serve, and the
/// options it returns submitted as the next package, until it is cancelled.
async fn run(
    name: String,
    instance: Arc<Mutex<Instance>>,
    store: Store,
    current: watch::Receiver<Arc<Package>>,
    outputs: mpsc::UnboundedSender<Output>,
    cancel: CancellationToken,
) {
    loop {
        // The period is read anew before every wait: a controller may change it.
        let period = {
            let (instance, store, name) = (Arc::clone(&instance), store.clone(), name.clone());
            tokio::task::spawn_blocking(move || {
                call::<_, Duration>(&instance, &store, &name, PERIOD, &())
            })
            .await
        };
        let period = match period {
            Ok(Ok(period)) if !period.is_zero() => period,
            Ok(Ok(_)) => {
                warn!(
                    controller = name,
                    "the controller's period is zero: it ends"
                );
                return;
            }
            Ok(Err(error)) => {
                warn!(controller = name, "the controller's period failed: {error}");
                Duration::from_secs(10)
            }
            Err(error) => {
                warn!(
                    controller = name,
                    "the controller's call did not complete: {error}"
                );
                return;
            }
        };
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(period) => {}
        }

        let input = Arc::clone(&current.borrow());
        let config = input.config.clone();
        let read = options(&config);
        let tuned = {
            let (instance, store, name) = (Arc::clone(&instance), store.clone(), name.clone());
            let read = read.clone();
            tokio::task::spawn_blocking(move || {
                call::<_, Option<Options>>(&instance, &store, &name, TUNE, &read)
            })
            .await
        };
        let returned = match tuned {
            Ok(Ok(Some(returned))) if returned != read => returned,
            Ok(Ok(_)) => continue,
            Ok(Err(error)) => {
                warn!(controller = name, "the controller's tune failed: {error}");
                continue;
            }
            Err(error) => {
                warn!(
                    controller = name,
                    "the controller's call did not complete: {error}"
                );
                return;
            }
        };
        let output = match take(&config, &read, &returned) {
            Ok(output) => output,
            Err(error) => {
                warn!(
                    controller = name,
                    "the controller's options are refused: {error}"
                );
                continue;
            }
        };

        let (done, response) = oneshot::channel();
        let sent = outputs.send(Output {
            submitter: name.clone(),
            input: config,
            output,
            done,
        });
        if sent.is_err() {
            return;
        }
        // The next call waits for this update to end, so it reads what the update did.
        let responded = tokio::select! {
            () = cancel.cancelled() => return,
            responded = response => responded,
        };
        match responded {
            Ok(Ok(revision)) => info!(
                controller = name,
                revision, "the controller's update converged"
            ),
            Ok(Err(reason)) => warn!(
                controller = name,
                "the controller's update did not converge: {reason}"
            ),
            Err(_) => return,
        }
    }
}

/// The configuration `output` makes of `current`: every option `output` changed of the
/// configuration its submitter read (`input`) takes `output`'s value, and every other option
/// keeps `current`'s, so the changes other submitters made since it read survive. An option the
/// output returns to its default is removed from `current`'s statement.
///
/// # Errors
///
/// Fails when a configuration has no TOML form, or the merged one does not read.
pub(crate) fn merge(input: &Config, output: &Config, current: &Config) -> anyhow::Result<Config> {
    let changed = proto::reload::changes(Some(input), output);
    let written: toml::Table = crate::config::printed(output)?.parse()?;
    let mut merged: toml::Table = crate::config::printed(current)?.parse()?;
    for change in changed {
        let value = value_at(&written, &change.path);
        set_at(&mut merged, &change.path, value);
    }
    let (config, _) = crate::config::parse(&toml::to_string(&merged)?)?;
    Ok(config)
}

/// The value at the option path `path` of `table`.
fn value_at(table: &toml::Table, path: &str) -> Option<toml::Value> {
    let mut parts = path.split('.');
    let mut value = table.get(parts.next()?)?;
    for part in parts {
        value = value.as_table()?.get(part)?;
    }
    Some(value.clone())
}

/// Sets the option at `path` of `table` to `value`, creating the tables on the way, or removes
/// it for `None` (the option at its default), with the tables it leaves empty.
fn set_at(table: &mut toml::Table, path: &str, value: Option<toml::Value>) {
    match path.split_once('.') {
        None => {
            match value {
                Some(value) => table.insert(path.to_owned(), value),
                None => table.remove(path),
            };
        }
        Some((head, rest)) => {
            if value.is_none() && !table.contains_key(head) {
                return;
            }
            let inner = table
                .entry(head.to_owned())
                .or_insert_with(|| toml::Value::Table(toml::Table::new()));
            if !inner.is_table() {
                *inner = toml::Value::Table(toml::Table::new());
            }
            if let toml::Value::Table(inner) = inner {
                set_at(inner, rest, value);
                if inner.is_empty() {
                    table.remove(head);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The options of a configuration read the options of the same names, an unset chunk as the
    /// step's budget; returned options change exactly the options that differ, the chunk in
    /// `scheduler_config`.
    #[test]
    fn returned_options_change_the_options_they_differ_in() {
        let config = Config {
            max_num_batched_tokens: NonZeroUsize::new(8192),
            ..Config::default()
        };
        let read = options(&config);
        assert_eq!(read.chunked_prefill_size, 8192);
        assert_eq!(read.tensor_parallel_size, 1);

        let returned = Options {
            chunked_prefill_size: 2048,
            ..read.clone()
        };
        let next = take(&config, &read, &returned).unwrap();
        assert_eq!(
            next.scheduler_config.chunked_prefill_size,
            NonZeroUsize::new(2048)
        );
        assert_eq!(next.max_num_batched_tokens, config.max_num_batched_tokens);
        assert_eq!(
            proto::reload::changes(Some(&config), &next)
                .iter()
                .map(|change| change.path.as_str())
                .collect::<Vec<_>>(),
            ["scheduler_config.chunked_prefill_size"]
        );

        let zero = Options {
            data_parallel_size: 0,
            ..read.clone()
        };
        assert!(take(&config, &read, &zero).is_err());
    }

    /// An option another submitter changed since a controller read survives the controller's
    /// change of another option.
    #[test]
    fn a_merge_keeps_what_others_changed_since() {
        let input = Config::default();
        let mut output = input.clone();
        output.scheduler_config.chunked_prefill_size = NonZeroUsize::new(1024);
        let mut current = input.clone();
        current.max_running_requests = NonZeroUsize::new(64).unwrap();

        let merged = merge(&input, &output, &current).unwrap();
        assert_eq!(
            merged.scheduler_config.chunked_prefill_size,
            NonZeroUsize::new(1024)
        );
        assert_eq!(merged.max_running_requests.get(), 64);
    }
}
