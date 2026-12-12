//! The kernels of a model's modules as the base calls them: the deployment's module over the
//! built-in packages' module, instantiated for the base's own calls of operators.
//!
//! Every device computation the base performs is a call of an operator (`ops::call`): a strided
//! copy, a cast or an elementwise function of its tensor library, a runner's commit of a step's
//! tokens, an acceptance of drafts. No kernel of the base computes it. A computation in progress
//! enters the kernels of the model it computes with (`ops::packages::enter`), and each call
//! resolves its kernel at the most specific path registered in those modules, as the model's own
//! calls do in the model's instance. A kernel edited in a package is therefore a change of module,
//! which a generation takes, whichever side of the module boundary calls it. The kernels of the
//! base's own accounts (a step's inputs, its commit, the entries and recurrent states a commit
//! moves: `hlse::kernel::RESERVED`) are the built-in kernel library's alone, since they are lent
//! every request slot's progress and the whole arena writable: the registry refuses any other
//! registration at their paths.
//!
//! The instance is the model's modules', of its own: a call the base makes from inside one of the
//! model's calls (a host object copying between tensors while the model computes) runs in this
//! instance while the model's is busy, so no instance is entered twice. The operands of a call
//! are lent to the kernel as tensors over the caller's memory for the call alone, and the kernel
//! writes the tensors it is lent in place: it makes none. A query the base asks about the kernels
//! (`hlse::kernel::Query`, [`Kernels::answer`]) is answered in the same instance on the host,
//! with a value: it lends no tensor and launches nothing.
//!
//! A diagnostic comparison forward compares a call of a
//! function the update changed as the model's instance compares its own calls
//! (`host::Compare::lend_compare`): the candidate writes shadow outputs, and the reference is
//! the kernels of the model the update replaces, or the call's own kernel launched again under
//! the kept generation for an update that keeps the model.

use std::cell::RefCell;
use std::sync::Arc;

use hlse::kernel::{Query, methods as kernel_methods};
use registry::{Access, Argument, Budget, Module, Registry};
use service::lock;

use super::host::{self, Files, Replaced, Runtime};
use super::{Loaded, LoadedState, refused};
use platform::Background;

thread_local! {
    /// The instances this thread is inside a call of a package's kernel of, the base having made
    /// the call: a kernel that reached the base's operators again from inside would enter its own
    /// instance twice, while a call into another instance (the serving side's, measuring a
    /// compared call) computes there.
    static CALLING: RefCell<Vec<*const Loaded>> = const { RefCell::new(Vec::new()) };
}

/// The kernels of a generation's modules, in the instance the base's calls resolve in
/// ([`ops::Packages`]).
pub(crate) struct Kernels {
    loaded: Arc<Loaded>,
    builtins: Module,
    module: Option<Module>,
}

impl Kernels {
    /// The kernels of the deployment's `module` over the built-in packages' `builtins`.
    ///
    /// # Errors
    ///
    /// A module that does not instantiate.
    pub(crate) fn new(builtins: &Module, module: Option<&Module>) -> weights::Result<Self> {
        let store = Arc::new(crate::stats::Store::new());
        let (objects, host) = super::host::runtime_objects(
            Runtime::new(Files::default()),
            &store,
            Arc::new(registry::Unreachable),
        );
        let registry =
            Registry::with_builtins(builtins, module, objects, Budget::MODEL).map_err(refused)?;
        // The instance opens no model: its one use is the kernels and answers it registers.
        Ok(Self {
            loaded: Arc::new(Loaded::new(registry, host, 0)),
            builtins: builtins.clone(),
            module: module.cloned(),
        })
    }

    /// Creates an independent [`Kernels`] instance over the same compiled modules with its own
    /// Wasm store and runtime mutex, preserving `taken_down` entries and any diagnostic
    /// comparison reference. Keeps background capture/planning threads completely disjoint from
    /// serving worker Wasm locks.
    ///
    /// # Errors
    ///
    /// A module that does not instantiate.
    pub(crate) fn clone_instance(&self) -> weights::Result<Self> {
        let (taken_down, replaced) = {
            let loaded = lock(&self.loaded.0);
            let taken_down = loaded.registry.taken_down().to_vec();
            let replaced = lock(&loaded.host).compare().replaced_weak();
            (taken_down, replaced)
        };
        let store = Arc::new(crate::stats::Store::new());
        let mut runtime = Runtime::new(Files::default());
        if let Some(replaced) = replaced.and_then(|weak| weak.upgrade()) {
            runtime.replace(Some(&replaced));
        }
        let (objects, host) =
            super::host::runtime_objects(runtime, &store, Arc::new(registry::Unreachable));
        let mut registry =
            Registry::with_builtins(&self.builtins, self.module.as_ref(), objects, Budget::MODEL)
                .map_err(refused)?;
        for (interface, key) in &taken_down {
            registry.take_down(interface, key);
        }
        Ok(Self {
            loaded: Arc::new(Loaded::new(registry, host, 0)),
            builtins: self.builtins.clone(),
            module: self.module.clone(),
        })
    }

    /// The kernels of a generation that replaces `serving`'s, whose compared calls take their
    /// references there.
    pub(crate) fn replaces(&self, serving: &Kernels) {
        let replaced = Some(Arc::clone(&serving.loaded) as Arc<dyn Replaced>);
        let loaded = lock(&self.loaded.0);
        lock(&loaded.host).replace(replaced.as_ref());
    }

    #[cfg(test)]
    pub(super) fn loaded(&self) -> &Arc<Loaded> {
        &self.loaded
    }

    /// The answer to the query `Q` from the kernel registered at the most specific path covering
    /// `Q::KERNEL` (`hlse::kernel::Kernel::query`): a value the kernel decides on the host,
    /// launching nothing and lending no tensor.
    ///
    /// # Errors
    ///
    /// No module registers a kernel at `Q::KERNEL` or above it, the kernel does not answer
    /// `Q::NAME`, or the kernel's refusal.
    pub(crate) fn query<Q: Query>(&self, arguments: &Q::Args) -> Result<Q::Answer, String> {
        let mut loaded = lock(&self.loaded.0);
        if loaded
            .registry
            .covering(kernel_methods::NAME, Q::KERNEL)
            .is_none()
        {
            return Err(format!(
                "no package registers a kernel at `{}` or any path above it",
                Q::KERNEL
            ));
        }
        let encoded = hlse::abi::encode(arguments).map_err(|error| error.to_string())?;
        let raw = loaded
            .registry
            .call::<_, Option<Vec<u8>>>(
                kernel_methods::NAME,
                Q::KERNEL,
                kernel_methods::QUERY,
                &(Q::NAME, encoded),
            )
            .map_err(|error| error.to_string());

        // A deployment module that trapped is instantiated again, so the next call finds it whole.
        if loaded.registry.deployment_ended().is_some() {
            loaded
                .registry
                .reinstantiate_deployment()
                .map_err(|error| error.to_string())?;
        }
        let Some(bytes) = raw? else {
            return Err(format!(
                "kernel `{}` does not answer query `{}`",
                Q::KERNEL,
                Q::NAME
            ));
        };
        hlse::abi::decode(&bytes).map_err(|error| error.to_string())
    }
}

impl ops::Packages for Kernels {
    fn launch(
        &self,
        key: &str,
        arguments: &[ops::Argument<'_>],
        extents: Option<&dyn ops::Extents>,
    ) -> ops::Result<String> {
        let refused = |reason: String| ops::Error::Unsupported {
            operation: "a package's kernel the base calls",
            reason,
        };
        let instance = Arc::as_ptr(&self.loaded);
        if CALLING.with(|calling| calling.borrow().contains(&instance)) {
            return Err(refused(format!(
                "`{key}` was called from inside a kernel of the same instance the base called, \
                 which computes over the tensors it is lent and calls no operator of the base"
            )));
        }
        struct CallingGuard;
        impl Drop for CallingGuard {
            fn drop(&mut self) {
                CALLING.with(|calling| {
                    calling.borrow_mut().pop();
                });
            }
        }
        CALLING.with(|calling| calling.borrow_mut().push(instance));
        let _calling = CallingGuard;
        let launched = {
            let mut loaded = lock(&self.loaded.0);
            launch(&mut loaded, key, arguments, extents)
        };
        drop(_calling);
        let (path, post) = launched.map_err(refused)?;
        if let Some(post) = post {
            post().map_err(refused)?;
        }
        Ok(path)
    }
}

/// Launches the kernel at `key` of `loaded`'s registry over `arguments`, each operand lent as a
/// tensor over the caller's memory for the call alone, `extents` stating what the call writes of
/// its written tensors when it writes part of them; returns the path the kernel is registered at.
fn launch(
    loaded: &mut LoadedState,
    key: &str,
    arguments: &[ops::Argument<'_>],
    extents: Option<&dyn ops::Extents>,
) -> Result<(String, Option<host::PostCompare>), String> {
    let path = loaded
        .registry
        .covering("Kernel", key)
        .ok_or_else(|| format!("no package registers a kernel at `{key}` or any path above it"))?;

    // The operands are tensors of the device the call computes on, or meta tensors at their
    // addresses under a profile run, which fold into its launches' fingerprints as the GPU's do.
    let device = match ops::compute::device().map_err(|error| error.to_string())? {
        Some(gpu) => ops::cuda(gpu.0 as usize),
        None => ops::meta(),
    };
    let computed = super::with_lending(loaded, |loaded| {
        let host = Arc::clone(&loaded.host);
        let mut written = Vec::new();
        let listed = {
            let mut host = lock(&host);
            // The operands are lent to the module instance whose kernel covers `key`.
            let handles = loaded.registry.objects_for("Kernel", key).handles_mut();
            let mut lend = |operand: &ops::Operand, access: Access| -> Result<u32, String> {
                // SAFETY: the caller's operand addresses memory that stays valid for the call,
                // which the kernel computes over before the lending ends when this scope exits.
                let tensor =
                    unsafe { ops::lent(operand, &device) }.map_err(|error| error.to_string())?;
                Ok(host.lend(handles, tensor, access))
            };
            let mut listed = Vec::with_capacity(arguments.len());
            for argument in arguments {
                listed.push(match argument {
                    ops::Argument::Read(operand) => Argument::Read(lend(operand, Access::Read)?),
                    ops::Argument::Write(operand) => {
                        let handle = lend(operand, Access::Write)?;
                        written.push(handle);
                        Argument::Write(handle)
                    }
                    ops::Argument::Integer(value) => Argument::Integer(*value),
                    ops::Argument::Float(value) => Argument::Float(*value),
                    ops::Argument::Text(text) => Argument::Text(text.clone()),
                });
            }
            listed
        };

        compute(loaded, key, &listed, (&written, extents))
    });

    // A deployment module that trapped is instantiated again, so the next call finds it whole.
    if loaded.registry.deployment_ended().is_some() {
        loaded
            .registry
            .reinstantiate_deployment()
            .map_err(|error| error.to_string())?;
    }
    computed.map(|deferred| (path, deferred))
}

/// Computes the kernel at `key` over the lent `arguments`, whose tensors `written` the call
/// writes: by the kernel alone, or, in a diagnostic forward that compares the call, by the candidate
/// over shadow outputs and then by the reference over the tensors themselves. A call whose
/// `extents` state that it writes part of its tensors is compared on those parts alone, which
/// its arguments' values name before the candidate runs.
pub(super) fn compute(
    background: &Background, loaded: &mut LoadedState,
    key: &str,
    arguments: &[Argument],
    (written, extents): (&[u32], Option<&dyn ops::Extents>),
) -> Result<Option<host::PostCompare>, String> {
    let compare = lock(&loaded.host).compare();
    let compares = compare.compares(key);
    let lent = match compares {
        true => host::compare_parts(written, extents).and_then(|parts| {
            let mut host = lock(&loaded.host);
            let handles = loaded.registry.objects_mut().handles_mut();
            compare.lend_compare(background, &mut host, handles, (written, &[]), &parts)
        }),
        false => Ok(()),
    };

    // A candidate whose lend or launch fails refuses the update without abandoning the forward:
    // the reference runs over the real tensors all the same (`Compare::refuse_call`).
    let candidate = lent.and_then(|()| {
        let made = loaded
            .registry
            .call::<_, Vec<u32>>(
                kernel_methods::NAME,
                key,
                kernel_methods::LAUNCH_ARGUMENTS,
                &arguments,
            )
            .map_err(|error| error.to_string())?;
        match made.is_empty() {
            true => Ok(()),
            false => Err(format!(
                "`{key}` made {} tensors, and a kernel the base calls writes those it is lent",
                made.len()
            )),
        }
    });
    if !compares {
        return candidate.map(|()| None);
    }

    let mut host = lock(&loaded.host);
    let handles = loaded.registry.objects_mut().handles_mut();
    compare.restore_compare(&host, handles, written)?;
    if !compare.reruns() {
        return match candidate {
            Ok(()) => compare
                .prepare_compare_call(&mut host, handles, key, arguments, written)
                .map(Some),
            Err(reason) => compare
                .refuse_call(&mut host, handles, key, arguments, &reason)
                .map(|()| None),
        };
    }
    drop(host);

    // An update that keeps the model computes the reference by the call's own kernel launched
    // again over the real tensors, under the kept generation, whose modules it replaces.
    struct KeepGuard(bool);
    impl Drop for KeepGuard {
        fn drop(&mut self) {
            if self.0 {
                let _ = ops::comparison::keep(false);
            }
        }
    }
    ops::comparison::keep(true).map_err(|error| error.to_string())?;
    let mut keep = KeepGuard(true);
    let reference = loaded
        .registry
        .call::<_, Vec<u32>>(
            kernel_methods::NAME,
            key,
            kernel_methods::LAUNCH_ARGUMENTS,
            &arguments,
        )
        .map(drop)
        .map_err(|error| error.to_string());
    keep.0 = false;
    ops::comparison::keep(false).map_err(|error| error.to_string())?;
    let host = lock(&loaded.host);
    let handles = loaded.registry.objects().handles();
    compare.prepare_rerun_call(&host, handles, key, written, (candidate, reference))
}
