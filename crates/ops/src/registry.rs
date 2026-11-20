//! Operators, the kernels packages register for them, and the call that resolves one by its path
//! (`specs/design.md` §5.1).
//!
//! An operator is a name and the arguments of one call ([`Op`]); a kernel is one
//! implementation of it on a device ([`Kernel`]). A package registers its kernels in a
//! [`Registry`] at paths under the operator's name, and a model calls [`call`]: the call's key is
//! the operator's name followed by the path its arguments specialize on ([`Op::key`]), and
//! the kernel registered at the most specific path that covers the key computes it. At one path a
//! later registration replaces an earlier one, so a package registered after the built-in kernels
//! covers them where it registers.
//!
//! A kernel's `launch` compiles its source through the cache ([`crate::compute::module`]) and
//! launches the module ([`crate::compute::launch`]). The registry a call resolves in is the
//! generation's that the installed context holds, so two registries switch at a step boundary
//! with the generations that carry them.

use std::any::Any;
use std::collections::HashMap;
use std::sync::Arc;

use crate::context::{self, Context};
use crate::{Error, Result, profiler};

/// The identity a launch table names a kernel of the deployment's module by
/// ([`end_call`]): the module's instance resolved the call, so the registry of a generation holds
/// no entry for it.
pub const PACKAGE: &str = "package";

/// An operator: its name and the arguments of one call.
pub trait Op: 'static {
    /// The operator's name, the first segment of its kernels' keys.
    const NAME: &'static str;

    /// The tensors and values of one call. A call's arguments are cloned when two kernels compute
    /// the same call, as an update's comparison does, and the tensors it writes are marked
    /// (`#[derive(ops::Args)]`, `#[written]`) so the comparison lends the second kernel others.
    type Args<'a>: Args;

    /// The path under [`Self::NAME`] one call resolves its kernel at: what the operator's kernels
    /// specialize on, such as the phase of an attention or the element type of a weight. `NAME`
    /// and this path, joined by `/`, are the call's whole key; an operator that does not
    /// specialize returns nothing and its key is its name.
    fn key(_arguments: &Self::Args<'_>) -> String {
        String::new()
    }
}

/// The arguments of an operator's call: the tensors it writes.
///
/// Derived (`#[derive(ops::Args)]`) with every output, and every operand the call updates in
/// place, marked `#[written]`: a kernel's launch writes exactly those, so two kernels compute one
/// call on the same inputs when the second is lent other tensors in their place.
pub trait Args: Clone {
    /// Every tensor the call writes, in field order.
    fn written(&mut self) -> Vec<&mut crate::Operand>;
}

/// An implementation of the operator `O` on a device.
pub trait Kernel<O: Op>: Send + Sync + 'static {
    /// Computes the operator on `arguments`: checks them, compiles the source it launches for the
    /// constants they fix, and launches it.
    ///
    /// # Errors
    ///
    /// Arguments the kernel does not compute, a module the cache does not hold, or a launch's
    /// failure.
    fn launch(&self, arguments: O::Args<'_>) -> Result<()>;
}

/// One registration: the kernel, type-erased, and what it is.
struct Registration {
    /// What registered it and which implementation it is: two registrations of the same
    /// implementation at the same path state the same text, so a call whose kernel kept its
    /// text kept its kernel.
    identity: String,
    /// The kernel as `Arc<dyn Kernel<O>>` of its operator `O`.
    kernel: Box<dyn Any + Send + Sync>,
}

/// The kernels registered for every operator, by their full paths.
#[derive(Default)]
pub struct Registry {
    kernels: HashMap<String, Registration>,
}

impl Registry {
    /// A registry that holds no kernel.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers `kernel` of `package` for operator `O` at `path` under the operator's name
    /// (`""` registers at the name). A registration at a path covers every key below it, and
    /// one at a path another holds replaces that one.
    pub fn kernel<O: Op, K: Kernel<O>>(&mut self, package: &str, path: &str, kernel: K) {
        let full = join(O::NAME, path);
        let identity = format!("{package}:{}", std::any::type_name::<K>());
        let kernel: Arc<dyn Kernel<O>> = Arc::new(kernel);
        self.kernels.insert(
            full,
            Registration {
                identity,
                kernel: Box::new(kernel),
            },
        );
    }

    /// The kernel of operator `O` registered at the most specific path that covers `key`, with
    /// the path it is registered at and its identity.
    fn resolve<O: Op>(&self, key: &str) -> Option<(&str, &str, Arc<dyn Kernel<O>>)> {
        let mut path = key;
        loop {
            if let Some((full, registered)) = self.kernels.get_key_value(path) {
                let kernel = registered.kernel.downcast_ref::<Arc<dyn Kernel<O>>>()?;
                return Some((full, &registered.identity, Arc::clone(kernel)));
            }
            path = &path[..path.rfind('/')?];
        }
    }

    /// Whether a kernel is registered for operator `operator` at any path.
    pub fn covers(&self, operator: &str) -> bool {
        self.kernels.keys().any(|path| {
            path == operator
                || path
                    .strip_prefix(operator)
                    .is_some_and(|below| below.starts_with('/'))
        })
    }

    /// Every registered path with the identity of its kernel, in path order.
    pub fn paths(&self) -> Vec<(&str, &str)> {
        let mut paths: Vec<(&str, &str)> = self
            .kernels
            .iter()
            .map(|(path, registered)| (path.as_str(), registered.identity.as_str()))
            .collect();
        paths.sort_unstable();
        paths
    }
}

/// `name` and `path` joined by `/`, or `name` alone for an empty path.
fn join(name: &str, path: &str) -> String {
    if path.is_empty() {
        name.to_owned()
    } else {
        format!("{name}/{path}")
    }
}

/// Calls the operator `O`: the kernel registered at the most specific path that covers the call's
/// key, in the registry of the installed context's generation, computes it.
///
/// While the context records a launch table, the call adds one entry: the operator's name and the
/// call's kernel, as the path it resolved to, its kernel's identity and the key of every module
/// its launch reached, under the innermost profiler range, with the bytes the shadow outputs of
/// the tensors it writes take when an update compares it ([`Args::written`]). Two generations whose
/// tables hold the same entries for a bucket launch the same kernels for it. A profiler set on a
/// context that captures places its probe around the call's launches ([`profiler::Profiler`]).
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Launch`], naming the operator and
/// the key, when no kernel covers the key, the kernel fails or a probe cannot be launched.
pub fn call<'t, O: Op>(arguments: O::Args<'t>) -> Result<()> {
    let key = join(O::NAME, &O::key(&arguments));
    let refused = |source| Error::Launch {
        operator: O::NAME,
        key: key.clone(),
        source: Box::new(source),
    };

    let context = context::current("a call")?;
    let (registry, recording, profiler) = {
        let state = context.state();
        let registry = state
            .kernels
            .as_ref()
            .map(|generation| Arc::clone(generation.registry()));
        (registry, state.launches.is_some(), state.profiler.clone())
    };
    let registry = registry.ok_or_else(|| {
        refused(Error::Unsupported {
            operation: "a call",
            reason: "the context holds no generation, whose registry resolves a kernel".to_owned(),
        })
    })?;
    let (path, identity, kernel) = registry.resolve::<O>(&key).ok_or_else(|| {
        refused(Error::Unsupported {
            operation: "a call",
            reason: "no kernel is registered at its key or any path above it".to_owned(),
        })
    })?;

    // What a compared call's shadow outputs take, the tensors it writes each from an alignment
    // boundary, is counted only when the table will hold it.
    let shadow = recording.then(|| {
        let mut arguments = arguments.clone();
        crate::comparison::bytes(arguments.written().into_iter().map(|written| &*written))
    });

    // A profiler is set only on a context that captures, which records the launch table: the
    // call's key and the innermost range's path name the probe around its launches.
    let probe = match (&profiler, context.stream(), recording) {
        (Some(profiler), Some(stream), true) => {
            let range = profiler::path(&context.state().paths);
            profiler
                .launch(O::NAME, &key, &range, stream)
                .map_err(|source| refused(Error::Probe(source)))?
                .map(|site| (profiler, stream.clone(), site))
        }
        _ => None,
    };

    if recording {
        context.state().reached = Some(Vec::new());
    }
    let launched = kernel.launch(arguments).map_err(refused);
    if recording {
        // A refused call computes nothing, so the table states no entry for it.
        if launched.is_ok() {
            record(&context, O::NAME, (path, identity), shadow.unwrap_or(0));
        } else {
            context.state().reached = None;
        }
    }
    launched?;

    if let Some((profiler, stream, site)) = probe {
        profiler
            .launched(site, &stream)
            .map_err(|source| refused(Error::Probe(source)))?;
    }
    Ok(())
}

/// Begins a call at `key` whose kernel runs elsewhere than [`call`] (a kernel of a deployment's
/// module, which reaches this backend through `module` and `launch` alone): the modules it
/// reaches from now on are its, until [`end_call`], and a profiler set on a context that captures
/// places its probe before the call's launches, as [`call`] does for its own calls, under the
/// operator the key names ([`profiler::Profiler::launch`]). Calls nest: each [`end_call`] ends the
/// innermost call begun.
///
/// # Errors
///
/// [`Error::Launch`] when the probe cannot be launched; the call then carries no probe, and its
/// [`end_call`] places none.
pub fn begin_call(key: &str) -> Result<()> {
    let Some(context) = context::installed() else {
        return Ok(());
    };
    let (profiler, recording) = {
        let mut state = context.state();
        let recording = state.launches.is_some();
        if recording {
            state.reached = Some(Vec::new());
        }
        (state.profiler.clone(), recording)
    };

    // The probe's site is kept for the call's end whether or not one was placed, so the ends
    // pair with their beginnings.
    let operator = interned(key.split('/').next().unwrap_or(key));
    let probe = match (profiler, context.stream(), recording) {
        (Some(profiler), Some(stream), true) => {
            let range = profiler::path(&context.state().paths);
            profiler
                .launch(operator, key, &range, stream)
                .map(|site| site.map(|site| (profiler, stream.clone(), site)))
        }
        _ => Ok(None),
    };
    let (site, failed) = match probe {
        Ok(site) => (site, None),
        Err(source) => (None, Some(source)),
    };
    context.state().sites.push(site);

    match failed {
        None => Ok(()),
        Some(source) => Err(Error::Launch {
            operator,
            key: key.to_owned(),
            source: Box::new(Error::Probe(source)),
        }),
    }
}

/// Ends the call [`begin_call`] began, which resolved to the kernel `identity` registered at
/// `path`: while the context records a launch table, the call adds the entry [`call`] adds for
/// its own calls, under the operator its path names, and the probe its beginning placed gets its
/// stamp behind the call's launches.
///
/// # Errors
///
/// [`Error::Launch`] when the probe's stamp cannot be launched.
pub fn end_call(path: &str, identity: &str) -> Result<()> {
    let Some(context) = context::installed() else {
        return Ok(());
    };
    let operator = interned(path.split('/').next().unwrap_or(path));
    if context.state().launches.is_some() {
        record(&context, operator, (path, identity), 0);
    }

    let site = context.state().sites.pop().flatten();
    if let Some((profiler, stream, site)) = site {
        profiler
            .launched(site, &stream)
            .map_err(|source| Error::Launch {
                operator,
                key: path.to_owned(),
                source: Box::new(Error::Probe(source)),
            })?;
    }
    Ok(())
}

/// The process's one copy of an operator's name a module's kernel is called by.
fn interned(name: &str) -> &'static str {
    use std::collections::HashSet;
    use std::sync::{LazyLock, Mutex, PoisonError};

    static NAMES: LazyLock<Mutex<HashSet<&'static str>>> = LazyLock::new(Mutex::default);
    let mut names = NAMES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(held) = names.get(name) {
        return held;
    }
    let held: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(held);
    held
}

/// Adds the call of `operator`'s kernel registered at `path` as `identity` to the launch table
/// `context` is recording, with the modules its launch reached and the bytes `shadow` its
/// comparison's shadow outputs take.
fn record(context: &Context, operator: &'static str, (path, identity): (&str, &str), shadow: u64) {
    let mut state = context.state();
    let reached = state.reached.take().unwrap_or_default();
    let range = profiler::path(&state.paths);

    let mut entry = format!("{path} {identity}");
    for key in &reached {
        entry.push(' ');
        entry.push_str(key.as_str());
    }
    if let Some(launches) = state.launches.as_mut() {
        launches.push((operator, entry, range, shadow));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::Generation;

    struct Scale;

    #[derive(Clone, crate::Args)]
    struct ScaleArgs {
        phase: &'static str,
        seen: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Op for Scale {
        const NAME: &'static str = "scale";
        type Args<'a> = ScaleArgs;

        fn key(arguments: &ScaleArgs) -> String {
            arguments.phase.to_owned()
        }
    }

    struct Named(&'static str);

    /// A meta context whose generation's registry holds one kernel of `scale`, for the tests that
    /// observe a context through its launch table.
    pub(crate) fn scale_context() -> Context {
        let mut registry = Registry::new();
        registry.kernel::<Scale, _>("built-in", "", Named("general"));
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(0).with_registry(Arc::new(registry)),
        ));
        context
    }

    /// One call of `scale` under the installed context.
    pub(crate) fn launch_scale() -> Result<()> {
        call::<Scale>(ScaleArgs {
            phase: "decode",
            seen: Arc::default(),
        })
    }

    impl Kernel<Scale> for Named {
        fn launch(&self, arguments: ScaleArgs) -> Result<()> {
            arguments.seen.lock().unwrap().push(self.0);
            Ok(())
        }
    }

    fn calls(registry: Registry, phases: &[&'static str]) -> Vec<&'static str> {
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(0).with_registry(Arc::new(registry)),
        ));
        let _guard = context.enter();

        let seen = Arc::new(Mutex::new(Vec::new()));
        for phase in phases {
            call::<Scale>(ScaleArgs {
                phase,
                seen: Arc::clone(&seen),
            })
            .unwrap();
        }
        let calls = seen.lock().unwrap().clone();
        drop(_guard);
        calls
    }

    #[test]
    fn a_call_takes_the_kernel_at_the_most_specific_path() {
        let mut registry = Registry::new();
        registry.kernel::<Scale, _>("built-in", "", Named("general"));
        registry.kernel::<Scale, _>("chunked", "prefill", Named("prefill"));

        assert_eq!(
            calls(registry, &["decode", "prefill", "prefill/long"]),
            ["general", "prefill", "prefill"]
        );
    }

    #[test]
    fn a_later_registration_at_one_path_replaces_the_earlier() {
        let mut registry = Registry::new();
        registry.kernel::<Scale, _>("built-in", "", Named("first"));
        registry.kernel::<Scale, _>("package", "", Named("second"));

        assert_eq!(calls(registry, &["decode"]), ["second"]);
    }

    #[test]
    fn a_key_no_path_covers_is_refused_with_the_key() {
        let mut registry = Registry::new();
        registry.kernel::<Scale, _>("chunked", "prefill", Named("prefill"));

        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(0).with_registry(Arc::new(registry)),
        ));
        let _guard = context.enter();

        let refused = call::<Scale>(ScaleArgs {
            phase: "decode",
            seen: Arc::default(),
        })
        .unwrap_err();
        assert!(
            matches!(refused, Error::Launch { operator: "scale", ref key, .. } if key == "scale/decode")
        );
    }

    struct Fill;

    #[derive(Clone, crate::Args)]
    struct FillArgs {
        #[written]
        out: crate::Operand,
    }

    impl Op for Fill {
        const NAME: &'static str = "fill";
        type Args<'a> = FillArgs;
    }

    struct Filling;

    impl Kernel<Fill> for Filling {
        fn launch(&self, _: FillArgs) -> Result<()> {
            Ok(())
        }
    }

    /// A recorded call states the bytes the shadow outputs of the tensors it writes take, each
    /// from an alignment boundary: what an update's comparison of it carves.
    #[test]
    fn a_recorded_call_states_what_its_shadow_outputs_take() {
        let mut registry = Registry::new();
        registry.kernel::<Fill, _>("built-in", "", Filling);
        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(0).with_registry(Arc::new(registry)),
        ));
        context.record_launches();
        let _guard = context.enter();

        let out = crate::Operand::new(
            platform::DevicePtr::from_address(0x1000),
            tensor::DType::BF16,
            &[3, 50],
        );
        call::<Fill>(FillArgs { out }).unwrap();

        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].3, 3 * 50 * 2);
    }

    #[test]
    fn a_recorded_call_names_its_kernel_and_its_registration() {
        let mut registry = Registry::new();
        registry.kernel::<Scale, _>("built-in", "", Named("general"));
        assert!(registry.covers("scale"));
        assert!(!registry.covers("sca"));

        let context = Context::meta(None);
        context.set_kernels(Arc::new(
            Generation::new(0).with_registry(Arc::new(registry)),
        ));
        context.record_launches();
        let _guard = context.enter();
        call::<Scale>(ScaleArgs {
            phase: "decode",
            seen: Arc::default(),
        })
        .unwrap();

        let table = context.take_launches();
        assert_eq!(table.len(), 1);
        assert_eq!(table[0].0, "scale");
        assert!(table[0].1.starts_with("scale built-in:"), "{}", table[0].1);
    }
}
