//! The engine's module load at the Build Server: the scheduling policy's module ([`policy`]) and
//! the parameters its package states ([`parameters`]).
//!
//! A rank's start calls them on its load thread and a generation update on a job thread of its
//! own: a call to the Build Server has no deadline of its own, since a module it does not hold
//! is built first, and a build takes minutes, so no scheduler, worker or control thread makes
//! one.

use std::io::Read as _;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use build_server::{Client, Target};
use proto::module::PackageRevision;
use scheduling::limits::Parameters;

/// The scheduling policy of `package` (`specs/scheduler-design.md` §5.3): its module, which the
/// Build Server resolves for the store's wasm target under the operator's single descriptor and
/// builds first when its store does not hold it, loaded by `scheduler::policy::load` (fuel
/// metered), and the package's arguments as the policy's
/// [`Parameters`]. The module is loaded once here, and every scheduler and the routing policy
/// instantiate it.
///
/// # Errors
///
/// The Build Server's refusal, a module of another version of the policy interface or with no
/// wasm, bytes the engine does not load, or an argument that is not a policy parameter or does
/// not have its type.
pub(crate) fn policy(
    client: &mut Client,
    package: &PackageRevision,
) -> Result<(Arc<wasmtime::Module>, Parameters)> {
    let parameters = parameters(package)?;
    let target = Target::wasm();
    let named = format!("the {}/{} policy", package.backend, package.revision);

    let started = std::time::Instant::now();
    tracing::info!(
        backend = %package.backend,
        revision = package.revision,
        %target,
        "resolving the scheduling policy"
    );
    let module = client
        .resolve(
            proto::module::PROGRAM,
            package,
            &target,
            build_server::manifest::SINGLE_KEY,
            &mut |progress| {
                tracing::info!(
                    path = %progress.path,
                    state = ?progress.state,
                    "the Build Server is building the policy's module"
                );
            },
        )
        .with_context(|| format!("resolving {named} for {target}"))?;
    tracing::info!(
        backend = %package.backend,
        revision = package.revision,
        ms = started.elapsed().as_millis() as u64,
        "the scheduling policy resolved"
    );

    // A module built for another version of the policy interface would be asked decisions
    // through calls whose messages mean something else to it.
    if !module.interface.speaks(scheduling::INTERFACE_VERSION) {
        bail!(
            "{named} implements versions {} of the scheduling policy interface and this engine \
             instantiates version {}",
            module.interface,
            scheduling::INTERFACE_VERSION
        );
    }
    let file = module
        .files
        .into_iter()
        .find(|file| file.name == build_server::source::MODULE_WASM)
        .with_context(|| {
            format!(
                "{named}'s module carries no {}",
                build_server::source::MODULE_WASM
            )
        })?;
    let bytes = read(&file).with_context(|| format!("reading {named}'s module"))?;

    let module = crate::scheduler::policy::load(&bytes)
        .map_err(|error| anyhow::anyhow!("loading {named}'s module: {error}"))?;
    Ok((Arc::new(module), parameters))
}

/// The policy's [`Parameters`] a package's `arguments` state, each a TOML value of the
/// parameter's type under the parameter's name; an argument the parameters do not name is
/// refused, as a misspelt limit would otherwise be dropped unsaid.
///
/// # Errors
///
/// An argument that is not a policy parameter or does not have its type.
pub(crate) fn parameters(package: &PackageRevision) -> Result<Parameters> {
    let named = serde_json::to_value(Parameters::default())?;
    let named = named
        .as_object()
        .context("the policy's parameters are a table")?;
    if let Some(unknown) = package
        .arguments
        .keys()
        .find(|name| !named.contains_key(name.as_str()))
    {
        bail!(
            "the {} policy package states `{unknown}`, which no policy parameter is named",
            package.backend
        );
    }

    let stated = serde_json::to_value(&package.arguments)?;
    serde_json::from_value(stated).with_context(|| {
        format!(
            "the {}/{} policy package's arguments are not its parameters",
            package.backend, package.revision
        )
    })
}

/// A module file's bytes, read through the handle the Build Server sent.
fn read(file: &build_server::ModuleFile) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(file.size as usize);
    (&file.file)
        .read_to_end(&mut bytes)
        .with_context(|| format!("reading {}", file.name))?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A policy package's arguments are its parameters by name, each a TOML value of the
    /// parameter's type, and a name no parameter has is refused rather than dropped.
    #[test]
    fn a_policy_package_s_arguments_are_its_parameters() {
        let package = |arguments: &str| PackageRevision {
            backend: "fcfs".to_owned(),
            revision: 3,
            arguments: toml::from_str(arguments).unwrap(),
        };

        let stated = parameters(&package(
            "prefetch_min_tokens = 8\ntimeout = 1000\nexpected_speedup = 1.5",
        ))
        .unwrap();
        assert_eq!(stated.prefetch_min_tokens, Some(8));
        assert_eq!(stated.timeout, Some(scheduling::time::Nanos(1000)));
        assert_eq!(stated.expected_speedup, Some(1.5));
        assert_eq!(stated.prefill_window, None);

        // The step's budget is the deployment's configuration, no argument of a policy.
        let unknown = parameters(&package("max_batch = 8")).unwrap_err();
        assert!(format!("{unknown:#}").contains("max_batch"), "{unknown:#}");
        assert!(parameters(&package("timeout = \"eight\"")).is_err());
    }
}
