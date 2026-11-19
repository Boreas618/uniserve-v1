//! Profiler ranges: the module or function a forward is inside.
//!
//! A module of the model library states its forward with [`range`], giving its class, which
//! names the kind of module across the deployment, and its path in the model, which names this
//! instance; a function of a deployment's module that a probe attached to reports its entry and
//! exit as two calls ([`enter`], [`Entered::exit`]), giving its name. A range does two things
//! with that, and neither changes what the forward computes:
//!
//! - while a launch table is being recorded, the innermost range's path is the module path of
//!   every launch inside it;
//! - when execution set a [`Profiler`] on a context that launches, the profiler places a probe
//!   point at the range's entry and exit when a probe attached to it, which a captured graph
//!   keeps and every replay runs, and around each kernel launched inside it that a probe attached
//!   to ([`Profiler::launch`]).

use std::error::Error as StdError;

use platform::Stream;

use crate::{Error, context};

/// What execution implements to time a model's modules on the device.
///
/// Which classes carry markers is the deployment's choice, so [`Profiler::enter`] returns `None`
/// for a class it does not time and the module then runs as if no profiler were set.
pub trait Profiler: Send + Sync {
    /// The module instance at `path` of `class` is entered on `stream`: launches its entry
    /// marker and returns the instance [`Profiler::exit`] is given, or `None` when the class
    /// carries no marker.
    ///
    /// # Errors
    ///
    /// When the marker could not be launched.
    fn enter(
        &self,
        class: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>>;

    /// The instance [`Profiler::enter`] returned ends on `stream`: launches its exit marker.
    ///
    /// # Errors
    ///
    /// When the marker could not be launched.
    fn exit(
        &self,
        instance: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>>;

    /// A call of `operator` at `key` (the operator's name and the path its arguments specialize
    /// on, [`crate::call`]) is about to launch on `stream` inside the innermost range at `path`
    /// (empty outside every range): launches a probe before it and returns the site
    /// [`Profiler::launched`] is given, or `None` when the call carries no probe. The default
    /// places none.
    ///
    /// # Errors
    ///
    /// When the probe could not be launched.
    fn launch(
        &self,
        operator: &'static str,
        key: &str,
        path: &str,
        stream: &Stream,
    ) -> std::result::Result<Option<u32>, Box<dyn StdError + Send + Sync>> {
        let _ = (operator, key, path, stream);
        Ok(None)
    }

    /// The call [`Profiler::launch`] returned `site` for was issued on `stream`: launches the
    /// probe behind it.
    ///
    /// # Errors
    ///
    /// When the probe could not be launched.
    fn launched(
        &self,
        site: u32,
        stream: &Stream,
    ) -> std::result::Result<(), Box<dyn StdError + Send + Sync>> {
        let _ = (site, stream);
        Ok(())
    }
}

/// Runs `body`, the forward of the module instance at `path` of `class`, as a profiler range.
///
/// With no context installed, as when a module computes on CPU tensors alone, this is `body()`.
/// A body that fails leaves its range without an exit marker; its error is the forward's.
///
/// # Errors
///
/// What `body` returns, or [`Error::Range`] when the profiler could not launch a marker.
pub fn range<T, E: From<Error>>(
    class: &str,
    path: &str,
    body: impl FnOnce() -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let Some(context) = context::installed() else {
        return body();
    };

    let failed = |source| Error::Range {
        class: class.to_owned(),
        path: path.to_owned(),
        source,
    };
    let (profiler, recording) = {
        let state = context.state();
        (state.profiler.clone(), state.launches.is_some())
    };

    // Only a context that launches has a stream to put markers on.
    let marker = match (&profiler, context.stream()) {
        (Some(profiler), Some(stream)) => profiler
            .enter(class, path, stream)
            .map_err(failed)?
            .map(|instance| (profiler, stream, instance)),
        _ => None,
    };

    // The path is kept only for the launch table, and comes off whether or not the body failed.
    if recording {
        context.state().paths.push(path.to_owned());
    }
    let output = body();
    if recording {
        context.state().paths.pop();
    }
    let output = output?;

    if let Some((profiler, stream, instance)) = marker {
        profiler.exit(instance, stream).map_err(failed)?;
    }
    Ok(output)
}

/// A range entered with [`enter`], whose exit is a call of its own.
pub struct Entered {
    profiler: std::sync::Arc<dyn Profiler>,
    stream: Stream,
    instance: u32,
}

/// Enters the range of the function `function` on the installed context: what a call that
/// reports its entry and its exit apart (a probed function of a deployment's module) does at
/// its entry. `None` when no context that launches has a profiler, or the profiler places no
/// point at the function.
///
/// # Errors
///
/// [`Error::Range`] when the profiler could not launch its point.
pub fn enter(function: &str) -> crate::Result<Option<Entered>> {
    let Some(context) = context::installed() else {
        return Ok(None);
    };
    let profiler = context.state().profiler.clone();
    let (Some(profiler), Some(stream)) = (profiler, context.stream().cloned()) else {
        return Ok(None);
    };
    let entered = profiler
        .enter(function, "", &stream)
        .map_err(|source| Error::Range {
            class: function.to_owned(),
            path: String::new(),
            source,
        })?;
    Ok(entered.map(|instance| Entered {
        profiler,
        stream,
        instance,
    }))
}

impl Entered {
    /// Exits the range: the profiler's point at its exit.
    ///
    /// # Errors
    ///
    /// [`Error::Range`] when the profiler could not launch its point.
    pub fn exit(self) -> crate::Result<()> {
        self.profiler
            .exit(self.instance, &self.stream)
            .map_err(|source| Error::Range {
                class: String::new(),
                path: String::new(),
                source,
            })
    }
}

/// The path of the innermost range the thread's forward is inside, or the empty path outside
/// every range: the module path of a launch.
pub(crate) fn path(paths: &[String]) -> String {
    paths.last().cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::range;
    use crate::registry::tests::{launch_scale, scale_context};
    use crate::{Context, Error, Result};

    /// The module paths of the launch table `context` recorded.
    fn paths(context: &Context) -> Vec<String> {
        context
            .take_launches()
            .into_iter()
            .map(|(_, _, path, _)| path)
            .collect()
    }

    #[test]
    fn a_launch_is_recorded_under_the_innermost_range() {
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();

        launch_scale().unwrap();
        range("Block", "layers.0", || {
            launch_scale()?;
            range("Mlp", "layers.0.mlp", launch_scale)?;
            // The inner range ended: the outer one is the innermost again.
            launch_scale()
        })
        .unwrap();
        launch_scale().unwrap();

        assert_eq!(
            paths(&context),
            ["", "layers.0", "layers.0.mlp", "layers.0", ""]
        );
    }

    #[test]
    fn a_range_whose_body_fails_still_ends() {
        let context = scale_context();
        context.record_launches();
        let _guard = context.enter();

        let failed: Result<()> = range("Block", "layers.0", || {
            Err(Error::NoContext {
                operation: "a failing body",
            })
        });
        assert!(failed.is_err());
        launch_scale().unwrap();

        assert_eq!(paths(&context), [""]);
    }

    #[test]
    fn a_range_with_no_context_installed_runs_its_body() {
        let output: Result<u32> = range("Block", "layers.0", || Ok(7));
        assert_eq!(output.unwrap(), 7);
    }
}
