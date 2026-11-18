//! The one dispatch point: every kernel runs through [`launch`].
//!
//! The generic primitives and the fused operators of `nn` both state an `ops` operator, its
//! descriptor and its arguments, and call [`launch`]. Because nothing reaches a kernel any other
//! way, what holds for one launch holds for all of them: the kernel comes from the context's
//! generation, so a kernel update reaches it; its key is in the launch table, so a profile run
//! states it and a captured graph's node for it can be found; and it is offered to the context's
//! route, so execution can run two implementations of it side by side.

use crate::{Call, Checked, Op};

use crate::context::{self, Context};
use crate::{Error, Result, profiler};

/// Whether the device backend launches a kernel as a programmatic dependent launch: the `pdl`
/// value of every descriptor this crate derives for a launch through [`launch`].
///
/// A package compiles both variants and the variant is part of the key; the backend launches the
/// plain one, ordered by its stream alone, so every operator's descriptor states this one value.
pub(crate) const PDL: bool = false;

/// Checks the call against `O`'s rules, then launches `O`'s kernel for `descriptor` by the
/// context installed on this thread.
///
/// Under a meta context the call is checked exactly as a launching context checks it and
/// nothing is launched, so a key a profile run states always comes from a call the device would
/// accept. Under a context that launches, the kernel is resolved from the context's generation
/// and the call is offered to the context's route when one is set; a call the route declines,
/// and every call without a route, is one launch of that kernel on the context's stream.
///
/// While the context records a launch table, each call adds `(O::NAME, key, module path,
/// bytes)` to it, whichever way the call went, `bytes` being what a paired launch of the call
/// carves from a twin region ([`Call::shadow_bytes`](crate::Call::shadow_bytes)). A call the
/// route took is one entry, however many kernels the route launched for it.
///
/// # Errors
///
/// [`Error::NoContext`] when no context is installed; [`Error::Launch`], naming the operator and
/// the key, when the arguments break the operator's rules, the generation holds no kernel for
/// the key, or the route or the launch fails.
pub fn launch<'t, O: Op>(descriptor: &O::Descriptor, args: O::Args<'t>) -> Result<()>
where
    O::Args<'t>: Clone,
{
    let refused = |source| Error::Launch {
        operator: O::NAME,
        key: crate::descriptor::key(descriptor),
        source: Box::new(source),
    };

    let context = context::current("a launch")?;
    O::check(descriptor, &args).map_err(refused)?;

    let (kernels, route, recording, profiler) = {
        let state = context.state();
        (
            state.kernels.clone(),
            state.route.clone(),
            state.launches.is_some(),
            state.profiler.clone(),
        )
    };

    // Every launch of a serving step passes through here and a recording is the exception, so
    // the key and the shadow's bytes are computed only when the table will hold them.
    let recorded = recording.then(|| {
        let shadow = Checked::<O>::new(descriptor, args.clone()).shadow_bytes();
        (crate::descriptor::key(descriptor), shadow)
    });
    let key = recorded.as_ref().map(|(key, _)| key);

    if let (Some(stream), Some(kernels)) = (context.stream(), kernels) {
        let kernel = match key {
            Some(key) => kernels.kernel(O::NAME, key),
            None => kernels.op::<O>(descriptor),
        }
        .map_err(refused)?;

        // A profiler is set only on a context that captures, which records the launch table:
        // the key and the innermost range's path are the table's.
        let probe = match (&profiler, key) {
            (Some(profiler), Some(key)) => {
                let path = profiler::path(&context.state().paths);
                profiler
                    .launch(O::NAME, key, &path, stream)
                    .map_err(|source| refused(Error::Probe(source)))?
                    .map(|site| (profiler, site))
            }
            _ => None,
        };

        let routed = match route {
            Some(route) => route
                .launch(
                    &Checked::<O>::new(descriptor, args.clone()),
                    &kernels,
                    stream,
                )
                .map_err(refused)?,
            None => false,
        };

        if !routed {
            O::launch(kernel, descriptor, args, stream).map_err(refused)?;
        }

        if let Some((profiler, site)) = probe {
            profiler
                .launched(site, stream)
                .map_err(|source| refused(Error::Probe(source)))?;
        }
    }

    if let Some((key, shadow)) = recorded {
        record(&context, O::NAME, key, shadow);
    }
    Ok(())
}

/// Adds a launch of `operator` with `key` to the launch table `context` is recording, under the
/// innermost profiler range, with the `shadow` bytes a paired launch of it carves.
fn record(context: &Context, operator: &'static str, key: String, shadow: u64) {
    let mut state = context.state();
    let path = profiler::path(&state.paths);

    if let Some(launches) = state.launches.as_mut() {
        launches.push((operator, key, path, shadow));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::fmt;

    use platform::{DevicePtr, Stream};
    use tensor::DType;

    use super::launch;
    use crate::descriptor::Key;
    use crate::kernel::Image;
    use crate::tolerance::Tolerance;
    use crate::{Context, Error, Op, Operand, Result, Twins};

    /// An operator of the launch path's tests: rows of BF16 elements scaled by a weight as wide
    /// as a row.
    struct Scale;

    /// One compilation of `scale`: the row width.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    struct ScaleDescriptor {
        columns: u32,
    }

    impl fmt::Display for ScaleDescriptor {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            Key::new().field("columns", self.columns).finish(formatter)
        }
    }

    #[derive(Clone)]
    struct ScaleArgs {
        x: Operand,
        weight: Operand,
        out: Operand,
    }

    impl Op for Scale {
        const NAME: &'static str = "scale";

        type Descriptor = ScaleDescriptor;
        type Args<'a> = ScaleArgs;

        fn check(descriptor: &ScaleDescriptor, args: &ScaleArgs) -> Result<()> {
            let columns = u64::from(descriptor.columns);
            args.x.require_row(Self::NAME, DType::BF16, columns)?;
            args.out.require_row(Self::NAME, DType::BF16, columns)?;
            args.weight.require_shape(Self::NAME, &[columns])
        }

        fn launch(_: &Image, _: &ScaleDescriptor, _: ScaleArgs, _: &Stream) -> Result<()> {
            unreachable!("a meta context launches nothing")
        }

        fn shadow<'a>(args: Self::Args<'a>, twins: &mut Twins) -> Self::Args<'a> {
            ScaleArgs {
                out: twins.shadow_of(args.out),
                ..args
            }
        }

        fn tolerance(_: &ScaleDescriptor) -> Tolerance {
            Tolerance::exact()
        }
    }

    /// One compilation of `scale` over rows of `columns` elements.
    fn descriptor(columns: u32) -> ScaleDescriptor {
        ScaleDescriptor { columns }
    }

    /// The arguments of `scale` over two rows of `columns` elements with a weight of `weight`
    /// elements. The addresses are never read: a meta context launches nothing.
    fn args(columns: u64, weight: u64) -> ScaleArgs {
        let rows = Operand::new(DevicePtr::from_address(0x1000), DType::BF16, &[2, columns]);

        ScaleArgs {
            x: rows.clone(),
            weight: Operand::new(DevicePtr::from_address(0x2000), DType::BF16, &[weight]),
            out: rows,
        }
    }

    /// One accepted launch of `scale`, for the tests that observe a context through its launch
    /// table.
    pub(crate) fn launch_scale() -> Result<()> {
        launch::<Scale>(&descriptor(8), args(8, 8))
    }

    #[test]
    fn a_launch_with_no_context_installed_names_what_is_missing() {
        let refused = launch_scale().unwrap_err();
        assert!(matches!(
            refused,
            Error::NoContext {
                operation: "a launch"
            }
        ));
    }

    #[test]
    fn a_meta_context_records_operator_key_and_path_in_launch_order() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        launch::<Scale>(&descriptor(8), args(8, 8)).unwrap();
        launch::<Scale>(&descriptor(16), args(16, 16)).unwrap();

        // Each entry states the bytes a paired launch of the call carves: its one output, two
        // rows of eight and of sixteen BF16 elements.
        assert_eq!(
            context.take_launches(),
            [
                ("scale", descriptor(8).to_string(), String::new(), 2 * 8 * 2),
                (
                    "scale",
                    descriptor(16).to_string(),
                    String::new(),
                    2 * 16 * 2
                ),
            ]
        );
    }

    #[test]
    fn a_launch_states_what_its_shadow_carves_whatever_the_forward_allocated() {
        let context = Context::meta(None);
        let _guard = context.enter();
        context.record_launches();

        // Tensors the forward allocates around the launches are none of their bytes: each launch
        // states its own output's twin, two rows of 1000 elements and then two rows of eight,
        // each twin from a 256-byte boundary.
        let _before = crate::empty(4096, DType::BF16).unwrap();
        launch::<Scale>(&descriptor(1000), args(1000, 1000)).unwrap();
        let _after = crate::empty(4096, DType::BF16).unwrap();
        launch_scale().unwrap();

        let bytes: Vec<u64> = context
            .take_launches()
            .into_iter()
            .map(|(_, _, _, bytes)| bytes)
            .collect();
        assert_eq!(bytes, [2 * 1000 * 2, 2 * 8 * 2]);
    }

    #[test]
    fn launches_are_recorded_only_between_the_start_and_the_take() {
        let context = Context::meta(None);
        let _guard = context.enter();

        launch_scale().unwrap();
        assert!(context.take_launches().is_empty());

        context.record_launches();
        launch_scale().unwrap();
        assert_eq!(context.take_launches().len(), 1);

        // Taking the table ended the recording.
        launch_scale().unwrap();
        assert!(context.take_launches().is_empty());
    }

    #[test]
    fn a_meta_context_refuses_arguments_the_operator_refuses() {
        let context = Context::meta(None);
        context.record_launches();
        let _guard = context.enter();

        // A weight of four elements for rows of eight.
        let refused = launch::<Scale>(&descriptor(8), args(8, 4)).unwrap_err();

        let Error::Launch {
            operator,
            key,
            source,
        } = refused
        else {
            panic!("a refused launch names its operator and key, not {refused}");
        };
        assert_eq!(operator, "scale");
        assert_eq!(key, descriptor(8).to_string());
        assert!(matches!(*source, Error::Argument { .. }));

        // A refused call is not a launch.
        assert!(context.take_launches().is_empty());
    }
}
