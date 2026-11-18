//! What the kernels' host tests share: a meta context whose generation resolves calls in the
//! built-in registry, keyed for no device, so a call checks its arguments and computes its
//! modules' keys without launching anything.

use std::sync::Arc;

use ops::{Context, Generation, Registry};

/// Runs `call` under a meta context whose generation holds the built-in kernels.
pub(crate) fn meta<T>(call: impl FnOnce() -> T) -> T {
    let mut registry = Registry::new();
    crate::register(&mut registry);
    let build = compile::Build {
        toolchain: "meta".to_owned(),
        target: "meta".to_owned(),
        device: "meta".to_owned(),
    };

    let context = Context::meta(None);
    context.set_kernels(Arc::new(
        Generation::new(0, [])
            .with_registry(Arc::new(registry))
            .with_build(Arc::new(build)),
    ));
    let _guard = context.enter();
    call()
}
