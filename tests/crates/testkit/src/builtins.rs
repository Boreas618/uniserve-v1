//! The built-in packages a test's engine serves: `packages/builtins` of the source tree the test
//! is built in, as a test's configuration names them ([`package`]). A test that instantiates
//! their module directly reads the tree's build of it (`registry::tree_builtins`).

/// The built-in packages of the source tree, as a test's `EngineConfig::builtins` names them. It
/// states no digest: an engine under test builds their module from the directory, whose build
/// cargo keeps current, and keeps no copy of it by digest. It states the kernel sources the tree's
/// build of the module found, each kept on the host by its digest as a deployment's daemon keeps
/// them (`service::keep_kernel_source`), where the engine reads them.
///
/// # Panics
///
/// When the built-in packages do not build, or a kernel source cannot be read or kept.
pub fn package() -> proto::config::Package {
    let directory = std::path::Path::new(proto::WORKSPACE).join("packages/builtins");
    proto::config::Package {
        directory: directory.to_string_lossy().into_owned(),
        digest: String::new(),
        kernels: kernels(),
    }
}

/// The kernel sources of the tree's built-in packages, each kept on the host by its digest.
#[expect(
    clippy::expect_used,
    reason = "a test's built-in packages build from the tree it is built in"
)]
fn kernels() -> proto::config::Kernels {
    let module = registry::tree_builtins().expect("the built-in packages build");
    let files = module
        .kernel_files()
        .expect("the built-in packages' kernel sources read");
    let texts: Vec<(String, String, String)> = files
        .into_iter()
        .map(|(package, file, bytes)| {
            let text = String::from_utf8(bytes).expect("a kernel source is UTF-8 text");
            (package, file, text)
        })
        .collect();
    let sources = ops::compute::Sources::of(
        texts
            .iter()
            .map(|(package, file, text)| (package.as_str(), file.as_str(), text.as_str())),
    );

    let mut kernels = proto::config::Kernels::new();
    for (package, file, text) in sources.files() {
        service::keep_kernel_source(&text.digest, text.text.as_bytes())
            .expect("a kernel source is kept");
        kernels
            .entry(package.to_owned())
            .or_default()
            .insert(file.to_owned(), text.digest.clone());
    }
    kernels
}
