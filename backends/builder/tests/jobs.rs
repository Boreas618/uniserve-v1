//! A compile job end to end: a Triton source compiled through the tree's compile environment into
//! a module of the cache, then found again without compiling.
//!
//! It needs the compile environment of this source tree (`backends/builder/python`, which the job
//! syncs with uv) and no GPU: Triton compiles for a stated target.

use std::path::Path;

use builder::{Cache, File, Jobs, Request, Target};
use hlse::compute::{Source, Value};
use proto::config::BuilderConfig;

const FILES: &[File] = &[File {
    path: "scale.py",
    text: r#"
import triton
import triton.language as tl


@triton.jit
def scale_kernel(x_ptr, y_ptr, n, factor, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(y_ptr + offsets, x * factor, mask=mask)
"#,
}];

const SOURCE: Source<&'static str, &'static [File]> = Source::Triton {
    files: FILES,
    module: "scale",
    kernel: "scale_kernel",
};

#[test]
fn a_triton_source_compiles_once_into_the_cache() {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = tempfile::tempdir().unwrap();
    let cache = Cache::new(Vec::new(), root.path().join("modules")).unwrap();
    let jobs = Jobs::new(
        cache,
        builder::Environment::of(Some(&tree)),
        &BuilderConfig::default(),
        root.path().join("slots"),
        root.path().join("pins"),
        Target::named("sm_100a").unwrap(),
        "NVIDIA GB200".to_owned(),
    )
    .unwrap();

    let constants = vec![
        ("x_ptr", Value::aligned("*fp32")),
        ("y_ptr", Value::aligned("*fp32")),
        ("n", Value::of("i32")),
        ("factor", Value::of("fp32")),
        ("BLOCK", 256_i64.into()),
        ("num_warps", 4_i64.into()),
    ];
    let key = jobs.key(&SOURCE, &constants).unwrap();
    let request = Request::new(key.clone(), &SOURCE, &constants);

    let directory = jobs
        .ensure(std::slice::from_ref(&request))
        .unwrap()
        .remove(0);
    assert_eq!(directory, root.path().join("modules").join(key.as_str()));
    assert!(directory.join("module.cubin").is_file());
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(metadata["name"], "scale_kernel");
    assert_eq!(
        metadata["signature"],
        serde_json::json!({"x_ptr": "*fp32", "y_ptr": "*fp32", "n": "i32", "factor": "fp32"})
    );
    assert_eq!(metadata["definitions"]["BLOCK"], 256);

    // Found, not compiled again: the log of the first job is the only one.
    let again = jobs.ensure(&[request]).unwrap().remove(0);
    assert_eq!(again, directory);
    assert_eq!(jobs.cache().find(&key), Some(directory));
}

#[test]
fn a_failing_source_names_its_log() {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = tempfile::tempdir().unwrap();
    let cache = Cache::new(Vec::new(), root.path().join("modules")).unwrap();
    let jobs = Jobs::new(
        cache,
        builder::Environment::of(Some(&tree)),
        &BuilderConfig::default(),
        root.path().join("slots"),
        root.path().join("pins"),
        Target::named("sm_100a").unwrap(),
        "NVIDIA GB200".to_owned(),
    )
    .unwrap();

    // `BLOCK` is left unbound.
    let constants = vec![
        ("x_ptr", Value::of("*fp32")),
        ("y_ptr", Value::of("*fp32")),
        ("n", Value::of("i32")),
        ("factor", Value::of("fp32")),
    ];
    let key = jobs.key(&SOURCE, &constants).unwrap();
    let refused = jobs
        .ensure(&[Request::new(key.clone(), &SOURCE, &constants)])
        .unwrap_err();
    let text = refused.to_string();
    assert!(text.contains("BLOCK"), "{text}");
    assert_eq!(jobs.cache().find(&key), None);
}

/// A root populated ahead of serving (for example by running `hlse serve` with that directory
/// as `builder_config.writable_root`) is a read-only root of a host without a compile environment:
/// the host computes its keys against the toolchain identity the root records, finds every module
/// the root holds before its own writable root, and compiles nothing into that root.
#[test]
fn a_shipped_root_serves_a_host_without_a_compile_environment() {
    let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let root = tempfile::tempdir().unwrap();
    let shipped = root.path().join("shipped");
    let target = || Target::named("sm_100a").unwrap();

    // The build host: the tree's environment, the shipped root as its writable root.
    let build = Jobs::new(
        Cache::new(Vec::new(), shipped.clone()).unwrap(),
        builder::Environment::of(Some(&tree)),
        &BuilderConfig::default(),
        root.path().join("slots"),
        root.path().join("pins"),
        target(),
        "NVIDIA GB200".to_owned(),
    )
    .unwrap();
    let constants = vec![
        ("x_ptr", Value::aligned("*fp32")),
        ("y_ptr", Value::aligned("*fp32")),
        ("n", Value::of("i32")),
        ("factor", Value::of("fp32")),
        ("BLOCK", 128_i64.into()),
        ("num_warps", 4_i64.into()),
    ];
    let request =
        |jobs: &Jobs| Request::new(jobs.key(&SOURCE, &constants).unwrap(), &SOURCE, &constants);
    let built = build.ensure(&[request(&build)]).unwrap().remove(0);

    // The serving host: no source tree, the shipped root read-only before a writable root of
    // its own.
    let local = root.path().join("local");
    let serving = Jobs::new(
        Cache::new(vec![shipped], local.clone()).unwrap(),
        builder::Environment::of(None),
        &BuilderConfig::default(),
        root.path().join("slots"),
        root.path().join("pins"),
        target(),
        "NVIDIA GB200".to_owned(),
    )
    .unwrap();
    assert_eq!(serving.build(), build.build());

    let found = serving.ensure(&[request(&serving)]).unwrap().remove(0);
    assert_eq!(found, built);
    // The writable root holds no module and no compile job's log.
    let modules = std::fs::read_dir(&local)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| !name.starts_with('.'))
        .collect::<Vec<_>>();
    assert_eq!(modules, Vec::<String>::new());
    assert_eq!(std::fs::read_dir(local.join(".logs")).unwrap().count(), 0);

    // A module the shipped root lacks is refused, never compiled.
    let mut missing = request(&serving);
    missing.constants[4].1 = 256_i64.into();
    missing.key = serving.key(&missing.source, &missing.constants).unwrap();
    let refused = serving.ensure(&[missing]).unwrap_err().to_string();
    assert!(refused.contains("compiles nothing"), "{refused}");
}
