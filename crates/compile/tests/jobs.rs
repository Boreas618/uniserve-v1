//! A compile job end to end: a Triton source compiled through the tree's compile environment into
//! a module of the cache, then found again without compiling.
//!
//! It needs the compile environment of this source tree (`crates/compile/python`, which the job
//! syncs with uv) and no GPU: Triton compiles for a stated target.

use std::path::Path;

use compile::{Cache, File, Jobs, Limits, Request, Source, Target, Value};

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

const SOURCE: Source = Source::Triton {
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
        Some(&tree),
        Limits::new(root.path().join("slots")),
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
    let request = Request {
        key: key.clone(),
        source: SOURCE,
        constants,
    };

    let directory = jobs.ensure(std::slice::from_ref(&request)).unwrap().remove(0);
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
        Some(&tree),
        Limits::new(root.path().join("slots")),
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
        .ensure(&[Request {
            key: key.clone(),
            source: SOURCE,
            constants,
        }])
        .unwrap_err();
    let text = refused.to_string();
    assert!(text.contains("BLOCK"), "{text}");
    assert_eq!(jobs.cache().find(&key), None);
}
