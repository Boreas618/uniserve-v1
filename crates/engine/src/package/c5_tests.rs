//! Lightweight C5 verification tests for `engine::package`:
//! - `meta` (`ShapeHost`) vs `cuda` (`TensorHost`) device backends: `device_kind()`, strided/offset
//!   views (`strides`, `offset`, `transpose`, `permute`, `broadcast_as`, `view_as`), and derived
//!   read-only enforcement via `Handles::derive`;
//! - `load_format = "dummy"` opening `deployment-qwen3-mock` (`Qwen3MoeForCausalLM`) and
//!   `deployment-qwen36-mock` (`Qwen3_5MoeForConditionalGeneration`) from config-only directories
//!   containing ONLY `config.json` and ZERO `.safetensors` files;
//! - `load_format = "safetensors"` opening the real tiny Qwen3-MoE safetensors fixture through
//!   `uniserve-builtins` with zero host operator fallback.

#![cfg(test)]

use std::process::Command;
use std::sync::{Arc, OnceLock};

use nn::MetaWeights;
use nn::family::ExpertOrder;
use registry::{Access, Fault, Module, Objects};
use uniserve::abi::{dtype_code, encode};
use uniserve::interface::Interface;
use uniserve::mesh::DeviceMesh;
use uniserve::objects::{DeviceObject, TensorObject};
use uniserve::tensor::DType;

use super::host::{Files, ShapeHost, TensorHost};
use super::{load_with_format, loader};

fn build_deployment_wasm(package: &str) -> Module {
    let target = std::env::temp_dir().join("uniserve-c5-deployments");
    let output = Command::new(env!("CARGO"))
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args([
            "--config",
            r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#,
        ])
        .args(["--package", package])
        .arg("--target-dir")
        .arg(&target)
        .output()
        .expect("cargo runs");
    assert!(
        output.status.success(),
        "building {package}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let wasm = std::fs::read(target.join(format!("wasm32-unknown-unknown/release/{package}.wasm")))
        .expect("compiled deployment wasm");
    Module::new(&wasm).expect("valid wasm module")
}

fn qwen3_mock_module() -> &'static Module {
    static MOD: OnceLock<Module> = OnceLock::new();
    MOD.get_or_init(|| build_deployment_wasm("deployment-qwen3-mock"))
}

fn qwen36_mock_module() -> &'static Module {
    static MOD: OnceLock<Module> = OnceLock::new();
    MOD.get_or_init(|| build_deployment_wasm("deployment-qwen36-mock"))
}

fn call_obj<R: serde::de::DeserializeOwned>(
    objects: &mut Objects,
    handle: u32,
    interface: &str,
    method: u32,
    args: &[u8],
) -> Result<R, Fault> {
    let reply = objects
        .dispatch_object(handle, interface, method, args)?
        .expect("object method succeeded");
    let decoded: Result<R, String> = uniserve::abi::decode(&reply).expect("valid reply envelope");
    Ok(decoded.expect("object reply ok"))
}

#[test]
fn meta_and_cuda_device_backends_serve_strided_views_and_device_kind() {
    let checkpoint = Arc::new(nn::Checkpoint::config_only(
        &testkit::fixtures::qwen3_moe_bf16(),
    ));

    // 1. Meta backend (`device = "meta"`)
    let (mut meta_objects, _, _) = ShapeHost::new(Arc::clone(&checkpoint)).into_objects();
    let kind: String = call_obj(
        &mut meta_objects,
        0,
        <dyn DeviceObject as Interface>::NAME,
        7,
        &encode(&()).unwrap(),
    )
    .expect("meta device_kind");
    assert_eq!(kind, "meta");

    let base_h: u32 = call_obj(
        &mut meta_objects,
        0,
        <dyn DeviceObject as Interface>::NAME,
        0,
        &encode(&(vec![2u64, 4u64, 6u64], dtype_code(DType::F32))).unwrap(),
    )
    .expect("meta tensor_temporary");
    let strides: Vec<u64> = call_obj(
        &mut meta_objects,
        base_h,
        <dyn TensorObject as Interface>::NAME,
        13,
        &encode(&()).unwrap(),
    )
    .expect("meta strides");
    assert_eq!(strides, [24, 6, 1]);

    // Narrow + transpose updates offset & strides via Handles::derive.
    let narrowed: u32 = call_obj(
        &mut meta_objects,
        base_h,
        <dyn TensorObject as Interface>::NAME,
        3,
        &encode(&(1u32, 1u64, 2u64)).unwrap(),
    )
    .expect("meta narrow");
    let offset: u64 = call_obj(
        &mut meta_objects,
        narrowed,
        <dyn TensorObject as Interface>::NAME,
        14,
        &encode(&()).unwrap(),
    )
    .expect("meta offset");
    assert_eq!(offset, 6);

    let transposed: u32 = call_obj(
        &mut meta_objects,
        narrowed,
        <dyn TensorObject as Interface>::NAME,
        15,
        &encode(&(1u32, 2u32)).unwrap(),
    )
    .expect("meta transpose");
    let t_shape: Vec<u64> = call_obj(
        &mut meta_objects,
        transposed,
        <dyn TensorObject as Interface>::NAME,
        0,
        &encode(&()).unwrap(),
    )
    .expect("meta transposed shape");
    let t_strides: Vec<u64> = call_obj(
        &mut meta_objects,
        transposed,
        <dyn TensorObject as Interface>::NAME,
        13,
        &encode(&()).unwrap(),
    )
    .expect("meta transposed strides");
    assert_eq!(t_shape, [2, 6, 2]);
    assert_eq!(t_strides, [24, 1, 6]);

    // Downgrading owned tensors to Read makes derived views read-only as well (`Handles::derive`).
    meta_objects.downgrade_owned(Objects::TENSOR_INTERFACE);
    let ro_view: u32 = call_obj(
        &mut meta_objects,
        base_h,
        <dyn TensorObject as Interface>::NAME,
        16,
        &encode(&(vec![2u32, 0u32, 1u32],)).unwrap(),
    )
    .expect("permute on read-only tensor");
    let write_err = meta_objects
        .dispatch_object(
            ro_view,
            <dyn TensorObject as Interface>::NAME,
            6, // all_reduce (&mut self -> Access::Write)
            &encode(&(0u32,)).unwrap(),
        )
        .expect_err("derived view of read-only tensor must remain read-only");
    assert!(matches!(write_err, Fault::ReadOnly(_)), "{write_err:?}");

    // 2. CUDA backend (`device = "cuda"`): reports `"cuda"` and supports strided host tensor views.
    let (mut cuda_objects, _, _) = TensorHost::new(Files::of(&checkpoint)).into_objects();
    let cuda_kind: String = call_obj(
        &mut cuda_objects,
        0,
        <dyn DeviceObject as Interface>::NAME,
        7,
        &encode(&()).unwrap(),
    )
    .expect("cuda device_kind");
    assert_eq!(cuda_kind, "cuda");

    let raw_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let host_h: u32 = call_obj(
        &mut cuda_objects,
        0,
        <dyn DeviceObject as Interface>::NAME,
        2, // tensor_host
        &encode(&(vec![2u64, 3u64], dtype_code(DType::F32), raw_bytes.clone())).unwrap(),
    )
    .expect("cuda tensor_host");
    let read_back: Vec<u8> = call_obj(
        &mut cuda_objects,
        host_h,
        <dyn TensorObject as Interface>::NAME,
        19, // read_bytes
        &encode(&()).unwrap(),
    )
    .expect("cuda read_bytes");
    assert_eq!(read_back, raw_bytes);

    let host_t: u32 = call_obj(
        &mut cuda_objects,
        host_h,
        <dyn TensorObject as Interface>::NAME,
        15, // transpose(0, 1)
        &encode(&(0u32, 1u32)).unwrap(),
    )
    .expect("cuda transpose");
    let host_t_strides: Vec<u64> = call_obj(
        &mut cuda_objects,
        host_t,
        <dyn TensorObject as Interface>::NAME,
        13,
        &encode(&()).unwrap(),
    )
    .expect("cuda transposed strides");
    assert_eq!(host_t_strides, [1, 3]);
    let _ = Access::Read;
}

#[test]
fn load_format_dummy_opens_qwen3_mock_and_qwen36_mock_with_config_json_only() {
    // 1. Qwen3-MoE config-only directory: ONLY `config.json`, ZERO `.safetensors` files.
    let qwen3_dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        testkit::fixtures::qwen3_moe_bf16().join("config.json"),
        qwen3_dir.path().join("config.json"),
    )
    .expect("copy config.json");
    let checkpoint = nn::Checkpoint::config_only(qwen3_dir.path());
    let store = MetaWeights::new();
    let weight_loader = loader(&checkpoint, &store).expect("dummy loader");

    let qwen3 = load_with_format(
        Some(qwen3_mock_module()),
        ("Qwen3MoeForCausalLM", &processing::qwen::QWEN3),
        (&checkpoint, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &weight_loader,
        &[],
        "dummy",
    )
    .expect("qwen3-mock opens with load_format = dummy and zero weight files");
    assert_eq!(qwen3.hidden(), 16);
    assert_eq!(qwen3.vocabulary(), 32);
    assert!(qwen3.experts().is_some());

    // 2. Qwen3.6-MoE + MTP config-only directory: ONLY `config.json`, ZERO `.safetensors` files.
    let qwen36_dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        testkit::fixtures::qwen3_5_moe_bf16().join("config.json"),
        qwen36_dir.path().join("config.json"),
    )
    .expect("copy config.json");
    let checkpoint36 = nn::Checkpoint::config_only(qwen36_dir.path());
    let store36 = MetaWeights::new();
    let weight_loader36 = loader(&checkpoint36, &store36).expect("dummy loader");

    let qwen36 = load_with_format(
        Some(qwen36_mock_module()),
        (
            "Qwen3_5MoeForConditionalGeneration",
            &processing::qwen::QWEN3_5_MOE,
        ),
        (&checkpoint36, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &weight_loader36,
        &[],
        "dummy",
    )
    .expect("qwen36-mock opens with load_format = dummy and zero weight files");
    assert_eq!(qwen36.hidden(), 16);
    assert_eq!(qwen36.vocabulary(), 32);
    assert!(qwen36.experts().is_some());
}

#[test]
fn load_format_safetensors_opens_real_qwen3_moe_fixture_through_builtins() {
    let checkpoint =
        nn::Checkpoint::open(&testkit::fixtures::qwen3_moe_bf16()).expect("open fixture");
    let store = MetaWeights::new();
    let weight_loader = loader(&checkpoint, &store).expect("safetensors loader");

    let model = load_with_format(
        None,
        ("Qwen3MoeForCausalLM", &processing::qwen::QWEN3),
        (&checkpoint, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &weight_loader,
        &[],
        "safetensors",
    )
    .expect("builtin qwen3 opens real safetensors fixture through builtin wasm kernels");
    assert_eq!(model.hidden(), 16);
    assert_eq!(model.vocabulary(), 32);
    assert!(model.experts().is_some());
}

#[test]
fn reload_under_meta_context_preserves_opened_device_tensors() {
    // Regression guard: `OpsDevice::same_device` considers meta compatible with CUDA, so
    // `is_meta_device` / `is_cuda_device` must inspect `Device::location()`.
    assert!(super::host::is_meta_device(&ops::meta()));
    assert!(!super::host::is_cuda_device(&ops::meta()));
    assert!(!super::host::is_meta_device(&ops::cuda(0)));
    assert!(super::host::is_cuda_device(&ops::cuda(0)));
    assert!(!super::host::is_meta_device(&tensor::Device::Cpu));
    assert!(!super::host::is_cuda_device(&tensor::Device::Cpu));

    let checkpoint =
        nn::Checkpoint::open(&testkit::fixtures::qwen3_moe_bf16()).expect("open fixture");
    let store = nn::CpuWeights::new();
    let weight_loader = loader(&checkpoint, &store).expect("safetensors loader");

    let model = load_with_format(
        None,
        ("Qwen3MoeForCausalLM", &processing::qwen::QWEN3),
        (&checkpoint, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &weight_loader,
        &[],
        "safetensors",
    )
    .expect("open qwen3 on CpuWeights");

    // Enter ops::Context::meta(None) with launch recording enabled (identical to capture `examine`)
    // and reload; `Model::open` must not leak meta tensors or pollute the recorded launch table.
    crate::modules::kernels::ensure_base();
    let meta_ctx = ops::Context::meta(None);
    meta_ctx.set_kernels(Arc::new(crate::modules::kernels::generation(0)));
    meta_ctx.record_launches();
    let _guard = meta_ctx.enter();

    let mut loaded = service::lock(&model.instance.0);
    model.reload(&mut loaded).expect("reload under meta context");

    let leaked_launches = meta_ctx.take_launches();
    assert!(
        leaked_launches.is_empty(),
        "reload under recording meta context leaked {} open launches into caller profile",
        leaked_launches.len()
    );

    let handles = loaded.registry.objects().handles();
    let mut meta_handles = Vec::new();
    for handle in 0..1024u32 {
        if let Some(super::host::Slot::Bound(tensor)) = super::host::slot_ref(handles, handle)
            && super::host::is_meta_device(tensor.device())
        {
            meta_handles.push((handle, tensor.dims().to_vec(), tensor.dtype()));
        }
    }
    assert!(
        meta_handles.is_empty(),
        "reload under meta context left meta tensors bound: {meta_handles:?}"
    );
}

#[test]
fn vision_hybrid_family_resolution_handles_qwen36_qwen4_and_package_fallback() {
    let empty_registry = nn::family::Registry::new([]).expect("empty family registry");

    // 1. Qwen3.6 (`Qwen3_5MoeForConditionalGeneration`) resolves to built-in `qwen3_5_moe`
    //    with `images: Some(...)` even when `nn::family::Registry` is empty.
    let qwen36_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        qwen36_dir.path().join("config.json"),
        r#"{"architectures":["Qwen3_5MoeForConditionalGeneration"]}"#,
    )
    .expect("write qwen36 config");
    let qwen36_family = crate::process::start::resolve_family(&empty_registry, qwen36_dir.path())
        .expect("resolve qwen3.6 family");
    assert_eq!(qwen36_family.request.id, "qwen3_5_moe");
    assert!(
        matches!(
            qwen36_family.request.serving,
            processing::Serving::Chat(processing::ChatProfile {
                images: Some(_),
                ..
            })
        ),
        "qwen3.6 must resolve with image support"
    );

    // 2. Qwen4-Exp (`Qwen4ExpForConditionalGeneration`) resolves to built-in `qwen4_exp`
    //    with `images: Some(...)` even when `nn::family::Registry` is empty.
    let qwen4_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        qwen4_dir.path().join("config.json"),
        r#"{"architectures":["Qwen4ExpForConditionalGeneration"]}"#,
    )
    .expect("write qwen4 config");
    let qwen4_family = crate::process::start::resolve_family(&empty_registry, qwen4_dir.path())
        .expect("resolve qwen4 family");
    assert_eq!(qwen4_family.request.id, "qwen4_exp");
    assert!(
        matches!(
            qwen4_family.request.serving,
            processing::Serving::Chat(processing::ChatProfile {
                images: Some(_),
                ..
            })
        ),
        "qwen4_exp must resolve with image support"
    );

    // 3. Text-only Qwen3 (`Qwen3MoeForCausalLM`) resolves to `qwen3` (`images: None`), and
    //    `images()` preserves the explicit refusal when a non-vision family encodes images.
    let qwen3_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        qwen3_dir.path().join("config.json"),
        r#"{"architectures":["Qwen3MoeForCausalLM"]}"#,
    )
    .expect("write qwen3 config");
    let qwen3_family = crate::process::start::resolve_family(&empty_registry, qwen3_dir.path())
        .expect("resolve qwen3 family");
    assert_eq!(qwen3_family.request.id, "qwen3");
    let qwen3_ckpt = nn::Checkpoint::config_only(qwen3_dir.path());
    let err = super::images(&qwen3_family.request, &qwen3_ckpt, tensor::DType::BF16)
        .err()
        .expect("explicit non-vision family must reject image encoding");
    assert!(
        err.to_string()
            .contains("it encodes images, and the family qwen3 takes none"),
        "unexpected error: {err}"
    );

    // 4. Generic `"package"` fallback binds `ImageRules::parse` directly when the checkpoint
    //    carries Qwen-VL processor configs.
    let custom_dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        custom_dir.path().join("config.json"),
        r#"{"architectures":["CustomVisionModelForConditionalGeneration"]}"#,
    )
    .expect("write custom config");
    std::fs::write(
        custom_dir.path().join("preprocessor_config.json"),
        r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":65536,"longest_edge":16777216}}"#,
    )
    .expect("write preprocessor_config.json");
    std::fs::write(
        custom_dir.path().join("video_preprocessor_config.json"),
        r#"{"patch_size":16,"temporal_patch_size":2,"merge_size":2,"size":{"shortest_edge":4096,"longest_edge":25165824}}"#,
    )
    .expect("write video_preprocessor_config.json");
    let custom_family = crate::process::start::resolve_family(&empty_registry, custom_dir.path())
        .expect("resolve generic package family");
    assert_eq!(custom_family.request.id, "package");
    let custom_ckpt = nn::Checkpoint::config_only(custom_dir.path());
    super::images(&custom_family.request, &custom_ckpt, tensor::DType::BF16)
        .expect("package fallback binds ImageRules when processor configs exist");
}

#[test]
fn replaced_resolves_builtin_base_and_deployment_module_references() {
    use registry::Argument;

    use super::host::Replaced as _;

    // Builtins-only serving model (`module = None`).
    let builtin_ckpt =
        nn::Checkpoint::open(&testkit::fixtures::qwen3_moe_bf16()).expect("open fixture");
    let builtin_store = MetaWeights::new();
    let builtin_loader = loader(&builtin_ckpt, &builtin_store).expect("safetensors loader");
    let builtin_model = load_with_format(
        None,
        ("Qwen3MoeForCausalLM", &processing::qwen::QWEN3),
        (&builtin_ckpt, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &builtin_loader,
        &[],
        "safetensors",
    )
    .expect("open builtins-only qwen3");

    assert!(builtin_model.instance.has_reference("add_rms_norm"));
    assert!(builtin_model.instance.has_reference("accept"));
    assert!(!builtin_model.instance.has_reference("nonexistent_kernel"));

    // Deployment-overridden serving model (`qwen3_mock_module` overrides `"accept"` in the
    // deployment module while inheriting `"add_rms_norm"` from `uniserve-builtins`).
    let mock_dir = tempfile::tempdir().expect("tempdir");
    std::fs::copy(
        testkit::fixtures::qwen3_moe_bf16().join("config.json"),
        mock_dir.path().join("config.json"),
    )
    .expect("copy config.json");
    let mock_ckpt = nn::Checkpoint::config_only(mock_dir.path());
    let mock_store = MetaWeights::new();
    let mock_loader = loader(&mock_ckpt, &mock_store).expect("dummy loader");
    let mock_model = load_with_format(
        Some(qwen3_mock_module()),
        ("Qwen3MoeForCausalLM", &processing::qwen::QWEN3),
        (&mock_ckpt, DeviceMesh::WHOLE, &ExpertOrder::new()),
        &mock_loader,
        &[],
        "dummy",
    )
    .expect("open deployment-overridden qwen3");

    assert!(mock_model.instance.has_reference("add_rms_norm"));
    assert!(mock_model.instance.has_reference("accept"));
    assert!(!mock_model.instance.has_reference("nonexistent_kernel"));

    // Launch zero-row `accept` through both `Replaced` instances to verify `"base"` vs `"module"`
    // attribution without requiring a GPU.
    let (mut caller_objects, _, _) =
        TensorHost::new(Files::of(&Arc::new(builtin_ckpt))).into_objects();
    let alloc_u32 = |objects: &mut Objects, shape: Vec<u64>| -> u32 {
        call_obj(
            objects,
            0,
            <dyn DeviceObject as Interface>::NAME,
            2, // tensor_host
            &encode(&(shape, dtype_code(DType::U32), Vec::<u8>::new())).unwrap(),
        )
        .expect("empty U32 host tensor")
    };
    let chosen = alloc_u32(&mut caller_objects, vec![0]);
    let drafts = alloc_u32(&mut caller_objects, vec![0]);
    let windows = alloc_u32(&mut caller_objects, vec![0, 2]);
    let firsts = alloc_u32(&mut caller_objects, vec![0]);
    let agreed = alloc_u32(&mut caller_objects, vec![0]);
    let last = alloc_u32(&mut caller_objects, vec![0]);
    let args = [
        Argument::Read(chosen),
        Argument::Read(drafts),
        Argument::Read(windows),
        Argument::Read(firsts),
        Argument::Write(agreed),
        Argument::Write(last),
    ];

    let mut launched = 0u64;
    assert_eq!(
        builtin_model
            .instance
            .launch_reference("accept", &args, caller_objects.handles_mut(), &mut launched)
            .expect("launch builtin accept reference"),
        Some("base")
    );
    assert_eq!(launched, 1);

    assert_eq!(
        builtin_model
            .instance
            .launch_reference(
                "nonexistent_kernel",
                &args,
                caller_objects.handles_mut(),
                &mut launched
            )
            .expect("launch missing kernel"),
        None
    );
    assert_eq!(launched, 1);

    assert_eq!(
        mock_model
            .instance
            .launch_reference("accept", &args, caller_objects.handles_mut(), &mut launched)
            .expect("launch deployment accept reference"),
        Some("module")
    );
    assert_eq!(launched, 2);
}
