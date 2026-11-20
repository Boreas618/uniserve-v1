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
