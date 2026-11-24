//! The media component (`evoserve-media`) is installed apart from `evoserve`
//! (`docs/configuration.md`, Media component): a video deployment on a host where it is not
//! installed is refused when it starts, by an error that names the component and how to install
//! it, and starts once the component is found.

use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::{Command, Output};

use super::readiness::manifest;

/// How long a refused start takes at most: the daemon reads the package and prepares the
/// deployment, and loads no model.
const START: std::time::Duration = std::time::Duration::from_secs(120);

/// `executable serve PACKAGE` in `runtime`, with no device visible, `PATH` naming the directory
/// `search` and the toolchain's (which reads the package), and `named` as `EVOSERVE_MEDIA_BIN`
/// when given; returns its output once it ended.
fn serve(
    executable: &Path,
    package: &Path,
    runtime: &Path,
    search: &Path,
    named: Option<&Path>,
) -> Output {
    // The directory of the cargo that runs this test, which holds its rustc too.
    let toolchain = std::env::var_os("CARGO")
        .map(std::path::PathBuf::from)
        .and_then(|cargo| cargo.parent().map(Path::to_path_buf))
        .expect("cargo states its own path");
    let mut command = Command::new(executable);
    command
        .arg("serve")
        .arg(package)
        .env("XDG_RUNTIME_DIR", runtime)
        .env("XDG_STATE_HOME", runtime)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env(
            "PATH",
            std::env::join_paths([search, toolchain.as_path()]).unwrap(),
        )
        .env_remove("EVOSERVE_MEDIA_BIN");
    if let Some(named) = named {
        command.env("EVOSERVE_MEDIA_BIN", named);
    }

    // The daemon ends with the deployment's failed start; the bound only keeps a daemon that
    // does not end from holding the test forever.
    let child = command
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let pid = rustix::process::Pid::from_child(&child);
    let (sent, ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sent.send(child.wait_with_output());
    });
    match ended.recv_timeout(START) {
        Ok(output) => output.unwrap(),
        Err(_) => {
            let _ = rustix::process::kill_process(pid, rustix::process::Signal::KILL);
            panic!("`evoserve serve` did not end within {START:?}");
        }
    }
}

/// Everything `output` wrote.
fn written(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned() + &String::from_utf8_lossy(&output.stdout)
}

/// An `evoserve` whose directory, `PATH` and environment hold no media component refuses a video
/// deployment's start, naming the component, its license, how to install it and the variable that
/// names it. Named by `EVOSERVE_MEDIA_BIN`, the component is found and the same start goes on to
/// start its engine, which a host with no visible device then refuses.
#[test]
fn a_video_deployment_needs_the_media_component() {
    // The executable runs from a directory of its own, a hard link on the target directory's file
    // system, so a media component a build placed beside the built `evoserve` is not beside it.
    let built = Path::new(env!("CARGO_BIN_EXE_evoserve"));
    let installed = tempfile::tempdir_in(built.parent().unwrap()).unwrap();
    let executable = installed.path().join("evoserve");
    std::fs::hard_link(built, &executable).unwrap();

    let runtime = tempfile::tempdir().unwrap();
    let search = runtime.path().join("bin");
    std::fs::create_dir(&search).unwrap();

    // A video model's checkpoint is a diffusers modular pipeline, whose root states its format
    // and class by `modular_model_index.json`; the start is refused before any component is read,
    // so the index alone suffices.
    let checkpoint = runtime.path().join("checkpoint");
    std::fs::create_dir(&checkpoint).unwrap();
    std::fs::write(
        checkpoint.join("modular_model_index.json"),
        r#"{"_class_name": "MiniMaxH3ModularPipeline"}"#,
    )
    .unwrap();
    let package = runtime.path().join("model");
    std::fs::create_dir_all(package.join("src")).unwrap();
    std::fs::write(package.join("src/main.rs"), "fn main() {}\n").unwrap();
    std::fs::write(
        package.join("Cargo.toml"),
        manifest(&format!(
            "model = {checkpoint:?}\n[admin_config]\nport = 0\n"
        )),
    )
    .unwrap();

    let refused = serve(&executable, &package, runtime.path(), &search, None);
    let message = written(&refused);
    assert!(!refused.status.success(), "{message}");
    for stated in [
        "this host cannot serve a video deployment",
        "`evoserve-media` is not installed",
        "GPL-3.0-or-later",
        "install the `evoserve-media` package",
        "cargo build --release -p media --bin evoserve-media --features vendored",
        "EVOSERVE_MEDIA_BIN",
    ] {
        assert!(message.contains(stated), "{message}\nlacks {stated:?}");
    }

    let component = search.join("evoserve-media");
    std::fs::write(&component, "#!/bin/sh\nexit 1\n").unwrap();
    std::fs::set_permissions(&component, std::fs::Permissions::from_mode(0o755)).unwrap();
    let started = serve(
        &executable,
        &package,
        runtime.path(),
        &search,
        Some(&component),
    );
    let message = written(&started);
    assert!(!started.status.success(), "{message}");
    assert!(
        message.contains("failed to start the EvoServe engine"),
        "{message}"
    );
    assert!(
        !message.contains("cannot serve a video deployment"),
        "{message}"
    );
}
