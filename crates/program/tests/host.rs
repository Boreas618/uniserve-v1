//! The program host runs a real program: the crate under `tests/programs`, compiled to
//! `wasm32-unknown-unknown` by the cargo that built this test, a KV program (`kv`), with a test
//! embedder answering its host function.
#![cfg(test)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use program::{Budget, Error, Host, Instance, Kind, Level, Module};
use scheduling::kv::{
    Directory, Found, Handoff, Holding, Hook, Key, Location, Move, Node, Path, Tier, Tiering,
    Transport,
};
use scheduling::time::Instant;
use serde_json::json;

/// The wasm32 module of every program crate under `tests/programs`, built once per test process
/// into a target directory of the test's own, so the build does not wait for the lock of the
/// build that runs the tests, and read from the artifacts cargo's JSON messages name.
fn wasm(name: &str) -> Vec<u8> {
    static MODULES: OnceLock<BTreeMap<String, Vec<u8>>> = OnceLock::new();

    let modules = MODULES.get_or_init(|| {
        let packages = ["program-kv"];
        let mut build = Command::new(env!("CARGO"));
        build
            .args(["build", "--release", "--locked", "--offline", "--lib"])
            .args(["--message-format=json-render-diagnostics"])
            .args(["--target", "wasm32-unknown-unknown"])
            .arg("--target-dir")
            .arg(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("programs"));
        for package in packages {
            build.args(["--package", package]);
        }
        let build = build.output().unwrap();
        assert!(
            build.status.success(),
            "building the programs: {}",
            String::from_utf8_lossy(&build.stderr)
        );

        build
            .stdout
            .split(|byte| *byte == b'\n')
            .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
            .filter(|message| message["reason"] == "compiler-artifact")
            .flat_map(|message| message["filenames"].as_array().cloned().unwrap_or_default())
            .filter_map(|file| file.as_str().map(PathBuf::from))
            .filter(|file| {
                file.extension()
                    .is_some_and(|extension| extension == "wasm")
            })
            .map(|file| {
                let stem = file.file_stem().unwrap().to_str().unwrap().to_owned();
                (stem, std::fs::read(&file).unwrap())
            })
            .collect()
    });
    modules[&format!("program_{name}")].clone()
}

/// A budget far above what the programs spend.
const BUDGET: Budget = Budget {
    fuel: 50_000_000,
    per_byte: 200,
    memory: 64 << 20,
};

/// An embedder that answers only `uniserve.log`: a Storage Server.
#[derive(Clone, Default)]
struct Logger {
    logs: Arc<Mutex<Vec<(Level, String)>>>,
}

impl Host for Logger {
    fn log(&mut self, level: Level, text: &str) {
        self.logs.lock().unwrap().push((level, text.to_owned()));
    }
}

/// A module states its kind and the version of the interface it was compiled against.
#[test]
fn a_module_states_its_kind() {
    let version = scheduling::program::INTERFACE_VERSION;
    assert_eq!(program::kind(&wasm("kv")), Ok((Kind::Kv, version)));
    assert_eq!(
        Module::<Logger>::new(&wasm("kv")).unwrap().kind(),
        Kind::Kv
    );

    // A module of no kind is no program.
    let error = program::kind(b"\0asm\x01\0\0\0").err();
    assert!(matches!(error, Some(Error::Load(_))), "{error:?}");
}

/// The KV program answers both hooks of one instance: a handoff's path, and the tiering
/// hook's demotions.
#[test]
fn a_kv_program_answers_both_hooks() {
    let module = Module::<Logger>::new(&wasm("kv")).unwrap();
    let mut kv = Instance::new(
        &module,
        Logger::default(),
        &BUDGET,
        &json!({ "watermark": 0.5 }),
    )
    .unwrap();

    let mut handoff = Handoff {
        pages: 4,
        tail: 10,
        found: vec![
            Found {
                tier: Tier::Store,
                pages: 4,
            },
            Found {
                tier: Tier::Host,
                pages: 4,
            },
        ],
        local: false,
        transports: vec![Transport::Mooncake],
    };
    let path: Path = kv.step(&Hook::<_, &Tiering>::Handoff(&handoff)).unwrap();
    assert_eq!(path, Path::Pull(Tier::Host));

    handoff.found.clear();
    let path: Path = kv.step(&Hook::<_, &Tiering>::Handoff(&handoff)).unwrap();
    assert_eq!(path, Path::Push(Transport::Mooncake));

    let keys: Vec<Key> = (0..5).map(|byte| Key([byte; 32])).collect();
    let tiering = Tiering {
        time: Instant(0),
        directory: Directory {
            nodes: vec![Node {
                name: "gb200-a".into(),
                tiers: vec![Holding {
                    tier: Tier::Device,
                    keys: keys.clone(),
                    capacity: 6,
                }],
            }],
            store: Vec::new(),
        },
    };
    let moves: Vec<Move> = kv.step(&Hook::<&Handoff, _>::Tiering(&tiering)).unwrap();
    let device = Location {
        node: 0,
        tier: Tier::Device,
    };
    let host = Location {
        node: 0,
        tier: Tier::Host,
    };
    assert_eq!(
        moves,
        keys[..2]
            .iter()
            .map(|&key| Move {
                key,
                from: device,
                to: host,
                copy: false
            })
            .collect::<Vec<_>>()
    );

    // The state of both hooks survives a restart.
    let saved = kv.save().unwrap();
    let mut restored = Instance::restore(&module, Logger::default(), &BUDGET, &saved).unwrap();
    assert_eq!(restored.save().unwrap(), saved);
}

/// Bytes that are not a program module are refused when loaded.
#[test]
fn bytes_that_are_not_a_program_do_not_load() {
    let error = Module::<Logger>::new(b"\0asm but not really").err();
    assert!(matches!(error, Some(Error::Load(_))), "{error:?}");

    // A module without the program interface's exports.
    let error = Module::<Logger>::new(b"\0asm\x01\0\0\0").err();
    assert!(matches!(error, Some(Error::Load(_))), "{error:?}");
}
