//! The launch an engine process is started with (`hlse engine --launch <fd>`): one
//! inherited descriptor of a sealed anonymous file holding the process's [`EngineArgs`]. The
//! daemon starts every engine from its own image, so a launch is read by the build that wrote it.
//!
//! The engine takes the launch as its whole description: one option, no second account of what
//! the process is or which build it serves. The launch carries the epoch's engine configuration
//! inline, so the process reads nothing else the daemon wrote. It lives in no file system: the
//! daemon of the node that starts the engine writes it into a memfd, seals the memfd so its
//! contents can no longer change, and passes the descriptor to the process it starts
//! ([`inherit`]), which reads it whole in its first instruction; the memory goes with the last
//! descriptor. The launch's contents travel to that daemon in the spawn request
//! (`process::Spawn::launch`), so an engine on any node reads a launch of its own host.

use std::io;
use std::os::fd::{AsRawFd as _, OwnedFd};

use ::service::ProcessCommand;

use proto::config::EngineArgs;

/// A sealed memfd that holds `launch`, positioned at its start, for the process it starts to read
/// ([`inherit`]). The descriptor is close-on-exec in this process.
///
/// # Errors
///
/// Fails when the launch does not encode, or the memfd cannot be created, written or sealed.
pub(crate) fn memfd(launch: &EngineArgs) -> io::Result<OwnedFd> {
    let bytes = serde_json::to_vec(launch)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    ::service::sealed_memfd(c"hlse-launch", &bytes)
}

/// Has the process `command` starts inherit `launch` at its descriptor number, named by the
/// engine's launch option (`proto::LAUNCH_OPTION`) on its command line.
///
/// The command owns `launch` from here on and closes it when the command is dropped, so the
/// memfd stays open until the spawn has duplicated it. Close-on-exec is cleared only in the
/// forked child: no other process this daemon starts meanwhile inherits the launch.
pub(crate) fn inherit(command: &mut impl ProcessCommand, launch: OwnedFd) {
    let descriptor = launch.as_raw_fd().to_string();
    command
        .arg(proto::LAUNCH_OPTION.as_ref())
        .arg(descriptor.as_ref())
        .inherit_owned(launch);
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::io::{Read as _, Write as _};

    use serde_json::{Value, json};

    use super::*;

    /// The launch of a standby (engine 7) of epoch 12 beside the process of epoch 11 it succeeds,
    /// with the expert order its configuration states.
    fn launch() -> EngineArgs {
        use proto::request::wire::Predecessor;
        let mut engine_config =
            crate::config::engine_config(&crate::test_support::default_config())
                .expect("the configuration resolves");
        engine_config
            .moe
            .expert_order
            .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
        EngineArgs {
            engine_config,
            deployment: "model".to_owned(),
            epoch: 12,
            revision: 3,
            replica: 1,
            scheduler_base: 1,
            predecessor: Some(Predecessor {
                epoch: 11,
                ..Default::default()
            }),
            host: "host-0".to_owned(),
            // The interfaces are data the engine reads; no socket is opened here.
            requests: "unix:requests.sock".to_owned(),
            processes: "unix:processes.sock".to_owned(),
            engine: 7,
            module_keys: vec!["a".repeat(64)],
            devices: vec![0, 1],
            group: "engine".to_owned(),
            rank: 0,
            scheduler_node: true,
            world: None,
            standby_storage: crate::config::StandbyStorage::Resident,
            world_size: 1,
            weight_peers: Vec::new(),
            policy_states: Vec::new(),
        }
    }

    /// The launch states exactly the engine's fields, the epoch's engine
    /// configuration and the handover state among them, and the engine reads
    /// it back as the one type both sides use (`proto::config::EngineArgs`).
    /// A key the engine does not know is refused.
    #[test]
    fn a_launch_states_exactly_the_engines_fields() {
        let mut text = String::new();
        std::fs::File::from(memfd(&launch()).expect("the launch"))
            .read_to_string(&mut text)
            .expect("the launch reads");
        let value: Value = serde_json::from_str(&text).expect("JSON");
        let keys = value
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>();
        let expected = [
            "engine_config",
            "epoch",
            "revision",
            "replica",
            "scheduler_base",
            "predecessor",
            "deployment",
            "host",
            "requests",
            "processes",
            "engine",
            "module_keys",
            "devices",
            "group",
            "rank",
            "scheduler_node",
            "world",
            "standby_storage",
            "world_size",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<BTreeSet<_>>();
        assert_eq!(keys, expected);
        assert_eq!(value["engine"], json!(7));
        assert_eq!(value["deployment"], json!("model"));
        assert_eq!(value["epoch"], json!(12));
        assert_eq!(value["replica"], json!(1));
        assert_eq!(value["scheduler_base"], json!(1));
        assert_eq!(value["devices"], json!([0, 1]));
        assert_eq!(value["world_size"], json!(1));
        assert_eq!(value["predecessor"]["epoch"], json!(11));
        assert_eq!(
            value["engine_config"]["moe"]["expert_order"]["model.layers.0.mlp"],
            json!([1, 0])
        );
        assert!(value["engine_config"].is_object());

        // The engine reads back what the writer wrote, empty `weight_peers` and zero
        // `scheduler_base` are omitted on the wire, and non-default values round-trip.
        let read: EngineArgs = serde_json::from_str(&text).expect("the launch reads back");
        assert_eq!(read, launch());
        let mut zero_base = launch();
        zero_base.scheduler_base = 0;
        let mut zero_text = String::new();
        std::fs::File::from(memfd(&zero_base).expect("launch with zero scheduler_base"))
            .read_to_string(&mut zero_text)
            .expect("the launch reads");
        let zero_value: Value = serde_json::from_str(&zero_text).expect("JSON");
        assert!(zero_value.get("scheduler_base").is_none());
        let mut with_peers = launch();
        with_peers.weight_peers = vec!["10.0.0.1:9000".to_owned()];
        with_peers.scheduler_base = 4;
        let mut peers_file = std::fs::File::from(memfd(&with_peers).expect("launch with peers"));
        let mut peers_text = String::new();
        peers_file
            .read_to_string(&mut peers_text)
            .expect("the launch with peers reads");
        let peers_value: serde_json::Value =
            serde_json::from_str(&peers_text).expect("the launch with peers is JSON");
        assert_eq!(peers_value["weight_peers"], json!(["10.0.0.1:9000"]));
        assert_eq!(peers_value["scheduler_base"], json!(4));
        let decoded_peers: EngineArgs =
            serde_json::from_str(&peers_text).expect("the launch with peers reads back");
        assert_eq!(decoded_peers, with_peers);

        // A key this build does not know is refused.
        let mut extra = value;
        extra["generation"] = json!(7);
        serde_json::from_value::<EngineArgs>(extra).expect_err("an unknown key is refused");
    }

    /// A launch cannot change once written: the memfd refuses a write and a change of its size.
    #[test]
    fn a_launch_is_sealed() {
        let mut file = std::fs::File::from(memfd(&launch()).expect("the launch"));
        file.write_all(b"{}")
            .expect_err("a sealed launch refuses a write");
        file.set_len(0)
            .expect_err("a sealed launch refuses a change of its size");
    }
}
