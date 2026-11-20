//! Serde wire adapters for [`uniserve_core`] types serialized across daemon `exec` handoffs.
//!
//! `uniserve-core` has no `serde` dependency; these adapters preserve the exact JSON and
//! MessagePack wire formats previously derived on [`uniserve_core::connections`] types.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use uniserve_core::connections::{ConnId, ConnState, ConnectionRecord, EngineGen, HandoffSnapshot, ListenerId};

pub(crate) mod conn_state {
    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "ConnState")]
    #[serde(rename = "ConnState")]
    pub(super) enum Def {
        Unused,
        Open,
        Closed,
    }
}

pub(crate) mod connection_record {
    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "ConnectionRecord")]
    #[serde(rename = "ConnectionRecord")]
    pub(super) struct Def {
        #[serde(with = "super::conn_state::Def")]
        state: ConnState,
        rx_buf: Vec<u8>,
        rx_off: usize,
        tx_buf: Vec<u8>,
        tx_off: usize,
    }

    pub(super) struct Ref<'a>(pub(super) &'a ConnectionRecord);

    impl Serialize for Ref<'_> {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            Def::serialize(self.0, serializer)
        }
    }

    #[derive(Deserialize)]
    #[serde(transparent)]
    pub(super) struct Owned(#[serde(with = "Def")] pub(super) ConnectionRecord);
}

mod btreemap_connection_record {
    use super::*;

    pub(super) fn serialize<S: Serializer>(
        value: &BTreeMap<ConnId, ConnectionRecord>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        serializer.collect_map(
            value
                .iter()
                .map(|(k, v)| (k, connection_record::Ref(v))),
        )
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<BTreeMap<ConnId, ConnectionRecord>, D::Error> {
        let map = BTreeMap::<ConnId, connection_record::Owned>::deserialize(deserializer)?;
        Ok(map.into_iter().map(|(k, v)| (k, v.0)).collect())
    }
}

pub(crate) mod handoff_snapshot {
    use super::*;

    #[derive(Serialize, Deserialize)]
    #[serde(remote = "HandoffSnapshot")]
    #[serde(rename = "HandoffSnapshot")]
    struct Def {
        listeners: Vec<ListenerId>,
        #[serde(with = "super::btreemap_connection_record")]
        connections: BTreeMap<ConnId, ConnectionRecord>,
        exec_count: u64,
        engine_alive: bool,
        engine_gen: EngineGen,
        loss_count: u64,
    }

    pub(crate) fn serialize<S: Serializer>(
        value: &HandoffSnapshot,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        Def::serialize(value, serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<HandoffSnapshot, D::Error> {
        Def::deserialize(deserializer)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde::{Deserialize, Serialize};
    use uniserve_core::connections::{ConnState, ConnectionRecord, HandoffSnapshot};

    #[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
    struct Wrapper {
        #[serde(with = "super::handoff_snapshot")]
        machine: HandoffSnapshot,
    }

    fn sample_snapshot() -> HandoffSnapshot {
        let mut connections = BTreeMap::new();
        connections.insert(
            7,
            ConnectionRecord {
                state: ConnState::Open,
                rx_buf: vec![1, 2, 3],
                rx_off: 2,
                tx_buf: vec![4, 5],
                tx_off: 1,
            },
        );
        connections.insert(
            9,
            ConnectionRecord {
                state: ConnState::Closed,
                rx_buf: Vec::new(),
                rx_off: 0,
                tx_buf: Vec::new(),
                tx_off: 0,
            },
        );
        HandoffSnapshot {
            listeners: vec![0, 3],
            connections,
            exec_count: 2,
            engine_alive: true,
            engine_gen: 5,
            loss_count: 1,
        }
    }

    #[test]
    fn handoff_snapshot_round_trips_in_json_and_msgpack() {
        let value = Wrapper {
            machine: sample_snapshot(),
        };

        let json = serde_json::to_value(&value).unwrap();
        assert_eq!(json["machine"]["connections"]["7"]["state"], "Open");
        assert_eq!(json["machine"]["connections"]["9"]["state"], "Closed");
        assert_eq!(json["machine"]["exec_count"], 2);
        let from_json: Wrapper = serde_json::from_value(json).unwrap();
        assert_eq!(from_json, value);

        let encoded = service::msgpack::encode(&value).unwrap();
        let from_mp: Wrapper = service::msgpack::decode(&encoded).unwrap();
        assert_eq!(from_mp, value);
    }
}
