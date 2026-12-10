//! Unified [`hlse::Checkpointable`] soft-state save and restore dispatch for all four policy
//! interfaces (`Schedule`, `Allocator`, `KvConnector`, `Controller`).

use hlse::interface::Interface;

use crate::{Registry, Result};

/// The four `hlse::Checkpointable` policy interfaces sharing one soft-state persistence contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PolicyKind {
    /// Batch scheduling policy (`hlse::schedule::Schedule`).
    Schedule,
    /// Storage placement and migration policy (`hlse::allocator::Allocator`).
    Allocator,
    /// Prefill-to-decode KV transfer routing policy (`hlse::kv::KvConnector`).
    KvConnector,
    /// Deployment control and update-judgment policy (`hlse::controller::Controller`).
    Controller,
}

impl PolicyKind {
    /// All four `Checkpointable` policy interfaces in canonical order.
    pub const ALL: [Self; 4] = [
        Self::Schedule,
        Self::Allocator,
        Self::KvConnector,
        Self::Controller,
    ];

    /// Interface name registered in [`Registry`].
    pub const fn interface(self) -> &'static str {
        match self {
            Self::Schedule => <dyn hlse::schedule::Schedule as Interface>::NAME,
            Self::Allocator => <dyn hlse::allocator::Allocator as Interface>::NAME,
            Self::KvConnector => <dyn hlse::kv::KvConnector as Interface>::NAME,
            Self::Controller => <dyn hlse::controller::Controller as Interface>::NAME,
        }
    }

    /// Resolves a policy interface name to its [`PolicyKind`].
    pub fn from_interface(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.interface() == name)
    }

    /// ABI method index of [`hlse::Checkpointable::save`] on this policy interface.
    pub const fn save_method(self) -> u32 {
        match self {
            Self::Schedule => <dyn hlse::schedule::Schedule>::SAVE,
            Self::Allocator => hlse::abi::allocator::SAVE,
            Self::KvConnector => <dyn hlse::kv::KvConnector>::SAVE,
            Self::Controller => <dyn hlse::controller::Controller>::SAVE,
        }
    }

    /// ABI method index of [`hlse::Checkpointable::restore`] on this policy interface.
    pub const fn restore_method(self) -> u32 {
        match self {
            Self::Schedule => <dyn hlse::schedule::Schedule>::RESTORE,
            Self::Allocator => hlse::abi::allocator::RESTORE,
            Self::KvConnector => <dyn hlse::kv::KvConnector>::RESTORE,
            Self::Controller => <dyn hlse::controller::Controller>::RESTORE,
        }
    }
}

impl Registry {
    /// Saves opaque soft state from the policy implementation of `kind` registered at `key` via
    /// [`hlse::Checkpointable::save`].
    pub fn save_policy(&mut self, kind: PolicyKind, key: &str) -> Result<Vec<u8>> {
        self.call(kind.interface(), key, kind.save_method(), &())
    }

    /// Restores opaque soft state into the policy implementation of `kind` registered at `key`
    /// via [`hlse::Checkpointable::restore`].
    ///
    /// Empty state bytes are a no-op so stateless defaults incur no crossing.
    pub fn restore_policy(&mut self, kind: PolicyKind, key: &str, state: Vec<u8>) -> Result<()> {
        if state.is_empty() {
            return Ok(());
        }
        self.call(kind.interface(), key, kind.restore_method(), &(state,))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Budget, Module, Objects};

    /// Builds a minimal wasm32 policy module that registers one stateful implementation for `kind`
    /// at `key`, storing the raw postcard-encoded `restore` argument bytes and echoing them back
    /// from `save` (or returning a default non-empty sentinel before the first `restore`).
    fn stateful_policy_module(kind: PolicyKind, key: &str) -> Module {
        let iface = kind.interface();
        let iface_len = iface.len();
        let key_len = key.len();
        let key_off = 64usize;
        let default_reply = hlse::interface::output(&vec![0xAB_u8, 0xCD_u8]).unwrap();
        let default_len = default_reply.len();
        let default_hex: String = default_reply.iter().map(|b| format!("\\{b:02x}")).collect();
        let ok_unit = hlse::interface::output(&()).unwrap();
        let ok_unit_len = ok_unit.len();
        let ok_unit_hex: String = ok_unit.iter().map(|b| format!("\\{b:02x}")).collect();

        // Linear memory layout:
        //   0..64:        interface name
        //   64..128:      key name
        //   128..160:     default `save` reply (`Ok(Vec<u8>([0xAB, 0xCD]))`)
        //   160..192:     `restore` reply (`Ok(())`)
        //   511:          `0x00` Result::Ok tag byte preceding the stored `Vec<u8>` at 512..
        //   512..1024:    scratch / stored postcard `(Vec<u8>,)` bytes (identical to `Vec<u8>`)
        let wat = format!(
            r#"(module
                (@custom "hlse_abi" "{identity}")
                (import "hlse" "register" (func $register (param i32 i32 i32 i32 i32 i32) (result i32)))
                (memory (export "memory") 1)
                (data (i32.const 0) "{iface}")
                (data (i32.const {key_off}) "{key}")
                (data (i32.const 128) "{default_hex}")
                (data (i32.const 160) "{ok_unit_hex}")
                (global $len (mut i32) (i32.const 0))
                (func (export "hlse_alloc") (param $n i32) (result i32)
                    (i32.const 512))
                (func (export "hlse_free") (param i32 i32))
                (func (export "hlse_invoke")
                    (param $dispatch i32) (param $entry i32) (param $method i32)
                    (param $in_ptr i32) (param $in_len i32) (result i64)
                    (if (i32.eq (local.get $method) (i32.const {save}))
                        (then
                            (if (i32.eqz (global.get $len))
                                (then
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 128)) (i64.const 32))
                                        (i64.extend_i32_u (i32.const {default_len})))))
                                (else
                                    (return (i64.or
                                        (i64.shl (i64.extend_i32_u (i32.const 511)) (i64.const 32))
                                        (i64.extend_i32_u (i32.add (global.get $len) (i32.const 1)))))))))
                    (if (i32.eq (local.get $method) (i32.const {restore}))
                        (then
                            (global.set $len (local.get $in_len))
                            (return (i64.or
                                (i64.shl (i64.extend_i32_u (i32.const 160)) (i64.const 32))
                                (i64.extend_i32_u (i32.const {ok_unit_len}))))))
                    (unreachable))
                (func (export "main") (param i32 i32) (result i32)
                    (drop (call $register
                        (i32.const 0) (i32.const {iface_len})
                        (i32.const {key_off}) (i32.const {key_len})
                        (i32.const 1) (i32.const 0)))
                    i32.const 0))"#,
            identity = hlse::abi::IDENTITY,
            save = kind.save_method(),
            restore = kind.restore_method(),
        );
        Module::new(&wat::parse_str(&wat).expect("policy wat parses"))
            .expect("policy wasm compiles")
    }

    /// All four `Checkpointable` policy interfaces (`Schedule`, `Allocator`, `KvConnector`,
    /// `Controller`) resolve through the exact same `PolicyKind` + `Registry::{save,restore}_policy`
    /// path and round-trip soft state across independent registry instances.
    #[test]
    fn all_four_policy_interfaces_roundtrip_through_unified_registry_api() {
        let cases = [
            (PolicyKind::Schedule, "schedule"),
            (PolicyKind::Allocator, "allocator"),
            (PolicyKind::KvConnector, "kv"),
            (PolicyKind::Controller, "layout"),
        ];
        for (kind, key) in cases {
            assert_eq!(PolicyKind::from_interface(kind.interface()), Some(kind));
            let module = stateful_policy_module(kind, key);

            // Instance 1 saves its default state and mutates it via restore.
            let mut reg1 = Registry::new(None, Some(&module), Objects::empty(), Budget::MODEL)
                .expect("open reg1");
            assert_eq!(
                reg1.save_policy(kind, key).expect("save default"),
                vec![0xAB, 0xCD]
            );

            let updated = format!("state-for-{}-{key}", kind.interface()).into_bytes();
            reg1.restore_policy(kind, key, updated.clone())
                .expect("restore updated state");
            let saved = reg1.save_policy(kind, key).expect("save updated state");
            assert_eq!(saved, updated);

            // Instance 2 (simulating new engine/epoch) restores the saved bytes cleanly.
            let mut reg2 = Registry::new(None, Some(&module), Objects::empty(), Budget::MODEL)
                .expect("open reg2");
            reg2.restore_policy(kind, key, saved)
                .expect("restore on reg2");
            assert_eq!(
                reg2.save_policy(kind, key).expect("verify on reg2"),
                updated
            );
        }
    }
}
