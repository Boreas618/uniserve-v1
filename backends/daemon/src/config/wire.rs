//! Flat TOML/serde wire codec for [`Config`].
//!
//! [`Config`] is decomposed in Rust into six cohesive domain structs (`checkpoint`, `placement`,
//! `engine`, `service`, `diagnostics`, `controls`), while its external `[package.metadata.hlse]`
//! table keeps flat top-level keys (`model`, `hosts`, `server_config`, ...).
//!
//! Implementing [`Serialize`] and [`Deserialize`] directly via `deserialize_struct("Config",
//! FIELDS, ...)` instead of `#[serde(flatten)]` preserves three invariants that `#[serde(flatten)]`
//! breaks:
//! - strict unknown-field rejection (`parse` / `parse_table`) with exact `serde_path_to_error`
//!   option paths;
//! - zero-buffering forward/backward lenient skipping under [`service::lenient::deserialize`]
//!   (`parse_printed`);
//! - compile-time exhaustiveness across all six domain structs so adding a field anywhere fails to
//!   compile until its wire key is declared here.

use std::collections::BTreeMap;
use std::fmt;

use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::{SerializeStruct as _, Serializer};
use serde::{Deserialize, Serialize};

use super::{
    CheckpointOptions, Config, DiagnosticsOptions, EngineOptions, NodeTopology, ServiceOptions,
    ServingControls,
};

macro_rules! config_wire {
    (
        $(
            $variant:ident => $key:literal : $section:ident . $field:ident $( [skip_if = $skip:path] )?,
        )*
    ) => {
        const FIELDS: &[&str] = &[$($key),*];

        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum Field {
            $($variant,)*
        }

        impl Field {
            const fn bit(self) -> u64 {
                1_u64 << (self as u8)
            }

            const fn name(self) -> &'static str {
                match self {
                    $(Self::$variant => $key,)*
                }
            }
        }

        struct FieldVisitor;

        impl Visitor<'_> for FieldVisitor {
            type Value = Field;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a configuration option name")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Field, E> {
                match value {
                    $($key => Ok(Field::$variant),)*
                    _ => Err(de::Error::unknown_field(value, FIELDS)),
                }
            }
        }

        impl<'de> Deserialize<'de> for Field {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                deserializer.deserialize_identifier(FieldVisitor)
            }
        }

        impl Serialize for Config {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut count = 0usize;
                $(
                    if config_wire!(@should_serialize self.$section.$field $(, $skip)?) {
                        count += 1;
                    }
                )*
                let mut state = serializer.serialize_struct("Config", count)?;
                $(
                    if config_wire!(@should_serialize self.$section.$field $(, $skip)?) {
                        state.serialize_field($key, &self.$section.$field)?;
                    }
                )*
                state.end()
            }
        }

        struct ConfigVisitor;

        impl<'de> Visitor<'de> for ConfigVisitor {
            type Value = Config;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a deployment configuration table")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Config, A::Error> {
                let mut config = Config::default();
                let mut seen = 0_u64;
                while let Some(field) = map.next_key::<Field>()? {
                    if (seen & field.bit()) != 0 {
                        return Err(de::Error::duplicate_field(field.name()));
                    }
                    seen |= field.bit();
                    match field {
                        $(
                            Field::$variant => {
                                config.$section.$field = map.next_value()?;
                            }
                        )*
                    }
                }
                Ok(config)
            }
        }

        impl<'de> Deserialize<'de> for Config {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                deserializer.deserialize_struct("Config", FIELDS, ConfigVisitor)
            }
        }
    };

    (@should_serialize $expr:expr) => {
        true
    };
    (@should_serialize $expr:expr, $skip:path) => {
        !$skip(&$expr)
    };
}

// Compile-time guard: every field of every domain sub-struct must be listed in `config_wire!`.
const _: fn(&Config) = |config: &Config| {
    let Config {
        checkpoint:
            CheckpointOptions {
                model: _,
                model_dir: _,
                served_model_name: _,
                max_model_len: _,
                lora: _,
                lora_dir: _,
                dtype: _,
                load_format: _,
                load: _,
                mm_processor_kwargs: _,
                chat: _,
                video: _,
                media: _,
            },
        placement:
            NodeTopology {
                tensor_parallel_size: _,
                data_parallel_size: _,
                worker_groups: _,
                replicas: _,
                hosts: _,
                engine_host: _,
                device: _,
            },
        engine:
            EngineOptions {
                package: _,
                builtins: _,
                max_running_requests: _,
                max_num_batched_tokens: _,
                max_logprobs: _,
                mem_fraction_static: _,
                kv_cache: _,
                scheduler: _,
                speculative: _,
                moe: _,
                cuda_graph: _,
                builder: _,
                worker: _,
            },
        service:
            ServiceOptions {
                server: _,
                admin: _,
                storage: _,
                migration: _,
                update: _,
                logging: _,
            },
        diagnostics:
            DiagnosticsOptions {
                sanitizer: _,
                profiling: _,
                kv_events: _,
            },
        controls:
            ServingControls {
                paused: _,
                asleep: _,
                flush: _,
                adapters: _,
            },
    } = config;
};

config_wire! {
    Model => "model": checkpoint.model,
    ModelDir => "model_dir": checkpoint.model_dir [skip_if = Option::is_none],
    ServedModelName => "served_model_name": checkpoint.served_model_name,
    MaxModelLen => "max_model_len": checkpoint.max_model_len,
    Lora => "lora": checkpoint.lora [skip_if = Option::is_none],
    LoraDir => "lora_dir": checkpoint.lora_dir [skip_if = Option::is_none],
    Dtype => "dtype": checkpoint.dtype,
    LoadFormat => "load_format": checkpoint.load_format [skip_if = Option::is_none],
    MmProcessorKwargs => "mm_processor_kwargs": checkpoint.mm_processor_kwargs,
    Package => "package": engine.package [skip_if = Option::is_none],
    Builtins => "builtins": engine.builtins [skip_if = Option::is_none],
    MaxRunningRequests => "max_running_requests": engine.max_running_requests,
    MaxNumBatchedTokens => "max_num_batched_tokens": engine.max_num_batched_tokens,
    MaxLogprobs => "max_logprobs": engine.max_logprobs,
    MemFractionStatic => "mem_fraction_static": engine.mem_fraction_static [skip_if = Option::is_none],
    TensorParallelSize => "tensor_parallel_size": placement.tensor_parallel_size,
    DataParallelSize => "data_parallel_size": placement.data_parallel_size,
    WorkerGroups => "worker_groups": placement.worker_groups [skip_if = Option::is_none],
    Replicas => "replicas": placement.replicas [skip_if = Vec::is_empty],
    Hosts => "hosts": placement.hosts,
    EngineHost => "engine_host": placement.engine_host,
    ServerConfig => "server_config": service.server,
    AdminConfig => "admin_config": service.admin,
    StorageConfig => "storage_config": service.storage,
    LoadConfig => "load_config": checkpoint.load,
    KvCacheConfig => "kv_cache_config": engine.kv_cache,
    SchedulerConfig => "scheduler_config": engine.scheduler,
    SpeculativeConfig => "speculative_config": engine.speculative [skip_if = Option::is_none],
    MigrationConfig => "migration_config": service.migration,
    UpdateConfig => "update_config": service.update,
    DeviceConfig => "device_config": placement.device,
    MoeConfig => "moe_config": engine.moe,
    CudaGraphConfig => "cuda_graph_config": engine.cuda_graph,
    BuilderConfig => "builder_config": engine.builder,
    WorkerConfig => "worker_config": engine.worker,
    SanitizerConfig => "sanitizer_config": diagnostics.sanitizer,
    ProfilingConfig => "profiling_config": diagnostics.profiling,
    KvEventsConfig => "kv_events_config": diagnostics.kv_events,
    LoggingConfig => "logging_config": service.logging,
    ChatConfig => "chat_config": checkpoint.chat,
    VideoConfig => "video_config": checkpoint.video,
    MediaConfig => "media_config": checkpoint.media,
    Paused => "paused": controls.paused,
    Asleep => "asleep": controls.asleep,
    Flush => "flush": controls.flush,
    Adapters => "adapters": controls.adapters [skip_if = BTreeMap::is_empty],
}

// Sanity check that every field fits in the `u64` duplicate-key bitmask.
const _: () = assert!(FIELDS.len() <= 64);
