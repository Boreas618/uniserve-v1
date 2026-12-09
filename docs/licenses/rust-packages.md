<!-- Third-party license inventory (enforced by `cargo-deny` via `just licenses`). -->

# Sysroot packages

The crates the packages of the installed sysroot (`<prefix>/share/hlse/packages`) build into a deployment's WebAssembly module. The sysroot holds these packages' sources and the lockfile; a deployment's build fetches the crates.io crates below on the host that builds it.

146 crates for `wasm32-unknown-unknown`: 113 linked, 33 used only by the build.

| Crate | Version | License | Source | Use | Native library |
|---|---|---|---|---|---|
| accept | 2.0.0 | Apache-2.0 | workspace: packages/kernels/accept | linked |  |
| actson | 2.1.0 | MIT | crates.io | linked |  |
| ahash | 0.8.12 | MIT OR Apache-2.0 | crates.io | linked |  |
| aho-corasick | 1.1.4 | Unlicense OR MIT | crates.io | linked |  |
| allocator-api2 | 0.2.21 | MIT OR Apache-2.0 | crates.io | linked |  |
| allocators | 2.0.0 | Apache-2.0 | workspace: packages/allocators | linked |  |
| autocfg | 1.5.1 | Apache-2.0 OR MIT | crates.io | build |  |
| base64 | 0.22.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| bit-set | 0.8.0 | Apache-2.0 OR MIT | crates.io | linked |  |
| bit-vec | 0.8.0 | Apache-2.0 OR MIT | crates.io | linked |  |
| block-buffer | 0.10.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| borrow-or-share | 0.2.4 | MIT-0 | crates.io | linked |  |
| btoi | 0.5.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| builtin-kernels | 2.0.0 | Apache-2.0 | workspace: packages/kernels/builtin-kernels | linked |  |
| bumpalo | 3.20.3 | MIT OR Apache-2.0 | crates.io | build |  |
| bytecount | 0.6.9 | Apache-2.0/MIT | crates.io | linked |  |
| cfg-if | 1.0.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| chat | 2.0.0 | Apache-2.0 | workspace: packages/chat | linked |  |
| cobs | 0.3.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| controllers | 2.0.0 | Apache-2.0 | workspace: packages/controllers | linked |  |
| convert_case | 0.4.0 | MIT | crates.io | build |  |
| cpufeatures | 0.2.17 | MIT OR Apache-2.0 | crates.io | build |  |
| crypto-common | 0.1.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| darling | 0.23.0 | MIT | crates.io | build |  |
| darling_core | 0.23.0 | MIT | crates.io | build |  |
| darling_macro | 0.23.0 | MIT | crates.io | build |  |
| data-encoding | 2.11.1 | MIT | crates.io | linked |  |
| deepseek-v41 | 2.0.0 | Apache-2.0 | workspace: packages/models/deepseek-v41 | linked |  |
| digest | 0.10.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| dynamo | 2.0.0 | Apache-2.0 | workspace: packages/protocols/dynamo | linked |  |
| either | 1.16.0 | MIT OR Apache-2.0 | crates.io | build |  |
| email_address | 0.2.9 | MIT | crates.io | linked |  |
| equivalent | 1.0.2 | Apache-2.0 OR MIT | crates.io | linked |  |
| ergo | 2.0.0 | Apache-2.0 | workspace: packages/models/ergo | linked |  |
| fancy-regex | 0.20.2 | MIT | crates.io | linked |  |
| float8 | 0.7.0 | MIT | crates.io | linked |  |
| fluent-uri | 0.4.1 | MIT | crates.io | linked |  |
| foldhash | 0.2.0 | Zlib | crates.io | linked |  |
| form_urlencoded | 1.2.3 | MIT OR Apache-2.0 | crates.io | linked |  |
| fraction | 0.17.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| fused-layers | 2.0.0 | Apache-2.0 | workspace: packages/kernels/fused-layers | linked |  |
| generic-array | 0.14.7 | MIT | crates.io | linked |  |
| getrandom | 0.3.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| graph-runner | 2.0.0 | Apache-2.0 | workspace: packages/runners/graph-runner | linked |  |
| half | 2.7.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| hashbrown | 0.17.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| heck | 0.5.0 | MIT OR Apache-2.0 | crates.io | build |  |
| hlse | 2.0.0 | Apache-2.0 | workspace: sdk/hlse | linked |  |
| hlse-builtins | 2.0.0 | Apache-2.0 | workspace: packages/builtins | linked |  |
| hlse-core | 2.0.0 | Apache-2.0 | workspace: core | linked |  |
| hlse-identity | 2.0.0 | Apache-2.0 | workspace: sdk/hlse/identity | build |  |
| hlse-macros | 2.0.0 | Apache-2.0 | workspace: sdk/hlse/macros | build |  |
| host-tier | 2.0.0 | Apache-2.0 | workspace: packages/tiers/host | linked |  |
| http-api | 2.0.0 | Apache-2.0 | workspace: packages/protocols/http-api | linked |  |
| ident_case | 1.0.1 | MIT/Apache-2.0 | crates.io | build |  |
| indexmap | 2.14.0 | Apache-2.0 OR MIT | crates.io | linked |  |
| itoa | 1.0.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| jsonschema | 0.61.2 | MIT | crates.io | linked |  |
| jsonschema-regex | 0.61.2 | MIT | crates.io | linked |  |
| jsonschema-value | 0.61.2 | MIT | crates.io | linked |  |
| kv-events | 2.0.0 | Apache-2.0 | workspace: packages/protocols/kv-events | linked |  |
| layers | 2.0.0 | Apache-2.0 | workspace: packages/layers | linked |  |
| libc | 0.2.186 | MIT OR Apache-2.0 | crates.io | build |  |
| lock_api | 0.4.14 | MIT OR Apache-2.0 | crates.io | linked |  |
| memchr | 2.8.1 | Unlicense OR MIT | crates.io | linked |  |
| memo-map | 0.3.3 | Apache-2.0 | crates.io | linked |  |
| micromap | 0.3.0 | MIT | crates.io | linked |  |
| minijinja | 2.24.0 | Apache-2.0 | crates.io | linked |  |
| minijinja-contrib | 2.24.0 | Apache-2.0 | crates.io | linked |  |
| minimax-h3 | 2.0.0 | Apache-2.0 | workspace: packages/models/minimax-h3 | linked |  |
| num | 0.4.3 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-bigint | 0.4.8 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-cmp | 0.1.0 | MIT/Apache-2.0 | crates.io | linked |  |
| num-complex | 0.4.6 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-integer | 0.1.46 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-iter | 0.1.46 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-rational | 0.4.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-traits | 0.2.19 | MIT OR Apache-2.0 | crates.io | linked |  |
| once_cell | 1.21.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| openai | 2.0.0 | Apache-2.0 | workspace: packages/protocols/openai | linked |  |
| outref | 0.5.2 | MIT | crates.io | linked |  |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 | crates.io | linked |  |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 | crates.io | linked |  |
| percent-encoding | 2.3.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| postcard | 1.1.3 | MIT OR Apache-2.0 | crates.io | linked |  |
| probes | 2.0.0 | Apache-2.0 | workspace: packages/probes | linked |  |
| proc-macro2 | 1.0.106 | MIT OR Apache-2.0 | crates.io | build |  |
| quote | 1.0.46 | MIT OR Apache-2.0 | crates.io | build |  |
| qwen3 | 2.0.0 | Apache-2.0 | workspace: packages/models/qwen3 | linked |  |
| qwen36 | 2.0.0 | Apache-2.0 | workspace: packages/models/qwen36 | linked |  |
| qwen4-exp | 2.0.0 | Apache-2.0 | workspace: packages/models/qwen4-exp | linked |  |
| ref-cast | 1.0.25 | MIT OR Apache-2.0 | crates.io | linked |  |
| ref-cast-impl | 1.0.25 | MIT OR Apache-2.0 | crates.io | build |  |
| referencing | 0.61.2 | MIT | crates.io | linked |  |
| regex | 1.12.3 | MIT OR Apache-2.0 | crates.io | linked |  |
| regex-automata | 0.4.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| regex-syntax | 0.8.10 | MIT OR Apache-2.0 | crates.io | linked |  |
| rmp | 0.8.15 | MIT | crates.io | linked |  |
| rmp-serde | 1.3.1 | MIT | crates.io | linked |  |
| rustversion | 1.0.22 | MIT OR Apache-2.0 | crates.io | build |  |
| schedules | 2.0.0 | Apache-2.0 | workspace: packages/schedules | linked |  |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde | 1.0.228 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde-json-fmt | 0.1.0 | MIT | crates.io | linked |  |
| serde_bytes | 0.11.19 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_core | 1.0.228 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_derive | 1.0.228 | MIT OR Apache-2.0 | crates.io | build |  |
| serde_json | 1.0.150 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_with | 3.21.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_with_macros | 3.21.0 | MIT OR Apache-2.0 | crates.io | build |  |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | crates.io | linked |  |
| smallvec | 1.15.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| smartstring | 1.0.1 | MPL-2.0+ | crates.io | linked |  |
| sql-query | 2.0.0 | Apache-2.0 | workspace: packages/protocols/sql-query | linked |  |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| strsim | 0.11.1 | MIT | crates.io | build |  |
| strum | 0.28.0 | MIT | crates.io | linked |  |
| strum_macros | 0.28.0 | MIT | crates.io | build |  |
| syn | 2.0.118 | MIT OR Apache-2.0 | crates.io | build |  |
| synstructure | 0.13.2 | MIT | crates.io | build |  |
| telemetry | 2.0.0 | Apache-2.0 | workspace: packages/protocols/telemetry | linked |  |
| thiserror | 2.0.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| thiserror-ext | 0.3.0 | Apache-2.0 | crates.io | linked |  |
| thiserror-ext-derive | 0.3.0 | Apache-2.0 | crates.io | build |  |
| thiserror-impl | 2.0.18 | MIT OR Apache-2.0 | crates.io | build |  |
| typenum | 1.20.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| unicode-general-category | 1.1.0 | Apache-2.0 | crates.io | linked |  |
| unicode-ident | 1.0.24 | (MIT OR Apache-2.0) AND Unicode-3.0 | crates.io | linked |  |
| unicode-normalization-alignments | 0.1.12 | MIT/Apache-2.0 | crates.io | linked |  |
| uuid-simd | 0.8.0 | MIT | crates.io | linked |  |
| version_check | 0.9.5 | MIT/Apache-2.0 | crates.io | build |  |
| verus_builtin | 0.0.0-2026-11-22-0344 | MIT | crates.io | linked |  |
| verus_builtin_macros | 0.0.0-2026-11-22-0344 | MIT | crates.io | build |  |
| verus_prettyplease | 0.0.0-2026-11-01-0251 | MIT OR Apache-2.0 | crates.io | build | prettyplease-verus02 |
| verus_state_machines_macros | 0.0.0-2026-11-22-0344 | MIT | crates.io | build |  |
| verus_syn | 0.0.0-2026-11-01-0251 | MIT OR Apache-2.0 | crates.io | build |  |
| vsimd | 0.8.0 | MIT | crates.io | linked |  |
| vstd | 0.0.0-2026-11-22-0344 | MIT | crates.io | linked |  |
| wasm-bindgen | 0.2.122 | MIT OR Apache-2.0 | crates.io | linked |  |
| wasm-bindgen-macro | 0.2.122 | MIT OR Apache-2.0 | crates.io | build |  |
| wasm-bindgen-macro-support | 0.2.122 | MIT OR Apache-2.0 | crates.io | build |  |
| wasm-bindgen-shared | 0.2.122 | MIT OR Apache-2.0 | crates.io | linked | wasm_bindgen |
| xxhash-rust | 0.8.21 | BSL-1.0 | crates.io | linked |  |
| zerocopy | 0.8.50 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io | linked |  |
| zerocopy-derive | 0.8.50 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io | build |  |
| zmij | 1.0.23 | MIT | crates.io | linked |  |
