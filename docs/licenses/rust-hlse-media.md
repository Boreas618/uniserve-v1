<!-- Third-party license inventory (enforced by `cargo-deny` via `just licenses`). -->

# hlse-media

The `hlse-media` executable of the `hlse-media` distribution, built with the `vendored` feature that links the FFmpeg and libx264 it builds; the component as a whole is GPL-3.0-or-later (`backends/media/package/NOTICE`). FFmpeg and libx264 are C libraries, not crates: `docs/licenses.md` lists them.

165 crates for `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`: 109 linked, 56 used only by the build.

| Crate | Version | License | Source | Use | Native library |
|---|---|---|---|---|---|
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 | crates.io | linked |  |
| aho-corasick | 1.1.4 | Unlicense OR MIT | crates.io | build |  |
| anstream | 1.0.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| anstyle | 1.0.14 | MIT OR Apache-2.0 | crates.io | linked |  |
| anstyle-parse | 1.0.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| anstyle-query | 1.1.5 | MIT OR Apache-2.0 | crates.io | linked |  |
| anyhow | 1.0.104 | MIT OR Apache-2.0 | crates.io | linked |  |
| autocfg | 1.5.1 | Apache-2.0 OR MIT | crates.io | build |  |
| beef | 0.5.2 | MIT OR Apache-2.0 | crates.io | build |  |
| bitflags | 2.13.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| block-buffer | 0.10.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| bytemuck | 1.25.0 | Zlib OR Apache-2.0 OR MIT | crates.io | linked |  |
| byteorder-lite | 0.1.0 | Unlicense OR MIT | crates.io | linked |  |
| bytes | 1.11.1 | MIT | crates.io | linked |  |
| cc | 1.2.63 | MIT OR Apache-2.0 | crates.io | build |  |
| cfg-if | 1.0.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| clap | 4.6.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| clap_builder | 4.6.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| clap_derive | 4.6.1 | MIT OR Apache-2.0 | crates.io | build |  |
| clap_lex | 1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| cobs | 0.3.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| color_quant | 1.1.0 | MIT | crates.io | linked |  |
| colorchoice | 1.0.5 | MIT OR Apache-2.0 | crates.io | linked |  |
| convert_case | 0.4.0 | MIT | crates.io | build |  |
| cpufeatures | 0.2.17 | MIT OR Apache-2.0 | crates.io | linked |  |
| crc32fast | 1.5.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| crossbeam-utils | 0.8.21 | MIT OR Apache-2.0 | crates.io | linked |  |
| crypto-common | 0.1.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| deranged | 0.5.8 | MIT OR Apache-2.0 | crates.io | linked |  |
| digest | 0.10.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| either | 1.16.0 | MIT OR Apache-2.0 | crates.io | build |  |
| equivalent | 1.0.2 | Apache-2.0 OR MIT | crates.io | linked |  |
| errno | 0.3.14 | MIT OR Apache-2.0 | crates.io | linked |  |
| fastrand | 2.4.1 | Apache-2.0 OR MIT | crates.io | linked |  |
| fdeflate | 0.3.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| find-msvc-tools | 0.1.9 | MIT OR Apache-2.0 | crates.io | build |  |
| fixedbitset | 0.5.7 | MIT OR Apache-2.0 | crates.io | build |  |
| flate2 | 1.1.9 | MIT OR Apache-2.0 | crates.io | linked |  |
| float8 | 0.7.0 | MIT | crates.io | linked |  |
| fnv | 1.0.7 | Apache-2.0 / MIT | crates.io | build |  |
| foldhash | 0.1.5 | Zlib | crates.io | build |  |
| foldhash | 0.2.0 | Zlib | crates.io | linked |  |
| generic-array | 0.14.7 | MIT | crates.io | linked |  |
| getrandom | 0.4.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| gif | 0.14.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| half | 2.7.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| hashbrown | 0.15.5 | MIT OR Apache-2.0 | crates.io | build |  |
| hashbrown | 0.17.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| heck | 0.5.0 | MIT OR Apache-2.0 | crates.io | build |  |
| hlse | 2.0.0 | Apache-2.0 | workspace: sdk/hlse | linked |  |
| hlse-core | 2.0.0 | Apache-2.0 | workspace: core | linked |  |
| hlse-identity | 2.0.0 | Apache-2.0 | workspace: sdk/hlse/identity | build |  |
| hlse-macros | 2.0.0 | Apache-2.0 | workspace: sdk/hlse/macros | build |  |
| image | 0.25.10 | MIT OR Apache-2.0 | crates.io | linked |  |
| image-webp | 0.2.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| indexmap | 2.14.0 | Apache-2.0 OR MIT | crates.io | linked |  |
| is_terminal_polyfill | 1.70.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| itertools | 0.14.0 | MIT OR Apache-2.0 | crates.io | build |  |
| itoa | 1.0.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| lazy_static | 1.5.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| libc | 0.2.186 | MIT OR Apache-2.0 | crates.io | linked |  |
| linux-raw-sys | 0.12.1 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | crates.io | linked |  |
| log | 0.4.32 | MIT OR Apache-2.0 | crates.io | linked |  |
| logos | 0.15.1 | MIT OR Apache-2.0 | crates.io | build |  |
| logos | 0.16.1 | MIT OR Apache-2.0 | crates.io | build |  |
| logos-codegen | 0.15.1 | MIT OR Apache-2.0 | crates.io | build |  |
| logos-codegen | 0.16.1 | MIT OR Apache-2.0 | crates.io | build |  |
| logos-derive | 0.15.1 | MIT OR Apache-2.0 | crates.io | build |  |
| logos-derive | 0.16.1 | MIT OR Apache-2.0 | crates.io | build |  |
| matchers | 0.2.0 | MIT | crates.io | linked |  |
| media | 2.0.0 | Apache-2.0 | workspace: backends/media | linked |  |
| memchr | 2.8.1 | Unlicense OR MIT | crates.io | linked |  |
| memmap2 | 0.9.12 | MIT OR Apache-2.0 | crates.io | linked |  |
| miette | 7.6.0 | Apache-2.0 | crates.io | build |  |
| miette-derive | 7.6.0 | Apache-2.0 | crates.io | build |  |
| miniz_oxide | 0.8.9 | MIT OR Zlib OR Apache-2.0 | crates.io | linked |  |
| moxcms | 0.8.1 | BSD-3-Clause OR Apache-2.0 | crates.io | linked |  |
| multimap | 0.10.1 | MIT OR Apache-2.0 | crates.io | build |  |
| nu-ansi-term | 0.50.3 | MIT | crates.io | linked |  |
| num-conv | 0.2.2 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-integer | 0.1.46 | MIT OR Apache-2.0 | crates.io | linked |  |
| num-traits | 0.2.19 | MIT OR Apache-2.0 | crates.io | linked |  |
| num_threads | 0.1.7 | MIT OR Apache-2.0 | crates.io | linked |  |
| once_cell | 1.21.4 | MIT OR Apache-2.0 | crates.io | linked |  |
| petgraph | 0.8.3 | MIT OR Apache-2.0 | crates.io | build |  |
| pin-project-lite | 0.2.19 | Apache-2.0 OR MIT | crates.io | linked |  |
| pkg-config | 0.3.33 | MIT OR Apache-2.0 | crates.io | build |  |
| png | 0.18.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| postcard | 1.1.3 | MIT OR Apache-2.0 | crates.io | linked |  |
| powerfmt | 0.2.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| prettyplease | 0.2.37 | MIT OR Apache-2.0 | crates.io | build | prettyplease02 |
| proc-macro2 | 1.0.106 | MIT OR Apache-2.0 | crates.io | build |  |
| prost | 0.14.4 | Apache-2.0 | crates.io | linked |  |
| prost-build | 0.14.4 | Apache-2.0 | crates.io | build |  |
| prost-derive | 0.14.4 | Apache-2.0 | crates.io | build |  |
| prost-reflect | 0.16.5 | MIT OR Apache-2.0 | crates.io | build |  |
| prost-types | 0.14.4 | Apache-2.0 | crates.io | build |  |
| proto | 2.0.0 | Apache-2.0 | workspace: sdk/proto | linked |  |
| proto-derive | 2.0.0 | Apache-2.0 | workspace: sdk/proto/derive | build |  |
| protox | 0.9.1 | MIT OR Apache-2.0 | crates.io | build |  |
| protox-parse | 0.9.0 | MIT OR Apache-2.0 | crates.io | build |  |
| pxfm | 0.1.29 | BSD-3-Clause OR Apache-2.0 | crates.io | linked |  |
| quick-error | 2.0.1 | MIT/Apache-2.0 | crates.io | linked |  |
| quote | 1.0.46 | MIT OR Apache-2.0 | crates.io | build |  |
| regex | 1.12.3 | MIT OR Apache-2.0 | crates.io | build |  |
| regex-automata | 0.4.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| regex-syntax | 0.8.10 | MIT OR Apache-2.0 | crates.io | linked |  |
| rmp | 0.8.15 | MIT | crates.io | linked |  |
| rmp-serde | 1.3.1 | MIT | crates.io | linked |  |
| rustc_version | 0.4.1 | MIT OR Apache-2.0 | crates.io | build |  |
| rustix | 1.1.6 | Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT | crates.io | linked |  |
| semver | 1.0.28 | MIT OR Apache-2.0 | crates.io | build |  |
| serde | 1.0.228 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_bytes | 0.11.19 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_core | 1.0.228 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_derive | 1.0.228 | MIT OR Apache-2.0 | crates.io | build |  |
| serde_json | 1.0.150 | MIT OR Apache-2.0 | crates.io | linked |  |
| serde_spanned | 1.1.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| service | 2.0.0 | Apache-2.0 | workspace: sdk/service | linked |  |
| sha2 | 0.10.9 | MIT OR Apache-2.0 | crates.io | linked |  |
| sharded-slab | 0.1.7 | MIT | crates.io | linked |  |
| shlex | 2.0.1 | MIT OR Apache-2.0 | crates.io | build |  |
| signal-hook-registry | 1.4.8 | MIT OR Apache-2.0 | crates.io | linked |  |
| simd-adler32 | 0.3.9 | MIT | crates.io | linked |  |
| smallvec | 1.15.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| storage | 2.0.0 | Apache-2.0 | workspace: sdk/storage | linked |  |
| strsim | 0.11.1 | MIT | crates.io | linked |  |
| strum | 0.27.2 | MIT | crates.io | linked |  |
| strum_macros | 0.27.2 | MIT | crates.io | build |  |
| syn | 2.0.118 | MIT OR Apache-2.0 | crates.io | build |  |
| synstructure | 0.13.2 | MIT | crates.io | build |  |
| tempfile | 3.27.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| thiserror | 2.0.18 | MIT OR Apache-2.0 | crates.io | linked |  |
| thiserror-impl | 2.0.18 | MIT OR Apache-2.0 | crates.io | build |  |
| thread_local | 1.1.9 | MIT OR Apache-2.0 | crates.io | linked |  |
| time | 0.3.47 | MIT OR Apache-2.0 | crates.io | linked |  |
| time-core | 0.1.8 | MIT OR Apache-2.0 | crates.io | linked |  |
| time-macros | 0.2.27 | MIT OR Apache-2.0 | crates.io | build |  |
| toml | 1.1.3+spec-1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| toml_datetime | 1.1.1+spec-1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| toml_parser | 1.1.2+spec-1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| toml_writer | 1.1.3+spec-1.1.0 | MIT OR Apache-2.0 | crates.io | linked |  |
| tracing | 0.1.44 | MIT | crates.io | linked |  |
| tracing-attributes | 0.1.31 | MIT | crates.io | build |  |
| tracing-core | 0.1.36 | MIT | crates.io | linked |  |
| tracing-log | 0.2.0 | MIT | crates.io | linked |  |
| tracing-subscriber | 0.3.23 | MIT | crates.io | linked |  |
| typenum | 1.20.1 | MIT OR Apache-2.0 | crates.io | linked |  |
| unicode-ident | 1.0.24 | (MIT OR Apache-2.0) AND Unicode-3.0 | crates.io | build |  |
| unicode-width | 0.1.14 | MIT OR Apache-2.0 | crates.io | build |  |
| utf8parse | 0.2.2 | Apache-2.0 OR MIT | crates.io | linked |  |
| version_check | 0.9.5 | MIT/Apache-2.0 | crates.io | build |  |
| verus_builtin | 0.0.0-2026-11-22-0344 | MIT | crates.io | linked |  |
| verus_builtin_macros | 0.0.0-2026-11-22-0344 | MIT | crates.io | build |  |
| verus_prettyplease | 0.0.0-2026-11-01-0251 | MIT OR Apache-2.0 | crates.io | build | prettyplease-verus02 |
| verus_state_machines_macros | 0.0.0-2026-11-22-0344 | MIT | crates.io | build |  |
| verus_syn | 0.0.0-2026-11-01-0251 | MIT OR Apache-2.0 | crates.io | build |  |
| vstd | 0.0.0-2026-11-22-0344 | MIT | crates.io | linked |  |
| weezl | 0.1.12 | MIT OR Apache-2.0 | crates.io | linked |  |
| winnow | 1.0.3 | MIT | crates.io | linked |  |
| zerocopy | 0.8.50 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io | linked |  |
| zerocopy-derive | 0.8.50 | BSD-2-Clause OR Apache-2.0 OR MIT | crates.io | build |  |
| zmij | 1.0.23 | MIT | crates.io | linked |  |
| zune-core | 0.5.1 | MIT OR Apache-2.0 OR Zlib | crates.io | linked |  |
| zune-jpeg | 0.5.15 | MIT OR Apache-2.0 OR Zlib | crates.io | linked |  |
