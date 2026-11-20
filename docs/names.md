# Renamed names

A documented option, metric, wire or API name that changed is listed here beside the name it replaced, so that a client, a dashboard or a deployment file that still reads the former name finds the current one. Protobuf fields keep their numbers, so an encoding is read the same under either name.

| Former name | Current name | Where |
| --- | --- | --- |
| `canvas_rule` | `resolution_rule` | `video.model` of `/v1/capabilities` ([MiniMax-H3](minimax_h3/minimax_h3.md#start-the-server)) |
| `uniserve.request.Canvas` | `uniserve.request.Resolution` | the engine interface's video messages (`crates/proto/src/request.proto`) |
| `VideoClip.canvas` | `VideoClip.resolution` | the engine interface's video messages |
| `VideoDenoiser.canvases`, `ServedCanvas.canvas` | `VideoDenoiser.resolutions`, `ServedResolution.resolution` | a MiniMax-H3 denoiser's description in `EngineInfo.video_denoiser` (`crates/processing/src/minimax_h3/wire.rs`) |
| `outcome` label of `uniserve_requests_total` | `finish_reason` | the observation store's `stats` ([admin](admin.md#observation)) |
| `outcome` field of a `request` event | `finish_reason` | the observation store's `events` ([admin](admin.md#observation)) |
| `outcome` label of `uniserve_scheduler_domain_calls_total` | `status` | the observation store's `stats` |
| `outcome` field of a Storage Server trace's `request` event | `status` | `storage_config.server_trace` |
| `outcome` field of the convergence trace's `ended` input | `result` | the leader's `trace` ([configuration](configuration.md)) |
| `GenerationRequest.hand_off` | `GenerationRequest.transfer` | the engine interface's requests (`crates/proto/src/request.proto`, field 19) |
| `daemon::package::revision::Outcome` | `daemon::package::revision::Status` | the daemon's API |
| `engine::worker::completion::Outcome` | `engine::worker::completion::Status` | the engine's API |
| `service::Handed` | `service::SocketHandoff` | the service library's API |
| `platform::Budget::book` | `platform::Budget::reserve` | the platform library's API |
| `storage::protocol::ANSWER` | `storage::protocol::RESPONSE` | the Storage Server protocol's API (how long another host's server may take to respond) |
| `uniserve::ops::Conv3dArgs::geometry` | `uniserve::ops::Conv3dArgs::config` | the interface crate's `conv3d` operator (`crates/uniserve/src/ops/functional.rs`) |
| `chunked_rms_norm::Chunked` | `chunked_rms_norm::ChunkedAddRmsNorm` | the kernel package `packages/chunked-rms-norm` |
| `engine::runner::graphs::Plan` | `Graphs::examine` returns `(capture, rehearse)` | the engine's API |
| `proto::Agreed` | `proto::Version` | the engine interface's agreed version (`crates/proto/src/lib.rs`) |
| `proto::config::Inherited` | `proto::config::Sockets` | a launch's inherited sockets (`EngineArgs`) |
| `proto::admin::Throttled` | `proto::admin::Throttles` | an update report's throttles (`UpdateReport`) |
| `storage::client::Waited` | `storage::client::Wait` | the storage client's API |
| `media::Displayed` | `media::DisplaySize` | the media library's API |
| `ops::profiler::Entered` | `ops::profiler::Range` | the operator library's API |
| `storage::Access` (`ReadOnly`, `Exclusive`) | `storage::Sharing` (`Shared`, `Private`) | block sharing state in `uniserve-core` and `storage` (`specs/core.md` §11); `Access` (`Read`, `Write`) now names handle access rights only |
| `storage::runtime::Tier` (enum) | `storage::runtime::Medium` (enum); `uniserve::tier::Tier` (`#[interface]`) | `Tier` now names the off-device storage tier interface (`holds`, `get`, `put`) |
| `registry::Host` (52-method trait) | Two-sided `#[interface]` base objects (`Tensor`, `Checkpoint`, `Module`, `Graph`, `Queue`, `Request`, `Span`, `Series`, `Connection`, `DeviceMesh`, `Tier`) | `crates/uniserve/src/objects.rs` and `crates/registry` |
| `load/<dtype>` | `load/<load_format>/<dtype>` | weight-loading operator keys (`load/safetensors/<dtype>`, `load/dummy`) |
| `Scheduler::fail_starved` | `Fault::Stalled` + `Registry::unregister("Schedule", "schedule")` | starvation watchdog fallback to built-in `arrival` (`specs/core.md` §4.2–§4.3) |
