# Renamed names

A documented option, metric, wire or API name that changed is listed here beside the name it replaced, so that a client, a dashboard or a deployment file that still reads the former name finds the current one. Protobuf fields keep their numbers, so an encoding is read the same under either name.

| Former name | Current name | Where |
| --- | --- | --- |
| `canvas_rule` | `resolution_rule` | `video.model` of `/v1/capabilities` ([MiniMax-H3](minimax_h3/minimax_h3.md#start-the-server)) |
| `uniserve.request.Canvas` | `uniserve.request.Resolution` | the engine interface's video messages (`crates/proto/src/request.proto`) |
| `VideoClip.canvas` | `VideoClip.resolution` | the engine interface's video messages |
| `VideoDenoiser.canvases`, `ServedCanvas.canvas` | `VideoDenoiser.resolutions`, `ServedResolution.resolution` | a MiniMax-H3 denoiser's description in `EngineInfo.video_denoiser` (`crates/processing/src/minimax_h3/wire.rs`) |
