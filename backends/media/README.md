# media

Host media of the main process: H.264/AAC output encoding and MP4 muxing, conditional media reading (images, audio tracks and reference videos), and the host resamplers model conditioning uses. The crate is called by the engine's host media object (`backends/engine/src/package/media.rs`), which serves the deployment's processors and handlers, and by the evaluation tools (`tools/eval/src/media.rs`).

## Native dependency

Every codec, demuxer and filter call goes through one C shim (`src/ffi/shim.c`) over the headers of the FFmpeg 8.1 libraries: `libavformat`, `libavfilter`, `libavcodec`, `libswscale`, `libswresample` and `libavutil`, linked as shared libraries, with `libavcodec` built with libx264 (the output video encoder).

Native FFmpeg linking is gated behind the `ffmpeg` Cargo feature (OFF by default):

- **default (no `ffmpeg` feature)**: the library compiles with zero FFmpeg C libraries and zero pkg-config probing. Host resampling (`resample::*`) runs in-process; FFmpeg-backed calls, and image probing (`probe::probe_image`) and reading (`read::read_image`), whose decoders parse a client's bytes, delegate to a lazily spawned, supervised `evoserve-media` child process (`subprocess::SupervisedClient`), where a decoder's fault ends only the child. Main serving binaries (`evoserve`, `engine`, `eval`) therefore link zero FFmpeg libraries and require no FFmpeg run-path build script.
- **the `ffmpeg` feature** (required by the standalone `evoserve-media` binary and FFmpeg tests): `build.rs` finds FFmpeg 8.1 through **pkg-config** (a distribution package, or a prefix whose `lib/pkgconfig` is in `PKG_CONFIG_PATH`), compiles `src/ffi/shim.c`, and embeds the library directories directly into `evoserve-media`'s run path.
- **the `vendored` feature** (implies `ffmpeg`): `build.rs` fetches the pinned FFmpeg 8.1.2 release and libx264 (each archive verified by its SHA-256), configures and builds them as shared libraries into its output directory, and links `evoserve-media` against that installation. It needs `curl`, `tar` with `xz`, `make` and a C compiler on the build host, and `nasm` on x86-64; it builds for the host only, and its parallelism is the jobs Cargo grants the build. Select it with `--features media/vendored`.

### License of the linked libraries

The crate's source is Apache-2.0, like the rest of EvoServe, and contains no FFmpeg or libx264 code. The output video encoder is libx264, which is licensed under the GNU GPL, version 2 or later; an FFmpeg that calls it is configured with `--enable-gpl`, and the `vendored` recipe also passes `--enable-version3`, so the FFmpeg it builds is licensed under the GPL, version 3 or later. An `evoserve-media` executable linked against such an FFmpeg, whether the vendored one or a system FFmpeg built with libx264, forms a combined work covered by the GPL, version 3 or later. Distributing that executable or those libraries carries the GPL's obligations, including the complete corresponding source of the executable, FFmpeg and libx264. The `evoserve` executable links no FFmpeg library and reaches the codecs only through the `evoserve-media` child process.

## Subprocess backend (`evoserve-media`)

The `evoserve-media` binary (`cargo build -p media --bin evoserve-media --features ffmpeg`) runs FFmpeg probing, condition decoding, H.264/AAC encoding, and MP4 muxing inside a long-lived child process (`src/subprocess.rs`). Control frames travel as MessagePack over a Unix `socketpair` (`service::Connection`, `--channel FD`), bulk media payloads cross zero-copy as sealed anonymous `memfd` descriptors (`proto::MappedMedia` over `SCM_RIGHTS`), and process lifecycle is supervised by a Linux `pidfd`, a lifeline pipe (`--lifeline FD`) and `service::exit_reason` (`subprocess::SupervisedClient`).

The parent bounds the child (`limits`): every call has a deadline (`CALL_DEADLINE`, or a container probe's own timeout) at which the child stops reading and decoding media, through FFmpeg's interrupt callback, its input reads and its demux and decode loops, and fails the call; a child that has not answered `CALL_GRACE` later is killed and reaped before the call reports its failure. The child runs within an address-space limit (`CHILD_ADDRESS_SPACE`) and a CPU-time limit it rearms before each call (`CALL_CPU`). Stateless calls (probes, decodes, reads, encodes) each run on a child of their own from a pool of at most `CHILD_PROCESSES` children, so a call that does not end holds only its own child until its deadline and never the other calls; calls naming a mux or container session take turns on the one child holding the sessions. A call whose child crashed or was ended is reported failed and never sent again, since media that crashes one child would crash the next; a later call spawns a fresh child.

`codec::require_codecs` opens both output encoders with their declared options and fails naming one the runtime lacks (`Error::MissingCodec`). No serving process calls it when it starts, since the media child starts with the first media call; an encode on a runtime without an encoder fails with the same error, by name.

## Encoders

The output encoders are declared once, in `codec::VIDEO_ENCODER` and `codec::AUDIO_ENCODER`: libx264 at `preset=ultrafast` and `tune=zerolatency` with eight slice threads under its own rate control, fed yuv420p through swscale's bilinear filter, and FFmpeg's AAC encoder with `aac_coder=fast` at 144 kb/s. The shim receives them with every call and holds no encoder name or option of its own.

## Reference videos

`read::read_video` decodes a reference video's clip through the linked libraries: its first video stream that is not cover art, put upright by its display matrix, resampled to the model's frame rate with FFmpeg's `fps` filter, its first `start_frame` resampled frames skipped, and every kept frame scaled with LANCZOS to the clip's resolution and converted to RGB24. These are the frames FFmpeg's command-line tool produces from the file with `-vf fps=R,trim=start_frame=S,scale=W:H:flags=lanczos,setsar=1 -pix_fmt rgb24`. The file is read through its descriptor without moving its offset, and a demuxer's request to open another file or URL is refused for every input the crate reads.

Every input is opened through the demuxers its kind is read through (`probe::readable`) and no other: a reference video through `VIDEO_DEMUXERS`, an audio track through `AUDIO_DEMUXERS` and `VIDEO_DEMUXERS` (a reference video's soundtrack is read too), and the encoded units and tracks being assembled through the ISO-BMFF demuxer. A decoded audio track is refused as invalid past `readable::AUDIO_SAMPLES` samples per channel, and the buffers the readers and resamplers allocate are bounded by `limits::OUTPUT_BYTES`.

## Tests

`cargo test -p media --features ffmpeg` needs nothing beyond the build: the encoder, muxing and MP4 output tests read their output back through the crate's own probe and decoders (`tests/codec.rs`), the readers' and resamplers' refusals use media the tests make, and the comparisons with the libraries whose behaviour the readers and resamplers implement read checked-in fixtures (`tests/read.rs`, `tests/resample.rs`).

The fixtures under `tests/fixtures/read/` and `tests/fixtures/resample/` were written by the `generate.py` beside them, scripts whose inline metadata pins the reference libraries (Pillow, PyAV, torch, torchvision and torchaudio). The reading fixtures' reference videos are encoded, and their expected frames decoded, by the `ffmpeg` program of FFmpeg 8.1 with libx264 on the search path. Regenerate a set with `uv run generate.py .` from its directory and commit the result.
