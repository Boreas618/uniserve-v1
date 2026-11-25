# media

Host media of the main process: H.264/AAC output encoding and MP4 muxing, conditional media reading (images, audio tracks and reference videos), and the host resamplers model conditioning uses. The crate is called by the engine's host media object (`backends/engine/src/package/media.rs`), which serves the deployment's processors and handlers, and by the evaluation tools (`tools/eval/src/media.rs`).

## Native dependency

Every codec, demuxer and filter call goes through one C shim (`src/ffi/shim.c`) over the headers of the FFmpeg 8.1 libraries: `libavformat`, `libavfilter`, `libavcodec`, `libswscale`, `libswresample` and `libavutil`, linked as shared libraries, with `libavcodec` built with libx264 (the output video encoder).

Native FFmpeg linking is gated behind the `ffmpeg` Cargo feature (OFF by default):

- **default (no `ffmpeg` feature)**: the library compiles with zero FFmpeg C libraries and zero pkg-config probing. Host resampling (`resample::*`) and image probing and reading ([Images](#images)) run in-process; FFmpeg-backed calls (audio and video probing and reading, encoding and muxing) delegate to a lazily spawned, supervised `evoserve-media` child process (`subprocess::SupervisedClient`), where a decoder's fault ends only the child. Main serving binaries (`evoserve`, `engine`, `eval`) therefore link zero FFmpeg libraries and require no FFmpeg run-path build script.
- **the `ffmpeg` feature** (required by the standalone `evoserve-media` binary and FFmpeg tests): `build.rs` finds FFmpeg 8.1 through **pkg-config** (a distribution package, or a prefix whose `lib/pkgconfig` is in `PKG_CONFIG_PATH`), compiles `src/ffi/shim.c`, and embeds the library directories directly into `evoserve-media`'s run path.
- **the `vendored` feature** (implies `ffmpeg`): `build.rs` builds the FFmpeg 8.1.2 release and libx264 from the source archives `sources.toml` pins (each verified by its SHA-256), configures and builds them as shared libraries into its output directory, and links `evoserve-media` against that installation. It takes each archive from `archives/` beside `sources.toml` when that directory holds it (the component's source release does) and otherwise fetches it with `curl`. It needs `tar` with `xz`, `make` and a C compiler on the build host, and `nasm` on x86-64; it builds for the host only, and its parallelism is the jobs Cargo grants the build. Select it with `--features media/vendored`.

`EVOSERVE_MEDIA_RUNPATH`, when set for a build with the `ffmpeg` feature, is the run path the build embeds in place of the FFmpeg library directories; the component's package links `evoserve-media` with `$ORIGIN/../lib/evoserve-media`, where it installs the libraries. A vendored build records the prefix of the installation it linked in `prefix` of its build script's output directory.

## The media component

`evoserve-media` with the FFmpeg and libx264 it links is EvoServe's media component, a separate, optional component: EvoServe's own distribution (the repository's root project, `evoserve` and `evoserve-download`) contains none of it, the default build of the serving executables links no FFmpeg, and a host that serves only chat, image inputs included, needs none of it. Video generation, and every request with an audio or video input, needs it: `evoserve` finds it by `EVOSERVE_MEDIA_BIN`, else beside its own executable, else on `PATH` (`service::program::MEDIA`), refuses a video deployment's start on a host where it is found nowhere, and fails a media call there, each time with an error that names the component and how to install it ([configuration](../../docs/configuration.md#media-component)).

Install it as its package, [`package/`](package), which builds `evoserve-media` with the `vendored` feature and installs it into the environment's `bin/`, beside an `evoserve` installed there, with the FFmpeg and libx264 libraries in `lib/evoserve-media/`:

```bash
uv pip install ./backends/media/package       # into the active environment
uv sync --locked --extra dev --extra test --extra media   # the repository's environment
```

A development build builds it on its own, from the repository root, with the vendored FFmpeg or with a system FFmpeg 8.1 built with libx264 that pkg-config finds:

```bash
cargo build --release -p media --bin evoserve-media --features vendored
cargo build --release -p media --bin evoserve-media --features ffmpeg
```

`target/release/evoserve-media` then lies beside the `target/release/evoserve` a `cargo build --release -p evoserve-cli` builds, where `evoserve` finds it; any other `evoserve` finds it through `EVOSERVE_MEDIA_BIN=$PWD/target/release/evoserve-media`. Build it in a Cargo invocation of its own: Cargo unifies a package's features across one build, so a build that also builds `evoserve` with `--features media/vendored` (as the workspace's lint and test runs do) links FFmpeg into that `evoserve`, which serves development and tests and is never distributed.

### License

The crate's source is Apache-2.0, like the rest of EvoServe, and contains no FFmpeg or libx264 code. The output video encoder is libx264, which is licensed under the GNU GPL, version 2 or later; an FFmpeg that calls it is configured with `--enable-gpl`, and the `vendored` recipe also passes `--enable-version3`, so the FFmpeg it builds is licensed under the GPL, version 3 or later. An `evoserve-media` executable linked against such an FFmpeg, whether the vendored one or a system FFmpeg built with libx264, forms a combined work covered by the GPL, version 3 or later. The `evoserve` executable links no FFmpeg library and reaches the codecs only through the `evoserve-media` child process.

The component's package is therefore licensed `GPL-3.0-or-later`. It carries the GPL, version 3 (`COPYING`), the GPL, version 2 under which libx264 is offered (`COPYING.GPLv2`), EvoServe's Apache License (`LICENSE`) for the sources it is built from, a notice of the works it combines (`NOTICE`), and the statement of its Corresponding Source (`CORRESPONDING-SOURCE`). A binary distribution of the package is conveyed under GPLv3 section 6(d): whoever offers it offers its source release beside it, at no further charge. `tools/release/media_source.sh [REVISION] [OUT_DIR]` makes that release, `evoserve-media-VERSION-source.tar.gz`: the media crate and the crates it depends on by path, with the workspace's manifest, lockfile, toolchain file and Cargo configuration, every Rust crate the build uses vendored, and the FFmpeg and libx264 source archives in `archives/`; the package builds from it with no network access but the Rust toolchain's installation. `tools/release/media_check.sh` builds and installs the package from that release and checks the installation. Building the component from source for one's own use carries no distribution obligation.

## Subprocess backend (`evoserve-media`)

The `evoserve-media` binary (`cargo build -p media --bin evoserve-media --features ffmpeg`) runs FFmpeg probing, audio and video condition decoding, H.264/AAC encoding, and MP4 muxing inside a long-lived child process (`src/subprocess.rs`); images never cross into it. Control frames travel as MessagePack over a Unix `socketpair` (`service::Connection`, `--channel FD`), bulk media payloads cross zero-copy as sealed anonymous `memfd` descriptors (`proto::MappedMedia` over `SCM_RIGHTS`), and process lifecycle is supervised by a Linux `pidfd`, a lifeline pipe (`--lifeline FD`) and `service::exit_reason` (`subprocess::SupervisedClient`).

The parent bounds the child (`limits`): every call has a deadline (`CALL_DEADLINE`, or a container probe's own timeout) at which the child stops reading and decoding media, through FFmpeg's interrupt callback, its input reads and its demux and decode loops, and fails the call; a child that has not answered `CALL_GRACE` later is killed and reaped before the call reports its failure. The child runs within an address-space limit (`CHILD_ADDRESS_SPACE`) and a CPU-time limit it rearms before each call (`CALL_CPU`). Stateless calls (probes, decodes, reads, encodes) each run on a child of their own from a pool of at most `CHILD_PROCESSES` children, so a call that does not end holds only its own child until its deadline and never the other calls; calls naming a mux or container session take turns on the one child holding the sessions. A call whose child crashed or was ended is reported failed and never sent again, since media that crashes one child would crash the next; a later call spawns a fresh child.

`codec::require_codecs` opens both output encoders with their declared options and fails naming one the runtime lacks (`Error::MissingCodec`). No serving process calls it when it starts, since the media child starts with the first media call; an encode on a runtime without an encoder fails with the same error, by name.

## Encoders

The output encoders are declared once, in `codec::VIDEO_ENCODER` and `codec::AUDIO_ENCODER`: libx264 at `preset=ultrafast` and `tune=zerolatency` with eight slice threads under its own rate control, fed yuv420p through swscale's bilinear filter, and FFmpeg's AAC encoder with `aac_coder=fast` at 144 kb/s. The shim receives them with every call and holds no encoder name or option of its own.

## Images

`probe::probe_image` and `read::read_image` read an image input in the calling process, in every build, with the decoders of the [`image`](https://crates.io/crates/image) crate: Rust code that links no FFmpeg and needs no media component, so every host that serves EvoServe reads images. The formats read are those OpenAI's image inputs accept (`probe::readable::IMAGE_FORMATS`): PNG, JPEG, WebP and GIF, an animated GIF read as its first frame. The format is detected from the image's leading bytes, and the size its header states is checked against `probe::readable::IMAGE_PIXELS` (Pillow's decompression-bomb limit) before any pixel is decoded, the decoder's allocations bounded by that many pixels at eight bytes each (16-bit RGBA, the widest layout these formats decode to). An image of another format is refused with `Error::Invalid`, which names the formats read; bytes of no format and an image that does not decode fail with `Error::Codec`, which carries the decoder's reason. The decoded image is put upright by its EXIF orientation and converted to RGB as Pillow's `convert("RGB")` converts it.

The crates that decode images, with their licenses, all compatible with EvoServe's Apache-2.0:

| Crate | Decodes | License |
| --- | --- | --- |
| `image` 0.25 | format detection, EXIF orientation, RGB conversion | MIT OR Apache-2.0 |
| `png` 0.18 (with `fdeflate`, `flate2`, `miniz_oxide`, `crc32fast`, `simd-adler32`, `adler2`) | PNG | MIT OR Apache-2.0 (`simd-adler32`: MIT; `miniz_oxide`: MIT OR Zlib OR Apache-2.0; `adler2`: 0BSD OR MIT OR Apache-2.0) |
| `zune-jpeg` 0.5, `zune-core` 0.5 | JPEG | MIT OR Apache-2.0 OR Zlib |
| `image-webp` 0.2 | WebP | MIT OR Apache-2.0 |
| `gif` 0.14 (with `weezl`, `color_quant`) | GIF | MIT OR Apache-2.0 (`color_quant`: MIT) |
| `moxcms` 0.8, `pxfm` 0.1 | color profiles of the `image` crate | BSD-3-Clause OR Apache-2.0 |
| `bytemuck`, `byteorder-lite`, `num-traits` | the `image` crate's buffers | Zlib OR Apache-2.0 OR MIT; Unlicense OR MIT; MIT OR Apache-2.0 |

## Reference videos

`read::read_video` decodes a reference video's clip through the linked libraries: its first video stream that is not cover art, put upright by its display matrix, resampled to the model's frame rate with FFmpeg's `fps` filter, its first `start_frame` resampled frames skipped, and every kept frame scaled with LANCZOS to the clip's resolution and converted to RGB24. These are the frames FFmpeg's command-line tool produces from the file with `-vf fps=R,trim=start_frame=S,scale=W:H:flags=lanczos,setsar=1 -pix_fmt rgb24`. The file is read through its descriptor without moving its offset, and a demuxer's request to open another file or URL is refused for every input the crate reads.

Every input is opened through the demuxers its kind is read through (`probe::readable`) and no other: a reference video through `VIDEO_DEMUXERS`, an audio track through `AUDIO_DEMUXERS` and `VIDEO_DEMUXERS` (a reference video's soundtrack is read too), and the encoded units and tracks being assembled through the ISO-BMFF demuxer. A decoded audio track is refused as invalid past `readable::AUDIO_SAMPLES` samples per channel, and the buffers the readers and resamplers allocate are bounded by `limits::OUTPUT_BYTES`.

## Tests

`cargo test -p media` runs the image reader's tests (`tests/image.rs`), which need no FFmpeg. `cargo test -p media --features ffmpeg` needs nothing beyond the build: the encoder, muxing and MP4 output tests read their output back through the crate's own probe and decoders (`tests/codec.rs`), the readers' and resamplers' refusals use media the tests make, and the comparisons with the libraries whose behaviour the readers and resamplers implement read checked-in fixtures (`tests/image.rs`, `tests/read.rs`, `tests/resample.rs`).

The fixtures under `tests/fixtures/read/` and `tests/fixtures/resample/` were written by the `generate.py` beside them, scripts whose inline metadata pins the reference libraries (Pillow, PyAV, torch, torchvision and torchaudio). The reading fixtures' reference videos are encoded, and their expected frames decoded, by the `ffmpeg` program of FFmpeg 8.1 with libx264 on the search path. Regenerate a set with `uv run generate.py .` from its directory and commit the result.
