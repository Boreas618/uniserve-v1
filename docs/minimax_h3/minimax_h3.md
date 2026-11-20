# FastH3 and MiniMax-H3 guide

UniServe serves the MiniMax-H3 video-and-audio models: the base MiniMax-H3 checkpoint for text-to-video (`t2va`), keyframe-conditioned video (`fl2va`) and reference-conditioned video (`ref2va`), and FastH3, its fast variant: a distilled student of one of the base checkpoint's DiT partitions that serves that partition's tasks: the FastH3 DMD students serve `t2va` and `fl2va`, the FastH3 OmniRef students `ref2va`. FastVideo distilled the DMD students on text-to-video alone; their keyframe requests run the student network with the partition's keyframe conditioning. Every response is an H.264/AAC MP4 at 24 fps with stereo 32-kHz audio.

## Requirements

- Linux, CUDA 13, Python 3.12, a stable Rust toolchain, and NVIDIA Hopper or Blackwell GPUs. Four local GPUs are the standard setup. FastH3 is validated on H200, GB200 and RTX PRO 6000 Blackwell Server Edition; the base checkpoint and OmniRef on four GB200. OmniRef's 128-row sparse-attention tiles have kernels on data-center Blackwell (SM100), Hopper (SM90) and SM120 GPUs, and the server refuses OmniRef on any other GPU at startup.
- FFmpeg 8.1 with libx264 for keyframe and reference requests: the server probes condition media and the worker decodes reference videos through the FFmpeg libraries the executables link ([the media crate](../../crates/media/README.md) states how a host provides them).
- Shared memory and page-locked host storage for the deployment's processes: no locked-memory limit (`ulimit -l unlimited`), and in a container a shared-memory size that holds them, such as Docker's `--shm-size=4g --ulimit memlock=-1` for a four-GPU deployment.

## Install

With uv and rustup installed from the host's packages or their releases, run from the UniServe repository root:

```bash
apt-get update
apt-get install -y build-essential python3.12-dev pkg-config cmake git curl ca-certificates

rustup toolchain install
```

`rustup toolchain install` installs the Rust release `rust-toolchain.toml` pins. `uv run uniserve serve PACKAGE` from the repository root builds the `uniserve` executable the first time and serves the package. Every kernel an engine's profile runs name compiles through the compile cache while the engine prepares, before its first serving step, for the host's GPU model, unless a root of the cache already holds it (`compile_config`, [Configuration](../configuration.md#compile_config)): the compile environment of the repository, which the engine's start creates with uv, locks its compilers (Triton, the CuTe DSL, FlashInfer and FlashAttention-4, [its README](../../crates/compile/python/README.md)), and the CUDA toolkit is the one NVIDIA's packages register with pkg-config.

## Checkpoints

| Checkpoint | Tasks | Resolutions | Denoiser forwards |
| --- | --- | --- | --- |
| [`FastVideo/FastVideo-FastH3-8-Step-V2`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2), [`-NVFP4`](https://huggingface.co/FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4) | `t2va`, `fl2va` | 768p | 8 |
| [`FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree), [`-NVFP4`](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree-NVFP4) | `t2va`, `fl2va` | 768p | 4 |
| FastH3 OmniRef exports, such as [`FastVideo/FastVideo-FastH3-Omni-8-Step-V1`](https://huggingface.co/FastVideo/FastVideo-FastH3-Omni-8-Step-V1) | `ref2va` | 768p | The export's schedule |
| [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) with a [FastH3 adapter](#fasth3-adapters) | `t2va`, `fl2va` | 768p | 4 |
| [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) `transformer` | `t2va`, `fl2va` | 768p | 49 |
| [`MiniMaxAI/MiniMax-H3`](https://huggingface.co/MiniMaxAI/MiniMax-H3) `transformer_ref` | `ref2va` | 768p | 49 |

The NVFP4 repositories are ModelOpt PTQ checkpoints and need Blackwell. A FastH3 student's contract, its `fastvideo_inference.json` (schema `fasth3-inference-contract-v1`), states its task, which selects the base partition it replaces and so the tasks it serves (`transformer`, `t2va` and `fl2va`, for a `t2av` student; `transformer_ref`, `ref2va`, for a `ref2va` student), its schedule (DMD rungs or parallel-decoding blocks) and its attention backend (`DENSE`, or `VIDEO_SPARSE_ATTN_H3` with its tile size and sparsity). The `t2av` students state the task as `task`, the `ref2va` students as `model_type` beside the partition they hold (`transformer_component`); a contract that states both, or neither, is refused. The base checkpoint evaluates 50 sigma points with video shift 12 and audio shift 3. Each checkpoint's schedulers state its shifts. A server places one DiT partition, so a deployment serves either `t2va` and `fl2va` or `ref2va`.

A checkpoint's stages are the components its pipeline index (`model_index.json` or `modular_model_index.json`) declares, each read from the directory the index declares for it, by the file names of its library: `model.safetensors` or `model.safetensors.index.json` for `transformers`, `diffusion_pytorch_model.safetensors` or `diffusion_pytorch_model.safetensors.index.json` for `diffusers`. A checkpoint without a contract is the base release and serves each network its index declares. An export's network and schedulers come from the export; its text encoder, processor and VAEs come from the export when its contract pins no base, and otherwise from the base release its contract pins (`base_model_revision`).

An OmniRef export holds only its DiT partition and schedulers, and its contract pins the base revision whose text encoder, tokenizer, processor and VAEs it uses. The server resolves that revision's snapshot in the Hugging Face cache and launches the workers with it as the deployment's base; a component the export holds that its contract takes from the base, and a component missing from the source it comes from, are refused when the workers load.

### FastH3 adapters

The [FastH3 Preview v1 adapters](https://huggingface.co/FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA) (`dense-datafree`, `vsa-datafree`) are FastVideo's four-step DMD students of the base release's `transformer`, stored as edits of the base checkpoint in FastVideo's `fastvideo-lora-v2` container: rank-64 `lora_A`/`lora_B` factors of the attention, feed-forward and modulation projections, full-rank `.diff`/`.diff_b` deltas of the patch, condition and time embeddings, the norms, the biases and the final layer, and, in the VSA variant, the layers' sparse-attention compression gates as `.set_weight` tensors the base does not hold.

A deployment ships an adapter as one directory that holds the container as `adapter_model.safetensors` and, beside it, the contract of the student the adapter is, `fastvideo_inference.json`, which states the partition the adapter edits (its task), its schedule and its attention backend. The adapter release publishes no contract of its own, so the deployment copies the contract its student's export publishes: `FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`'s for `vsa-datafree` (four DMD rungs, `[999, 749, 500, 250]`, with `VIDEO_SPARSE_ATTN_H3` at 64-row tiles and 0.9 sparsity), and the same contract with `"attention_backend": "DENSE"` for `dense-datafree`. Serve the adapter over the base release with `lora`, naming a repository folder that holds both files, or with `lora_dir`, naming that directory:

```bash
# The adapter's container, and beside it the contract of its student.
hf download FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA \
  vsa-datafree/adapter_model.safetensors --local-dir fasth3-adapter
hf download FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree \
  fastvideo_inference.json --local-dir fasth3-adapter/vsa-datafree
# The deployment: the ulysses4 layout serving the base release with the adapter.
cp -r configs/minimax_h3/ulysses4 fasth3-vsa
sed -i -e 's/^name = .*/name = "fasth3-vsa"/' \
  -e 's|^model = .*|model = "MiniMaxAI/MiniMax-H3"|' -e '/^served_model_name/a\
lora_dir = "fasth3-adapter/vsa-datafree"\
max_running_requests = 2\
admin_config = { host = "0.0.0.0", port = 8000 }' fasth3-vsa/Cargo.toml
uniserve serve fasth3-vsa
```

The adapter is fused into the partition its contract names once, as each rank loads its weights: every element of an edited parameter is `(lora_B @ lora_A + diff) + base`, evaluated in FP32 and rounded once to the base tensor's element type, the container's own reconstruction with no `alpha` (a scale of one), and a parameter the adapter does not edit is read unchanged. The deployment then serves that student for every request, as its full export would: the contract's tasks from the partition it names, on the contract's schedule at the base schedulers' shifts, with the contract's attention. A request cannot select or drop the adapter; another adapter is another deployment, and running `uniserve serve` again with another `lora` or `lora_dir` starts a new epoch ([admin](../admin.md#updates)). An adapter is refused at startup when its directory holds no `adapter_model.safetensors` or no contract, when its metadata states another container or other tensor counts or another rank than it carries, when it edits a tensor the partition does not hold, with other extents, or assigns one it does, or when the checkpoint is a FastH3 export rather than the base release.

A server names its checkpoint by Hugging Face repository, `<owner>/<name>[@<revision>][/<folder>]` (a revision pins a branch, tag or commit; the default branch otherwise), and reads it from the standard Hugging Face cache, downloading the files its pipeline index declares that the cache lacks; an OmniRef export's server resolves the base revision its contract pins the same way. A host without network access fills the cache beforehand and sets `HF_HUB_OFFLINE`:

```bash
hf download FastVideo/FastVideo-FastH3-8-Step-V2
hf download MiniMaxAI/MiniMax-H3

# The base model's parts an OmniRef export omits, at the revision it pins.
hf download MiniMaxAI/MiniMax-H3 --revision <base_model_revision> \
  --include 'text_encoder/*' --include 'tokenizer/*' --include 'processor/*' \
  --include 'vae/*' --include 'audio_vae/*'
```

`model_dir` in place of `model` serves a local checkpoint directory, read in place.

## Start the server

A server serves a deployment package ([Configuration](../configuration.md#package)): a crate whose `Cargo.toml` names the deployment, depends on the packages it is composed of and states the checkpoint, the server's options and the layout in `[package.metadata.uniserve]`. Every MiniMax-H3 deployment is composed of the interface crate `crates/uniserve` and the model package `packages/minimax-h3`, whose module serves the whole pipeline ([The MiniMax-H3 package](#the-minimax-h3-package)). The crates of `configs/minimax_h3` state both dependencies by their paths in the repository, a checkpoint and a layout each; a deployment copies one into a directory of its own, gives it the deployment's name, states its dependencies' paths from there and adds its options beside the checkpoint. FastH3 text-to-video and keyframe requests:

```bash
cp -r configs/minimax_h3/ulysses4 fasth3
sed -i -e 's/^name = .*/name = "fasth3"/' -e "s|\.\./\.\./\.\./|$PWD/|" -e '/^served_model_name/a\
max_running_requests = 2\
max_model_len = 2048\
admin_config = { host = "0.0.0.0", port = 8000 }' fasth3/Cargo.toml
uniserve serve fasth3
```

Base text-to-video and keyframe requests, with the `ulysses4` layout:

```toml
[package.metadata.uniserve]
model = "MiniMaxAI/MiniMax-H3"
served_model_name = "MiniMax-H3"
max_model_len = 2048
admin_config = { host = "0.0.0.0", port = 8000 }
video_config = { max_seconds = 8, text_capacities = [2048] }
```

Reference requests, with the base reference denoiser or an OmniRef export, and the `ulysses4-reference` layout:

```toml
[package.metadata.uniserve]
model = "MiniMaxAI/MiniMax-H3"
served_model_name = "MiniMax-H3"
max_model_len = 8192
admin_config = { host = "0.0.0.0", port = 8000 }
video_config = { max_seconds = 5, text_capacities = [8192], max_condition_rows = 40960 }
media_config = { directory = "/srv/media" }
```

```toml
[package.metadata.uniserve]
model = "FastVideo/FastVideo-FastH3-Omni-8-Step-V1"
served_model_name = "MiniMax-H3-OmniRef"
max_model_len = 8192
admin_config = { host = "0.0.0.0", port = 8000 }
video_config = { max_seconds = 5, text_capacities = [8192], max_condition_rows = 49152 }
media_config = { directory = "/srv/media" }
```

A package's `[[package.metadata.uniserve.worker_groups]]` tables place each block on devices ([Configuration](../configuration.md#deployment-layout)). These four-GPU packages run four-way Ulysses denoising, TP4 text encoding, the latent encoder and one video and audio decoding unit per rank in a `model` worker, and the H.264 encoders, the muxer and the media reader, which decodes condition media. The media blocks run on the host inside the main process, which serves CUDA devices only, so a deployment places them on CUDA ranks; a rank on `cpu` is refused when the node is launched. The media reader runs on a GPU rank: its decoded pixels lie in that GPU's storage, which the condition encoders of the same host read there and those of another host read once the hosts' Storage Servers copied them to it ([Two hosts](#two-hosts)). Check a running server with:

```bash
curl --fail-with-body http://127.0.0.1:8000/health
curl --fail-with-body http://127.0.0.1:8000/v1/capabilities | python -m json.tool
```

`/v1/capabilities` reports, under `video.model`, the served tasks with their reference rules, the served `sizes` in the order the deployment names them, the resolution rule (`resolution_rule`), the output frame rate (`fps`) and audio sample rate, the frame rule of the video VAE (`frames`), the shortest and longest durations (`min_seconds`, `max_seconds`, and the model's own `model_max_seconds`), `num_inference_steps` and the schedule's shifts; beside it, `video` holds the prompt capacity (`max_prompt_tokens`), the media policy (`media`) and the accepted request fields (`request_fields`), and `video_jobs` the job store's settings.

### Deployments

The layouts are the crates of `configs/minimax_h3/`, each a `Cargo.toml` that depends on `crates/uniserve` and `packages/minimax-h3`, a `src/main.rs` that registers the package (`minimax_h3::register()`), and a `[package.metadata.uniserve]` that states the checkpoint it serves (FastH3, or the OmniRef export for the `reference` layouts) and its layout in the TOML format [Configuration](../configuration.md#deployment-layout) describes: each `[[package.metadata.uniserve.worker_groups]]` group lists its ranks, such as `cuda:0-3` or `rank-2/cuda:0-3`, and the blocks placed on them, and `copies` copies a group over equal blocks of its ranks. Each package places the condition encoders and the media reader that keyframe and reference requests use; the `fasth3-` packages split each GPU's storage between workers by FastH3's sizes.

| Package | GPUs | Denoiser | Text encoder |
| --- | --- | --- | --- |
| `ulysses4` | Four on one host | Ulysses4 | TP4 |
| `ulysses8` | Eight on one host | Ulysses8 | TP8 |
| `ulysses8-two-host` | Four on each of two hosts | Ulysses8 | TP8 |
| `fasth3-ulysses4x2` | Eight on one host | Two Ulysses4 copies | TP4 per copy |
| `fasth3-ulysses4x2-two-host` | Four on each of two hosts | One Ulysses4 copy per host | TP4 per copy |
| `fasth3-dp8-text-tp8` | Eight on one host | Eight one-GPU copies | One shared TP8 |
| `fasth3-dp8-text-tp4x2` | Eight on one host | Eight one-GPU copies | Two TP4, one per four-GPU half |
| `fasth3-dp8-text-tp8-host-weights` | Eight on one host | Eight one-GPU copies, layer projections in host storage | One shared TP8 |
| `gather8` | Eight on one host | Eight-way all-gather | TP8 |
| `ulysses4-reference` | Four on one host | Ulysses4 `transformer_ref` | TP4 |
| `ulysses8-reference` | Eight on one host | Ulysses8 `transformer_ref` | TP8 |
| `ulysses8-reference-two-host` | Four on each of two hosts | Ulysses8 `transformer_ref` | TP4 on the first host |

A block placed with `weights = "host"` keeps the dense projection weights of its repeated layer stack in page-locked host storage. Each rank holds a few layer-sized device slots, the fewest of at least four that divide the layer count (five for FastH3's 50 layers), and copies each layer into its slot on its own stream up to that count less two layers ahead of its use, while the layers before it compute. Biases and every other weight stay on the device, and the released device storage becomes capacity. `fasth3-dp8-text-tp8-host-weights` places every copy's denoiser this way, and each copy holds its own weights in host storage. On eight RTX PRO 6000 it serves the BF16 checkpoint for throughput with `max_running_requests = 8`, `max_model_len = 10240`, `video_config = { text_capacities = [1024], sizes = ["1344x768"] }` and `mem_fraction_static = 0.92`, the options of the `rtx-pro-6000-8-dp8-bf16` evaluation server.

A Ulysses denoiser's `sequence_parallel` table also selects how each layer's Q/K/V/gate projection reaches every rank's heads. With `projection = "gather"`, the default, every rank all-gathers the other ranks' input rows and projects its own heads, holding the projection weights partitioned by head. With `projection = "exchange"`, every rank projects its own rows for all heads, holding the whole weights, and sends each rank that rank's heads. For FastH3 the exchange transfers two thirds of the gather's bytes with eight ranks and more than the gather with four, and every rank holds the whole Q/K/V/gate weights of the 50 layers, 14.4 GiB in BF16, instead of its share of them. `projection_rows = <rows>` makes the exchange project and send each rank's rows in steps of that many rows, each step's transfer overlapping the next step's projection; without it the exchange sends the whole shard at once. A step holds whole attention tiles: a multiple of the checkpoint's 64- or 128-row tile, so a multiple of 128 suits every FastH3 checkpoint. Every mode produces the same values and serves every precision preset. None applies to the `allgather` kind, which exchanges no heads, and the Ulysses members of a `hybrid` split gather. A denoiser that exchanges in steps:

```toml
[worker_groups.blocks.transformer]
sequence_parallel = { kind = "ulysses", ulysses_degree = 8, projection = "exchange", projection_rows = 4096 }
```

One replica across every GPU gives the lowest latency; replicas serve more requests at once when the offered concurrency keeps them busy. The two-host reference package spreads a request's condition encoding over both hosts: its media reader runs in a one-GPU `reader` worker on the first host, and while the text encoder encodes the prompt on the first host's four GPUs, the latent encoder, whose ranks list the second host's GPUs first, deals the request's condition units to the ranks the prompt leaves free, those on the second host reading the decoded references once they were copied to that host ([Two hosts](#two-hosts)). The validated FastH3 settings:

| Hardware | Goal | Deployment | Options |
| --- | --- | --- | --- |
| 4 x GB200 | Latency and throughput | `ulysses4` | `max_running_requests = 2` |
| 8 x GB200, two hosts | Throughput | `fasth3-ulysses4x2-two-host` | `max_running_requests = 4` |
| 8 x RTX PRO 6000 | Latency | `ulysses8` | `max_running_requests = 2`, `mem_fraction_static = 0.92`, `max_model_len = 10240`, `video_config.text_capacities = [1024]` |
| 8 x RTX PRO 6000 | Throughput | `fasth3-ulysses4x2` | `max_running_requests = 4`, `mem_fraction_static = 0.92`, `max_model_len = 10240`, `video_config.text_capacities = [1024]` |
| 4 x H200 | Latency and throughput | `ulysses4` | `max_running_requests = 2`, `mem_fraction_static = 0.92`, `max_model_len = 1024` |
| 8 x H200 | Latency, up to 10240 prompt tokens | `ulysses8` | `max_running_requests = 2`, `mem_fraction_static = 0.92`, `max_model_len = 10240`, `video_config.text_capacities = [1024]` |
| 8 x H200 | Throughput, up to 5 s and 1024 prompt tokens | `fasth3-dp8-text-tp8` | `max_running_requests = 8`, `video_config.max_seconds = 5`, `max_model_len = 1024` |

The GB200 measurements ran with `NCCL_NVLS_ENABLE=0`. On H200, OmniRef serves reference requests as one Ulysses8 replica on one eight-GPU host (`ulysses8-reference`) with `mem_fraction_static = 0.92`, with the capacities of [OmniRef on H200](evaluation.md#omniref-on-h200).

A deployment of several ranks needs NCCL 2.30.4 or later on the loader's default search path (NVIDIA's `libnccl2` package): the serving process opens `libnccl.so.2` by its soname and refuses an older release with an error naming it, since NCCL 2.27.7 crashes on the first replay of a graph that holds a collective.

### Two hosts

The two-host packages list their hosts in `hosts`, the leader first, as `rank-1` and `rank-2`, and place the second host's ranks as `rank-2/cuda:0-3` (a rank entry without a host runs on the leader's). A deployment on other hosts states their host names (`uname -n`) in `hosts` and in its ranks. Each host resolves the leader's name. Start `uniserve serve` with the same package on both hosts: the leader binds the join port (`admin_config.join`, 29700 unless stated) on every interface and logs `awaiting the deployment's other nodes`; the second host's daemon finds itself in `hosts` and joins the leader at the first host's name and that port, and the leader starts its workers on the second host once its own start completes. A worker compiled from other sources than the leader is refused at registration, naming both builds:

```bash
# on rank-1, then on rank-2, from the repository root of each: the deployment's crate
cp -r configs/minimax_h3/ulysses8-two-host fasth3-two-host
sed -i -e 's/^name = .*/name = "fasth3-two-host"/' -e "s|\.\./\.\./\.\./|$PWD/|" -e '/^served_model_name/a\
max_running_requests = 2\
admin_config = { host = "0.0.0.0", port = 8000 }' fasth3-two-host/Cargo.toml
uniserve serve fasth3-two-host
```

Each host's main process holds the products of a request its ranks write: the condition media, the conditioning, the latents, the decoded and encoded video units with their splice tails, and the track. A product its ranks on one host write and ranks on the other read is copied between the two hosts' memories by the Transfer Server of the reading host's Storage Server, over NVLink where the two hosts share a fabric and over the network otherwise, after the call that writes it and before the call that reads it; the server places each request's stages on replicas that need no copy whenever one serves the stage. `fasth3-ulysses4x2-two-host` places each replica's text encoder, denoiser, decoders, codecs, muxer and media reader on one host, so its requests copy nothing between hosts. `ulysses8-two-host` and `ulysses8-reference-two-host` place one `model` worker across both hosts beside a `muxer` and a `reader` worker on the first host: the condition media the reader decodes and the conditioning the text encoder's first rank writes on the first host are copied to the second before its latent preparation, and in `ulysses8-two-host` the vision pixels before its text encoding. Every rank decodes its own units of each decode round into its host's memory and keeps its latents there, a round's splice tail passes from one decoder rank to the next over the decoder ranks' communicator inside the call, each host encodes the units its own ranks decoded, and the encoded units of the second host are copied to the first for the muxer. A copy that fails ends its request as migratable, and the daemon submits it again.

## Startup and capacity

| Option | Meaning |
| --- | --- |
| `video_config.max_seconds` | Longest admitted duration, 4 to 15 seconds; 15 by default. A value outside that range is refused at startup. |
| `video_config.sizes` | The output sizes startup prepares, each `WxH` in pixels, `["1344x768", "768x1344"]` by default; the sizes are listed under [Generate a video](#generate-a-video). The workers refuse at startup a size the checkpoint does not generate, naming the sizes it does, and a request for any other size is refused. |
| `max_model_len` | Longest prompt presentation in tokens, vision tokens included; required, since a pipeline keeps no key/value cache from which a length would follow. The text encoder itself accepts up to 262144 positions; the stated length bounds the prompt capacities startup prepares layouts and storage for (`video_config.text_capacities`). The official keyframe request presents 1935 tokens and the official video-plus-audio request 6913. |
| `video_config.text_capacities` | Prompt capacities that startup prepares, strictly increasing and none above `max_model_len`; `max_model_len` itself is always the largest, and each prompt runs in the smallest capacity that holds it. By default 1024, then steps of 2048, below `--max-model-len`. |
| `max_running_requests` | Concurrently running requests, up to the workers' request slots. |
| `video_config.max_condition_rows` | Denoiser rows one request's conditions may occupy. Without it the deployment provisions the largest condition set its denoiser admits at `video_config.max_seconds`, so no request is refused for its conditions: two keyframes for keyframe generation, and for references nine images at 4:1 and three videos of the generated length with their soundtracks, beside two keyframes where the denoiser packs them. A machine that cannot hold that set fails at startup, and a deployment that serves less states the rows, as below. A request whose conditions exceed a stated capacity is refused with `invalid_request`: the server counts the conditions as the denoiser packs them and names that total and `video_config.max_condition_rows`, and admission names a condition product that exceeds its own bound and the rows it needs. |
| `media_config.directory` | Directory under which `file://` condition URIs resolve, stated by its canonical path (absolute, through no symbolic link); `file://` is refused without it. |
| `media_config.allow_remote` | Whether `http(s)://` condition URIs are fetched; on by default, and `media_config.allow_remote = false` refuses them. |
| `mm_processor_kwargs` | Options of the video processor, as a JSON object; an option it does not take is refused at startup. Two size `ref2va` references. `reference_image_short_edge` is the short edge, in pixels, an image reference is encoded at, at most: a multiple of 32 up to the edge the served checkpoint declares, which is the default (2048 for MiniMax-H3 and OmniRef). A reference is only ever reduced: an image with a longer short edge scales down to it and a video with more pixels than the resolution of its aspect scales down to that resolution, while smaller references keep their own size on the 32-pixel grid. `"enlarge_references": true` also enlarges smaller ones to those sizes, as the released pipeline does. |
| `media_config.max_request_bytes` | Largest request body and fetched media in total, such as `512MiB`; 256 MiB by default. `media_config` takes every option of the request media schema (configuration.md, `media_config`), such as `max_bytes` per medium and the fetch and probe timeouts. |
| `mem_fraction_static` | Device storage each worker may hold for weights and KV cache; 0.70 by default. |

Startup prepares, and with graphs captures, every layout a request reaches: each frame count up to `video_config.max_seconds` at each resolution, and for a task with conditions each rung of the condition ladder. A layout's condition rows are real rows of every denoising step, so a request runs in the smallest rung that holds its conditions and its steps cost its own rows, not the deployment's capacity. The server derives the ladder from the condition capacity, and it takes no option: 1,024 rows, doubling, with a rung halfway between two doublings from 4,096 rows up, and the capacity last. A rung is one more captured graph per frame count and resolution, about a second of startup each at five seconds, and the rungs share one arena. Fewer resolutions, capacities and seconds start faster and hold less storage. The first startup also compiles kernels. Serving every FastH3 size needs fewer text capacities, such as `video_config.text_capacities = [1024, 10240]`. 1536x672 needs more request storage than the other sizes. A deployment that does not fit fails before it reports ready and logs what each block holds.

A base denoiser counts one condition row per token: a five-second reference video with its soundtrack occupies about 38,000 rows, a 16:9 reference image at a 2048-pixel short edge about 7,300 and one at its own 2560×1440 size 3,600. OmniRef packs each condition into whole 128-row tiles: an image or audio track takes `ceil(rows / 128)` tiles, and a video's token grid of latent frames × height/32 × width/32 takes `ceil(frames / 4) × ceil(height / 32 / 4) × ceil(width / 32 / 8)`. The official video-plus-audio request therefore occupies 38,124 rows on the base reference denoiser and 47,104 on OmniRef. The deployment's text capacity, condition capacity and seconds, and the storage they need, bound a request's packed sequence (prompt, conditions and generated rows).

The latent encoder's ranks (`temporal_units`) encode a request's condition units in rounds. Each round goes to the ranks that hold none of the request's calls: while the text encoder's ranks encode the prompt, the latent encoder's other ranks take the units round after round from the moment the media is read, and the text encoder's ranks join once the prompt is encoded. The text encoding is submitted when its vision features exist, so it never waits in a worker's queue ahead of those rounds. A reference image is split into bands of whole 32-pixel patch rows that fill one round, the round's units divided among the request's reference images, so a lone image's tiles are encoded on every rank of the round; a round here is what the latent encoder covers while the prompt is encoded, the ranks it does not share with the text encoder, or all of its ranks when it shares every one; more images than one round holds encode whole, and when only images remain for a final partial round that can share it evenly, they split into the bands that fill it (nine images on four ranks: two rounds of whole images, then the ninth in four bands). The bands assemble the single-rank encoding exactly. Keyframes and reference-video windows remain one unit each. With graphs, startup captures the encoding of one 256-pixel still-frame tile, which keyframe and reference-image tiles replay; reference-video windows encode eagerly.

## Generate a video

`POST /v1/videos/sync` returns the MP4; the body is JSON, or `multipart/form-data` whose text parts carry the same fields, with `input_references` and `extra_params` as JSON text. The response states what was generated in `x-video-size`, `x-video-num-frames` and `x-video-fps`.

```bash
curl --fail-with-body --max-time 600 http://127.0.0.1:8000/v1/videos/sync \
  -H 'Content-Type: application/json' \
  -d '{"model":"FastH3","prompt":"A clear stream flows through a green forest while birds sing.","size":"1344x768","seconds":5,"seed":1000}' \
  --output forest.mp4
```

A reference with a `frame_index` anchors a generated frame: an image keyframe at the first (`0`) or last (`-1`) frame. A reference without one conditions the generation as a whole; the references are listed in order, and the prompt names them `<Picture 1>`, `<Video 1>` and `<Audio 1>`:

```json
{
  "model": "MiniMax-H3",
  "prompt": "subject_definitions:\n<Subject 1> is the man in <Picture 1>.\n<Audio 1> is the voice timbre reference for <Subject 1>'s voice. ...",
  "input_references": [
    {"type": "image", "url": "file:///srv/media/subject.png"},
    {"type": "audio", "url": "file:///srv/media/voice.mp3"}
  ],
  "seconds": 5
}
```

The request fields are the same for every video model; any other field is refused, naming it.

| Field | Rule |
| --- | --- |
| `model`, `prompt` | Required: the served model name and plain text without the model's vision tokens. |
| `negative_prompt` | What the generation steers away from, for a model that takes one. |
| `size` | The output size, `WxH` in pixels. |
| `seconds` | The duration, a number or a numeric string; the model aligns it to a frame count it generates. Exclusive with `num_frames`. |
| `num_frames` | The exact frame count, one the model generates. Exclusive with `seconds`. |
| `fps`, `seed`, `num_inference_steps`, `guidance_scale` | The output frame rate, the noise seed, the denoiser evaluations and the classifier-free guidance scale, each for a model that takes it. |
| `input_references` | Reference media in request order, each with `type` (`image`, `video` or `audio`), `url` (`data:`, `http(s)://` or `file://`), and optionally `frame_index`, the generated frame it anchors, counted from the last when negative, and `start_time_seconds`, where a video or audio reference starts. |
| `extra_params` | Options the model defines, as a JSON object. |

### MiniMax-H3 mapping

| Field | MiniMax-H3 |
| --- | --- |
| Task | Derived from `input_references`: none is `t2va`; image keyframes alone, with `frame_index` `0`, `-1` or both in that order, are `fl2va`; any reference without a `frame_index` makes the request `ref2va`, which takes up to two keyframes beside its references. The task must be one the served denoiser serves. |
| `input_references` | `ref2va` takes up to the references the served checkpoint declares, which `/v1/capabilities` reports (9 images, 3 videos and 3 audio tracks, 12 in total, for MiniMax-H3 and OmniRef). A video reference contributes its soundtrack when it has one. `start_time_seconds` applies to video references: it skips the first `floor(s × 24 + 0.5)` frames of the video's timeline at 24 fps and the first `floor(s × rate + 0.5)` samples of its soundtrack, and the video needs at least 22 frames of that timeline after it. A `ref2va` request's keyframes are fitted to the generated resolution as an `fl2va` request's are (the first stretched onto it, a second cover-cropped) and are not shown to the conditioner. |
| `size` | One of the deployment's `video_config.sizes`. Without it, an `fl2va` request's resolution follows its first keyframe by the resolution rule (a 768-pixel short edge, an area of at most 768 × 1344 pixels, sides multiples of 32), and must be a served size; every other request takes the first served size. |
| `seconds` | 4 to `video_config.max_seconds`. A video has `seconds × 24` frames, rounded half to even and extended to the next count of the frame rule, 17n + 5: 4 seconds give 107 frames, 5 give 124, 8 give 192 and 15 give 362. A `ref2va` request whose references carry exactly one soundtrack may omit it and lasts as long as that soundtrack after its start. |
| `num_frames` | Must already be a count of the frame rule, from the count 4 seconds generate to the count `video_config.max_seconds` generates: 107 to 124 frames for a 5-second deployment, although 124 frames last 5.17 seconds. |
| `fps` | 24 when stated. |
| `num_inference_steps` | When stated, the schedule's denoiser evaluations, which the served checkpoint fixes and `/v1/capabilities` reports. |
| `seed` | Drawn at random when not stated, as for every request. |
| `negative_prompt`, `guidance_scale`, `extra_params` | Refused: the schedule runs without classifier-free guidance, and the model defines no extra parameter. |

The sizes MiniMax-H3 generates:

| Short edge | `21:9` | `16:9` | `4:3` | `1:1` | `3:4` | `9:16` |
| --- | --- | --- | --- | --- | --- | --- |
| 768 | 1536x672 | 1344x768 | 1024x768 | 768x768 | 768x1024 | 768x1344 |

Every request generates one video.

`POST /v1/videos` creates an asynchronous job instead and returns its record, which states the generated `size`, `num_frames`, `fps` and `seconds` (the generated duration as a decimal string); `GET /v1/videos/{id}` reports its state (`queued`, `in_progress`, `completed`, `failed`) and progress, `GET /v1/videos/{id}/content` returns the MP4, `GET /v1/videos` lists jobs and `DELETE` cancels one. Jobs live in the server process for `video_job_config.retention` seconds (one hour by default), within `video_job_config.max_bytes` of retained MP4s (1 GiB by default); a job whose video does not fit fails with `artifact_capacity_exceeded`. Synchronous requests do not use the job store.

## The MiniMax-H3 package

MiniMax-H3 and its FastH3 students are the model package `packages/minimax-h3`, a library crate whose `register` registers, for the pipeline class `MiniMaxH3ModularPipeline`, its model and the rules of its pipeline (`uniserve::register::video`). Every deployment of `configs/minimax_h3` composes it, and the engine serves the class with what the module states; the engine holds no MiniMax-H3 code ([Model packages](../architecture.md#model-packages)). A deployment of it on one GPU:

```toml
# fasth3/Cargo.toml
[package]
name = "fasth3"
version = "0.1.0"
edition = "2024"

[dependencies]
minimax-h3 = { path = "/srv/uniserve/packages/minimax-h3" }
uniserve = { path = "/srv/uniserve/crates/uniserve" }

[package.metadata.uniserve]
model = "FastVideo/FastVideo-FastH3-8-Step-V2"
served_model_name = "FastH3"
max_model_len = 2048
video_config = { max_seconds = 5, text_capacities = [2048], sizes = ["1344x768"] }

[[package.metadata.uniserve.worker_groups]]
id = "flow"
ranks = ["cuda:0"]
queue_depth = 6
[package.metadata.uniserve.worker_groups.blocks.text_encoder]
[package.metadata.uniserve.worker_groups.blocks.transformer]
[package.metadata.uniserve.worker_groups.blocks.video_decoder]
distribution = "temporal_units"
[package.metadata.uniserve.worker_groups.blocks.audio_decoder]
distribution = "temporal_units"
[package.metadata.uniserve.worker_groups.blocks.latent_encoder]
ranks = [0]
[package.metadata.uniserve.worker_groups.blocks.video_codec]
distribution = "temporal_units"
[package.metadata.uniserve.worker_groups.blocks.muxer]
ranks = [0]
[package.metadata.uniserve.worker_groups.blocks.media_reader]
ranks = [0]
```

```rust
// fasth3/src/main.rs
fn main() {
    minimax_h3::register();
}
```

The rules (`MinimaxH3Pipeline`, the package's `uniserve::video::Video`) state the pipeline to the engine:

| Rule | States |
| --- | --- |
| Composition | Which source holds each component: the checkpoint, the base release an export continues (the `base_model_revision` of its `fastvideo_inference.json`) for the components the export omits, and an adapter whose edits are fused into `transformer`; and the precision each component's projections are read in under the deployment's `quantization` or a packed ModelOpt export's manifest ([Precision](#precision)) |
| Pipeline | The phases, the products they pass and the blocks: `text_encoder`, `transformer`, `transformer_ref`, `video_decoder`, `audio_decoder` and `latent_encoder`, each with the components its ranks compute with, so a rank reads the weights of its own blocks alone |
| Tasks and capacities | The kinds of request the placed network serves (`t2va` and `fl2va` on `transformer`, `ref2va` on `transformer_ref`), the resolutions, the timelines a duration admits, the rows a condition set takes and the largest references a layout holds |
| Layout and schedule | A request's packed layout, its denoising steps (the base release's 50-point grid, a student's DMD ladder or parallel-decoding block grid) and its condition pieces |
| Media | The pixel and audio formats conditions are read in, the vision tokens and patch grid of an image or a video, the clip windows the decoders read and the splices that fade a clip against its predecessor |
| Description | What request processing binds the placed denoiser's video processor with |

The rules run in an instance of the module of their own over the composed checkpoint's files and read no weight; request-level facts that request processing also states (the output clock, the frame and resolution rules, the reference limits) come from `processing::minimax_h3`, so both sides apply one statement.

The model reads its checkpoint itself, each component from the source the composition names: the network's `transformer/config.json`, the schedulers' shifts, and a FastH3 student's `fastvideo_inference.json` (a DMD ladder or a parallel-decoding block grid, and its attention, dense or video sparse); the base release runs its 50-point grid. The checkpoint a rank opens presents the network it denoises with (`transformer`, or `transformer_ref` for `ref2va`), an export's components from the base release it continues, and an adapter's contract from the adapter's directory, whose edits are fused into the network's weights as they are read ([FastH3 adapters](#fasth3-adapters)). A request keeps four contexts: the prompt's features and the conditioning the network reads, appended and keyed by content, and the video and audio latents, which every denoising step overwrites. Its `next` names the functions a request computes in turn and their calls: `encode`, `condition` (the latent preparation), the schedule's `denoise` steps, `decode_audio` and one `decode_video` per media unit; the scheduler plans the request's calls from these answers. Its `forward` computes the function each call of the pipeline names:

| Function | Computes |
| --- | --- |
| `encode` | The prompt's features: Qwen3-VL's first 50 language layers over its tokens, each image's and video's merged patches from the vision tower in place of its placeholders and its DeepStack features added |
| `initialize` | Every schedule level's modulation, and a parallel-decoding student's stacked output heads fused per block, once the weights are read |
| `noise`, `start` | The request's initial latents, drawn as the reference draws them for the seed (`torch.randn` on a CPU generator seeded with it, one for each modality), and a parallel-decoding student's draw scaled to its first node's level |
| `condition_noise` | A visual condition's anchoring draw as the reference draws it: a generator of its own seeded with the request's seed, its normals over the generated video's latent frames and one frame for each visual condition, the condition's leading frames kept |
| `condition`, `condition_media`, `condition_audio` | The refined prompt rows; a keyframe's, an image's or a video's rows: its pixels encoded by the video VAE's encoder, anchored at its draw and projected; a soundtrack's rows: its samples encoded by the audio VAE's encoder (the DAC encoder and the attention projection to the mean of its posterior) and projected |
| `denoise` | One evaluation of the diffusion transformer over the request's packed rows and the Euler step of both latents |
| `gather_video`, `decode_video` | A clip's latent block and its frames from the video VAE's ViT decoder, in 256-pixel tiles |
| `decode_audio` | The track's waveform from the BigVGAN vocoder |
| `splice` | A decoded clip's runs on the timeline, its first frames faded against its predecessor |

A deployment of the package serves every request and checkpoint of the table above: text-to-video (`t2va`), keyframe (`fl2va`) and reference (`ref2va`) requests, on the base release's `transformer` and `transformer_ref`, the FastH3 DMD students, the OmniRef exports (their 128-row tiles of 4 latent frames by 4 by 8 tokens, their parallel-decoding block grid) and an adapter fused over the base release, in every layout of `configs/minimax_h3`: the network split over a Ulysses group, an all-gather degree, a tensor or a layer split, and the text encoder over a tensor split. Each component reads its weights in the representation the deployment's `quantization` or a packed ModelOpt export declares for it ([Precision](#precision)): a projection whose representation encodes its weight is loaded by the engine as that projection, and the package's product over it is the engine's FP8 or NVFP4 product.

## Precision

A dense BF16 checkpoint states its precision with `quantization`. A mode gives four modules a representation each, and `modules` overrides parts of a mode by the names `attention`, `mlp`, `text_encoder` and `video_vae`, as in `quantization = { mode = "quality", modules = { video_vae = "fp16" } }`:

| Mode | Denoiser attention | Denoiser MLP | Text encoder | Video VAE |
| --- | --- | --- | --- | --- |
| `quality` (default) | BF16 | BF16 | BF16 | FP16 |
| `balanced` | BF16 | BF16 | BF16 | NVFP4 |
| `performance` | BF16 | FP8 | BF16 | NVFP4 |
| `maximum` | BF16 | NVFP4 | FP8 | NVFP4 |

Every mode is served: an FP8 or NVFP4 module's projections are converted from the dense checkpoint when the engine loads it, and their products encode each activation at a scale measured from it on every call (below). A selection of another module, or of a representation its module does not take (`attention`, `mlp` and `text_encoder` take `bf16`, `fp8` or `nvfp4`; `video_vae` takes `fp16`, `bf16` or `nvfp4`), is refused by its path. `video_vae = "bf16"` is refused when the engine opens the checkpoint: the decoder computes in FP16, the type its reference computes in, and its raster, splice and codec read FP16. The packed NVFP4 checkpoints carry their own precision and take no `quantization`.

### What each module converts

A module in FP8 or NVFP4 converts these projections of the dense checkpoint; everything else (norms, embeddings, the modulation, the refiner, the input and output heads, the vision tower, the condition encoders and the audio VAE) keeps the checkpoint's representation:

| Module | Projections converted |
| --- | --- |
| `attention` | each block of every denoiser network the checkpoint holds: `attn.to_q`, `attn.to_k`, `attn.to_v`, `attn.to_gate_compress` (sparse students) and `attn.to_out.0` |
| `mlp` | each block of every denoiser network: `ff.net.0.proj` (the value and gate halves, one product) and `ff.net.2` |
| `text_encoder` | each retained language layer: `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj` |
| `video_vae` | each decoder block: `attn.to_q`, `attn.to_k`, `attn.to_v`, `attn.to_out.0`, `ff.net.0.proj` and `ff.net.2`, the projections the packed NVFP4 export calibrates; `post_quant_conv`, `proj_in` and `proj_out` stay FP16, and the decoder computes in FP16 as it does for the export |

### Conversion at load

The engine converts a projection once, on the host, as the weight loader reads it: the checkpoint's own values (BF16, or FP32 for the video VAE) are encoded with one tensor scale per checkpoint tensor, taken from the largest magnitude of the whole tensor, so a tensor-parallel rank's share is exactly the part of the one-device encoding it holds and every layout serves the same numbers. FP8 is E4M3 with the scale `amax / 448`, rounded to nearest even. NVFP4 is packed E2M1 codes, two a byte, with an E4M3 scale per block of sixteen elements relative to the tensor scale `amax / (6 · 448)`, as the packed export stores it. A column-parallel share is whole rows of the encoding and a row-parallel share whole sixteen-element blocks of every row, with its block scales laid out for the share. The encoded weight goes to retained storage under a key naming the checkpoint file, the encoded type and the share, beside the tensor's largest magnitude as one FP32 number, so a later epoch on the host finds both without reading or encoding again. The device holds only the encoded weight (one byte per element for FP8, nine sixteenths of one for NVFP4), never the dense matrix; the host holds one copy of a projection's tensor, its share's checkpoint bytes and the encoded share while it encodes it. An NVFP4 product compiles whole tiles of 256 output channels and 256 contraction elements, so a projection whose share is not whole tiles (an `attention` selection under an eight-way Ulysses split, whose head shares are 896 channels) is refused when it loads, naming the projection.

### The activation's scale

A converted projection encodes its activation at a scale measured from that activation on every call. On the device, within the forward and its captured graphs, the largest magnitude of each row is reduced, the rows' maxima are folded into the activation's largest magnitude `amax`, and from it and the weight's largest magnitude one launch writes the encoder's multiplier `R / amax` and the product's factor `(amax / R) · (amax_w / R)`, with `R = 448` for FP8 and `6 · 448` for NVFP4 (an `amax` below `1e-12` is taken as `1e-12`). The encode and the product read both from device memory, so nothing waits for the host. Each rank measures the activation it holds (its rows of a sequence split, its share of a row-parallel contraction), and each partial product is scaled by its own factor before the ranks' sums meet, so no collective is added.

### Accuracy

Each encoded element differs from its value by at most what its format's rounding allows: for FP8, `2⁻⁴ |x| + 2⁻¹⁰ s` with `s` the tensor scale (half a unit of E4M3's three-bit mantissa, and of its smallest subnormal step); for NVFP4, `(17/96) · b + 6 · 2⁻¹⁰ s` with `b` the largest magnitude of the element's block (half the widest step of E2M1, one block scale, times the block scale's own E4M3 rounding of at most `2⁻⁴`). A product therefore differs from the dense product of the same rows by at most `Σ_k (e_x |w| + |x| e_w + e_x e_w)` over its contraction, plus the FP32 accumulation and the one rounding into the output type; the library's tests hold every converted product to that bound against an exact reference. Frames are expected to differ from `quality`'s: the per-pixel tolerance the end-to-end suite compares two runs of one precision with does not hold between precisions. For FastH3 8-step on one B200 (1344x768, 124 frames, seed 1000), the video's PSNR against `quality` is 34.4 dB under `balanced`, whose soundtrack is identical; 14.5 dB under `performance`; and 11.9 dB under `maximum`, against 12.6 dB for the student's calibrated NVFP4 export. A feed-forward in FP8 or NVFP4 moves the eight-step trajectory to another rendering of the prompt, as the calibrated export does, rather than adding noise to the same one.

## Further guides

- [Evaluation](evaluation.md): the published measurements and fixed workloads.

## Troubleshooting

| Symptom | Remedy |
| --- | --- |
| A kernel's compile error in an engine's log | Check what `crates/compile/python/.venv/bin/uniserve-compile toolchain` reports (the CUDA 13 toolkit through `pkg-config cudart-13.0`, and the C++ compiler). |
| `unsupported FastH3 checkpoint` | Use a checkpoint from the table above; the message names the `fastvideo_inference.json` field it cannot serve. |
| `checkpoint format 'modelopt_nvfp4' owns its numerical configuration` | Drop `quantization` for a packed NVFP4 checkpoint. |
| `the video VAE decoder computes in fp16` | Select `video_vae = "fp16"` or `"nvfp4"`. |
| `is not whole tiles of 256` naming a converted projection | Select `bf16` or `fp8` for that module, or serve a layout whose shares are whole tiles. |
| `NVML reports no device storage for process` | Run the container in the host's process ID namespace (`--pid=host`). |
| Startup refuses a static storage grant, or GPU out of memory | Raise `mem_fraction_static`, serve fewer resolutions, capacities or seconds, or shard the denoiser further. |
| `invalid_request` naming a condition product's rows and its bound, or the packed condition rows and `video_config.max_condition_rows` | Serve with a larger `video_config.max_condition_rows`, or without it to provision the largest condition set, or send fewer or smaller references. |
| `invalid_request` naming the prompt length | Raise `max_model_len`. |
| A refused `file://` condition | Set `media_config.directory` to a directory that holds the path. |
| An OmniRef start that cannot find a base file | Let the server download the pinned revision, or download it into the Hugging Face cache as above. |
