# evoserve-media

EvoServe's media component: the `evoserve-media` executable, which probes, decodes, encodes (H.264 with libx264, AAC) and muxes (MP4) media for EvoServe, with the FFmpeg 8.1.2 and libx264 shared libraries it links. EvoServe starts it as a separate process when a deployment serves video or a request carries audio or video inputs; a host that serves only chat, image inputs included, needs no media component.

This package is licensed under the GNU General Public License, version 3 or later (`COPYING`); `NOTICE` names the works it combines and their licenses, and `CORRESPONDING-SOURCE` states where its Corresponding Source is offered. EvoServe itself is licensed under the Apache License, Version 2.0, and its distribution contains none of this package.

An installation places `evoserve-media` in the environment's `bin/`, beside an `evoserve` installed into the same environment, and the libraries in `lib/evoserve-media/`, where the executable finds them by its run path. `evoserve` finds the component by `EVOSERVE_MEDIA_BIN`, else beside its own executable, else on `PATH` (EvoServe's `docs/configuration.md`, "Media component").

Build and install it from the EvoServe repository, or from the component's source release, with:

```bash
pip install ./backends/media/package        # or: uv pip install ./backends/media/package
```

The build compiles FFmpeg and libx264 from their pinned source archives (`backends/media/sources.toml`) and the executable with Cargo (`--features vendored`). It needs rustup, a C compiler, make, tar with xz, curl (when the source archives are not already beside `sources.toml`), and nasm on x86-64.
