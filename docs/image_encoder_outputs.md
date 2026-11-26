# Image encoder outputs

This engineering note records how the token scheduler serves an image's encoder output today, which is a narrowed form of the target design, and what completes it: the target design, the conditions it still lacks, its acceptance criteria and the follow-through. The architecture documentation describes the request path as it is served ([architecture.md](architecture.md), "A chat request with an image").

## What is served

An image input of a chat request takes record positions of its prompt, one per row of its vision encoder output, and is an input of the serving machine's arrival (`evoserve_core::serving::Placeholder`): its rows, the function that computes them, and its encoding digest, the digest of the client's image digest, the engine build that decodes the image, the identity of the vision weights and the numerics of the kernels (`backends/engine/src/scheduler/images.rs`). The keys of the cache blocks that hold an image's rows cover that digest. One prefill writes an image's block whole, a chunk that cannot hold a block ending before it; the prefill's batch carries each block it writes with its image (`engine::batch::VisionRows`), and the runner encodes the image into its content staging at the block's token rows on the batch's stream, ahead of the forward that reads them (`backends/engine/src/runner/step/content.rs`).

An encoder output lives for the batch that computes it and is no class of the buffer pool. A later request reuses an image's encoding only through the cached prefix blocks over the image: a request whose prompt and image are an earlier one's maps that prefix and encodes nothing, and a request that shows the same image after other text encodes it again. The cost is one encode per image per distinct prefix; the result is the same, since the encode is a function of the image and the encoder's weights alone.

## Target design

An image's encoder output is a row set of a context keyed by the input alone, held as pool rows and shared between requests whatever precedes the image:

- **Core (Rust, Verus, TLA+, TLAPS and TLC in step).** A context declared `content` is indexed by input rather than by record position: input `i`'s rows take cells `(i, j)` keyed by the declaration version, the context, the request's isolation root, the input's encoding digest and `j`. At `Admit`, `Resume` and `MoveGroup`, every input past the mapped prefix maps its content cells the group knows, independently of the prefix depth. A step reserves the content cells of the inputs it reaches that are not mapped (its `Grow` reaches them in that class); `LaunchRow::encodes` names those inputs alone, and the row names every input it reaches with its cells for the forward to read. A commit publishes the cells it encoded. The cells are released at the request's end and at a preemption. The invariants carry the content of a content cell (the encoding of its input's digest), C1 and C15 over content cells, and the privacy of cells a discarded or faulted step encoded and did not publish. `Contexts.tla` gains the input-indexed cells; `MC_Inputs` gains two requests of different text showing the same image; the TLAPS step proofs of admission, reservation, commit and release cover the new cells.
- **Pool and worker.** The content context is a paged class of the arena, which the pool places, moves and snapshots like any other; the runner encodes into, and the forward reads from, the cells' pages through the device block tables instead of the content staging.
- **Driver.** The scheduler grows, maps and publishes the content class as the machine states, and states the cells a row reads.

The same input-indexed rows let a media request keep its prompt's features and conditioning in the pool, which a preempted, drained or migrated media request needs to continue mid-trajectory rather than compute its calls again from its first ([architecture.md](architecture.md), "Media requests").

## Conditions missing for the target

- The serving machine's `Contexts` (`core/src/contexts`) admits a single prefix depth for every context of a request, and its `content` contexts are keyed by record blocks (`core/src/contexts/keys.rs`), so an encoding cannot be mapped past the prefix that holds it.
- The pool places pages of context classes alone; an input-indexed class must be a paged class of the arena.

## Acceptance criteria of the target

The scheduler's testkit cases of these behaviours pass on the target, beside the image cases that pass now (`tests/crates/testkit/tests/scheduler/execution/images.rs`, the image cases of `columns.rs`, `prefill.rs` and `observability/l6.rs`):

- A cached image skips its encode: a request that shows an earlier request's image after other text pins the encoder output the pool holds under the image's key, encodes nothing, and its prefill reads the output.
- An encode waits for room for its encoder output: a request whose output the arena has no room for waits, encodes nothing, and is admitted and encodes once the request ahead of it ended and its output can be evicted.
- A cached encoder output no request holds takes its room from the admission that pins it: an admission that pins it and encodes another image beside a running request that holds the rest of the arena waits until that request ended, and no step the scheduler counted as fitting finds no room.
- An encoder output the pool no longer holds is computed and committed again: the admission maps nothing for it, the step reserves and encodes it, and its commit publishes it under its key.

The core's Verus proofs, the TLAPS step proofs of the changed actions and the TLC model `MC_Inputs` pass with the input-indexed cells, and the GPU end-to-end tests of image input (`tests/python/e2e/test_image_inputs_http.py`, `tests/python/e2e/test_vision_package_http.py`) pass on the target.

## Follow-through

The target is the next change of the serving machine's contexts; the host tier it builds on (`TierLearned`, `core/src/contexts/ops_tier.rs`) is in place. The change replaces the content staging's encoding path and this note's [What is served](#what-is-served) whole, and removes this note.
