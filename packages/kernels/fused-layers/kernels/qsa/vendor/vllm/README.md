# vLLM top-k sources

These CUDA C++ headers keep their upstream implementation, the histogram top-k the sparse layer's selection runs for rows of up to 20480 groups (`select.cuh`), with one change: the exact rescan (`exact_topk_rescan` without staged candidates) gives the places left for keys equal to the 512th best to the lowest indices, in index order, where upstream gives them out in atomic order; the selected set is then the same on every run. The enclosing module provides the launch, the ascending order of the selected groups and their expansion into positions.

They were retrieved from the vLLM v0.33.0 release:

- https://github.com/vllm-project/vllm/blob/v0.33.0/csrc/topk_histogram_4096.cuh
- https://github.com/vllm-project/vllm/blob/v0.33.0/csrc/topk_histogram_4096_overflow.cuh

The accompanying `LICENSE` is the Apache License 2.0 from the vLLM v0.33.0 release.
