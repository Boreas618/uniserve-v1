"""The build module of the sparse layer's native module (`sparse_layer.cu`).

Two units, the layer's kernels and their C entry (`sparse_layer.cu`) and the
launch of the routed experts (`experts.cu`, the gated delta layer's routed
expert kernel of `gdn/experts.cuh`), compiled against CUTLASS's C++ headers,
which the locked `flashinfer-python` distribution installs, and linked into one
native module with the CUDA driver library (the tensor maps of the E4M3
attention). The module is compiled once per rank shape of the layer's
tensor-parallel axis (`layers::ops::SparseShape`): its constants `ranks`,
`heads` (a rank's query heads) and `columns` (a rank's intermediate columns of
each expert) become the units' `QSA_RANKS`, `QSA_HEADS` and
`QSA_EXPERT_COLUMNS` (`shape.h`), and one object of a shape serves every call
and every stage. The routed expert kernel's headers are compiled for the gated
delta layer's shape at the same ranks (`layers::ops::DeltaShape`: `ranks`,
`key_heads`, `value_heads`, `columns` become `GDN_RANKS`, `GDN_KEY_HEADS`,
`GDN_VALUE_HEADS`, `GDN_EXPERT_COLUMNS`, `gdn/weights.cuh`), as the prefill
expert module compiles them.
"""

import json

from hlse_compile import cuda, fetch

#: The fields of `hlse_sparse_layer_call` in declaration order
#: (`sparse_layer.h`), by which the compile base packs a launch's arguments, the
#: error buffer trailing them.
FIELDS = [
    ("stage", "i64"),
    ("rows", "i64"),
    ("tokens", "i64"),
    ("multiprocessors", "i64"),
    ("hc_hidden", "*u8"),
    ("hc_block", "*u8"),
    ("hc_logits", "*u8"),
    ("hc_logits_stride", "i64"),
    ("hc_norm", "*u8"),
    ("hc_down", "*u8"),
    ("hc_up_tiles", "*u8"),
    ("hc_next", "*u8"),
    ("hc_normed", "*u8"),
    ("hc_product", "*u8"),
    ("hc_low", "*u8"),
    ("hc_injection", "*u8"),
    ("hc_mixed", "*u8"),
    ("hc_k_splits", "i64"),
    ("block_input", "*u8"),
    ("projected", "*u8"),
    ("qkv_tiles", "*u8"),
    ("q_norm", "*u8"),
    ("k_norm", "*u8"),
    ("index_q_norm", "*u8"),
    ("index_k_norm", "*u8"),
    ("inv_freq", "*u8"),
    ("position", "*u8"),
    ("entry", "*u8"),
    ("state_entry", "*u8"),
    ("live", "*u8"),
    ("leading", "*u8"),
    ("trailing", "*u8"),
    ("query", "*u8"),
    ("index_query", "*u8"),
    ("key", "*u8"),
    ("value", "*u8"),
    ("key_written", "*u8"),
    ("value_written", "*u8"),
    ("index_keys", "*u8"),
    ("index_stride", "i64"),
    ("groups_per_block", "i64"),
    ("index_tables", "*u8"),
    ("index_width", "i64"),
    ("index_written", "*u8"),
    ("slots", "*u8"),
    ("ring_keys", "*u8"),
    ("ring_positions", "*u8"),
    ("ring_key_pages", "*u8"),
    ("ring_position_pages", "*u8"),
    ("token_key_pages", "*u8"),
    ("token_position_pages", "*u8"),
    ("capacity", "i64"),
    ("lanes", "i64"),
    ("axes", "i64"),
    ("scores", "*u8"),
    ("columns", "i64"),
    ("top_scores", "*u8"),
    ("top_indices", "*u8"),
    ("top_width", "i64"),
    ("chosen", "*u8"),
    ("select_mode", "i64"),
    ("shard_attend", "i64"),
    ("radix_parts", "i64"),
    ("attention_splits", "i64"),
    ("kv_keys", "*u8"),
    ("kv_values", "*u8"),
    ("key_scales", "*u8"),
    ("value_scales", "*u8"),
    ("kv_stride", "i64"),
    ("page", "i64"),
    ("kv_tables", "*u8"),
    ("kv_width", "i64"),
    ("kv_dtype", "i64"),
    ("kv_blocks", "i64"),
    ("partial", "*u8"),
    ("lse", "*u8"),
    ("attended", "*u8"),
    ("o_tiles", "*u8"),
    ("reduce_input", "*u8"),
    ("reduce_output", "*u8"),
    ("unicast", "*u8"),
    ("multicast", "*u8"),
    ("local", "*u8"),
    ("region_bytes", "i64"),
    ("rank", "i64"),
    ("ranks", "i64"),
    ("gate_tiles", "*u8"),
    ("fuse_router", "i64"),
    ("logits", "*u8"),
    ("expert_counts", "*u8"),
    ("expert_lists", "*u8"),
    ("choice_experts", "*u8"),
    ("choice_weights", "*u8"),
    ("choice_scales", "*u8"),
    ("shared_mid", "*u8"),
    ("quantized", "*u8"),
    ("up_gate", "*u8"),
    ("up_gate_scales", "*u8"),
    ("down", "*u8"),
    ("down_scales", "*u8"),
    ("first_scales", "*u8"),
    ("second_scales", "*u8"),
    ("routed", "*u8"),
    ("shared_down", "*u8"),
    ("combined", "*u8"),
    ("pack_source", "*u8"),
    ("pack_scales", "*u8"),
    ("pack_output", "*u8"),
    ("pack_output_scales", "*u8"),
    ("pack_tiles", "*u8"),
    ("pack_input_scale", "*u8"),
    ("pack_intermediate_scale", "*u8"),
    ("pack_rows", "i64"),
    ("pack_columns", "i64"),
    ("ring_override", "*u8"),
]

#: The translation units of the module.
UNITS = ("sparse_layer.cu", "experts.cu")


def compile(request):
    cutlass = fetch.installed(
        "flashinfer-python", "flashinfer/data/cutlass/include"
    )
    # One rank shape for both units: the sparse layer's (`shape.h`) and the
    # gated delta layer's at the same ranks, whose routed expert kernel both
    # layers run (`gdn/weights.cuh`).
    definitions = {
        "QSA_RANKS": int(request.field("ranks")),
        "QSA_HEADS": int(request.field("heads")),
        "QSA_EXPERT_COLUMNS": int(request.field("columns")),
        "GDN_RANKS": int(request.field("ranks")),
        "GDN_KEY_HEADS": int(request.field("key_heads")),
        "GDN_VALUE_HEADS": int(request.field("value_heads")),
        "GDN_EXPERT_COLUMNS": int(request.field("columns")),
    }
    units = [
        cuda.Unit(
            source=request.package / name,
            standard="c++17",
            includes=[request.package, cutlass],
            definitions=definitions,
            relaxed_constexpr=True,
        )
        for name in UNITS
    ]
    # The driver library encodes the tensor-memory attention's tensor maps.
    cuda.native(request, units, libraries=["cuda"])
    metadata = {
        "name": "hlse_launch",
        "signature": dict(FIELDS),
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
