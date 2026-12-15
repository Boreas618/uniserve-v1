"""Compile the fused prefill sparse-indexer module (`prefill_select.cu`).

One translation unit, compiled once independently of TP rank count.
"""

import json

from hlse_compile import cuda

#: Fields of `hlse_prefill_select_call` (`prefill_select.h`), in order.
FIELDS = [
    ("stage", "i64"),
    ("tokens", "i64"),
    ("multiprocessors", "i64"),
    ("projected", "*u8"),
    ("q_layernorm", "*u8"),
    ("k_layernorm", "*u8"),
    ("cos", "*u8"),
    ("sin", "*u8"),
    ("inv_freq", "*u8"),
    ("coordinates", "*u8"),
    ("position", "*u8"),
    ("entry", "*u8"),
    ("state_entry", "*u8"),
    ("live", "*u8"),
    ("leading", "*u8"),
    ("trailing", "*u8"),
    ("slots", "*u8"),
    ("ring_override", "*u8"),
    ("queries", "*u8"),
    ("index_query", "*u8"),
    ("index_keys", "*u8"),
    ("index_stride", "i64"),
    ("groups_per_block", "i64"),
    ("index_tables", "*u8"),
    ("table_entries", "i64"),
    ("index_width", "i64"),
    ("index_written", "*u8"),
    ("ring_keys", "*u8"),
    ("ring_positions", "*u8"),
    ("ring_key_pages", "*u8"),
    ("ring_pos_pages", "*u8"),
    ("token_key_pages", "*u8"),
    ("token_pos_pages", "*u8"),
    ("capacity", "i64"),
    ("lanes", "i64"),
    ("axes", "i64"),
    ("eps_bits", "i64"),
    ("mrope_interleaved", "i64"),
    ("mrope_half_0", "i64"),
    ("mrope_half_1", "i64"),
    ("mrope_half_2", "i64"),
    ("mrope_half_3", "i64"),
    ("row_start", "i64"),
    ("local_rows", "i64"),
    ("sub_start", "i64"),
    ("sub_end", "i64"),
    ("columns", "i64"),
    ("select_mode", "i64"),
    ("radix_parts", "i64"),
    ("top_width", "i64"),
    ("fill_tail_start", "i64"),
    ("scores", "*u8"),
    ("top_scores", "*u8"),
    ("top_indices", "*u8"),
    ("best_out", "*u8"),
    ("selection", "*u8"),
]


def compile(request):
    unit = cuda.Unit(
        source=request.package / "prefill_select.cu",
        standard="c++17",
        includes=[request.package],
        relaxed_constexpr=True,
    )
    cuda.native(request, [unit])
    metadata = {
        "name": "hlse_launch",
        "signature": dict(FIELDS),
        "error_bytes": 512,
    }
    (request.output / "metadata.json").write_text(
        json.dumps(metadata, indent=2)
    )
