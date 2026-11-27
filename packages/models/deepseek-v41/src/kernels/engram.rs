//! Engram n-gram hashing, MXFP8 table lookup, and signed-sqrt stream gating kernels.

use evoserve::compute::{self, Arg, Grid, Value};
use evoserve::kernel::Kernel;
use evoserve::tensor::DType;
use evoserve::{Result, register};

use super::{HC_ROPE_QUANT_SM100, Param, is_sm100, launch, request_lanes, warps};

operator! {
    EngramHash, EngramHashArgs = "engram_hash" {
        ids: read,
        positions: read,
        offsets: read,
        history: read,
        map: read,
        multipliers: read,
        primes: read,
        starts: read,
        out: write,
    }
}

struct EngramHashKernel;

impl Kernel<EngramHash> for EngramHashKernel {
    fn launch(&self, a: EngramHashArgs<'_>) -> Result<()> {
        let tokens = a.ids.len();
        if tokens == 0 {
            return Ok(());
        }
        let requests = a.offsets.len() - 1;
        let (layers, ngram) = (a.multipliers.shape()[0], a.multipliers.shape()[1]);
        let heads = a.primes.shape()[2];
        // Verification steps lend per-token preceding history `[tokens, ngram - 1]`; prefill
        // lends per-request history `[requests, ngram - 1]` (decode has `tokens == requests`).
        let per_token_history = a.history.len() == tokens;

        if is_sm100()?
            && (2..=8).contains(&ngram)
            && a.ids.dtype() == DType::U32
            && a.positions.dtype() == DType::I32
            && a.offsets.dtype() == DType::U32
            && a.history.dtype() == DType::U32
            && a.map.dtype() == DType::I32
            && a.multipliers.dtype() == DType::U32
            && a.primes.dtype() == DType::I32
            && a.starts.dtype() == DType::I32
            && a.out.dtype() == DType::I32
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_hash_sm100")),
                    ("layers", Value::from(layers)),
                    ("ngram", Value::from(ngram)),
                    ("heads", Value::from(heads)),
                    ("per_token_history", Value::Bool(per_token_history)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.ids),
                Arg::Read(a.positions),
                Arg::Read(a.offsets),
                Arg::Read(a.history),
                Arg::Read(a.map),
                Arg::Read(a.multipliers),
                Arg::Read(a.primes),
                Arg::Read(a.starts),
                Arg::Write(a.out),
                Arg::from(requests),
                Arg::from(tokens),
                Arg::from(a.map.len()),
            ];
            return compute::launch(&module, Grid::linear(tokens.div_ceil(4)), &mut args);
        }

        let lanes = request_lanes(a.offsets);
        launch(
            "engram_hash",
            vec![
                Param::Read("ids_ptr", a.ids),
                Param::Read("positions_ptr", a.positions),
                Param::Read("offsets_ptr", a.offsets),
                Param::Read("history_ptr", a.history),
                Param::Read("map_ptr", a.map),
                Param::Read("multipliers_ptr", a.multipliers),
                Param::Read("primes_ptr", a.primes),
                Param::Read("starts_ptr", a.starts),
                Param::Write("out_ptr", a.out),
                Param::Int("requests", requests),
                Param::Int("tokens", tokens),
                Param::Int("vocabulary", a.map.len()),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("NGRAM", Value::from(ngram)),
                ("HEADS", Value::from(heads)),
                ("PER_TOKEN_HISTORY", Value::Bool(per_token_history)),
                lanes,
                warps(1),
            ],
            [tokens, 1, 1],
        )
    }
}

operator! {
    EngramLookup, EngramLookupArgs = "engram_lookup" {
        hashes: read,
        table: read,
        scale: read,
        layer: integer,
        first: integer,
        out: write,
    }
}

struct EngramLookupKernel;

impl Kernel<EngramLookup> for EngramLookupKernel {
    fn launch(&self, a: EngramLookupArgs<'_>) -> Result<()> {
        let tokens = a.hashes.len();
        if tokens == 0 {
            return Ok(());
        }
        let (layers, cols) = (a.hashes.shape()[1], a.hashes.shape()[2]);
        let dim = a.table.width();

        if is_sm100()?
            && dim > 0
            && dim.is_multiple_of(32)
            && a.hashes.dtype() == DType::I32
            && a.table.dtype() == DType::Fp8
            && a.scale.dtype() == DType::U8
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_lookup_sm100")),
                    ("layers", Value::from(layers)),
                    ("cols", Value::from(cols)),
                    ("dim", Value::from(dim)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.hashes),
                Arg::Read(a.table),
                Arg::Read(a.scale),
                Arg::Write(a.out),
                Arg::from(a.layer),
                Arg::from(a.first),
                Arg::from(a.table.len()),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, cols, 1],
                },
                &mut args,
            );
        }

        launch(
            "engram_lookup",
            vec![
                Param::Read("hashes_ptr", a.hashes),
                Param::Read("table_ptr", a.table),
                Param::Read("scale_ptr", a.scale),
                Param::Write("out_ptr", a.out),
                Param::Int("layer", a.layer),
                Param::Int("first", a.first),
                Param::Int("rows", a.table.len()),
            ],
            &[
                ("LAYERS", Value::from(layers)),
                ("COLS", Value::from(cols)),
                ("DIM", Value::from(dim)),
                warps(2),
            ],
            [tokens, cols, 1],
        )
    }
}

operator! {
    EngramGate, EngramGateArgs = "engram_gate" {
        h: read,
        kv: read,
        q_weight: read,
        k_weight: read,
        eps: float,
        out: write,
    }
}

struct EngramGateKernel;

impl Kernel<EngramGate> for EngramGateKernel {
    fn launch(&self, a: EngramGateArgs<'_>) -> Result<()> {
        let shape = a.h.shape();
        let (tokens, hc, dim) = (shape[0], shape[1], shape[2]);
        if tokens == 0 {
            return Ok(());
        }

        if is_sm100()?
            && dim == 5120
            && a.h.dtype() == DType::Bf16
            && a.kv.dtype() == DType::Bf16
            && a.q_weight.dtype() == DType::Bf16
            && a.k_weight.dtype() == DType::Bf16
            && a.out.dtype() == DType::Bf16
        {
            let module = compute::module(
                HC_ROPE_QUANT_SM100,
                &[
                    ("kernel", Value::Text("engram_gate_sm100")),
                    ("hc", Value::from(hc)),
                ],
            )?;
            let mut args = vec![
                Arg::Read(a.h),
                Arg::Read(a.kv),
                Arg::Read(a.q_weight),
                Arg::Read(a.k_weight),
                Arg::Write(a.out),
                Arg::from(a.eps),
            ];
            return compute::launch(
                &module,
                Grid {
                    blocks: [tokens, hc, 1],
                },
                &mut args,
            );
        }

        launch(
            "engram_gate",
            vec![
                Param::Read("h_ptr", a.h),
                Param::Read("kv_ptr", a.kv),
                Param::Read("q_weight_ptr", a.q_weight),
                Param::Read("k_weight_ptr", a.k_weight),
                Param::Write("out_ptr", a.out),
                Param::Float("eps", a.eps),
            ],
            &[
                ("HC", Value::from(hc)),
                ("DIM", Value::from(dim)),
                ("BLOCK", Value::Integer(1024)),
                warps(4),
            ],
            [tokens, hc, 1],
        )
    }
}

pub(super) fn register() {
    register::kernel::<EngramHash>("", EngramHashKernel);
    register::kernel::<EngramLookup>("", EngramLookupKernel);
    register::kernel::<EngramGate>("", EngramGateKernel);
}
