//! The kernels of `expert_exchange`: `alltoall`, DeepEP and MegaMoE, each a native module whose
//! lifecycle entries create the transport it launches over.
//!
//! A module holds the transport's lifecycle (`create`, `step`, `suspend`, `restore`, `release`,
//! `info`, `footprint`) beside its launch entry, all over the structures `ops::moe::exchange`
//! declares (`uniserve_expert_exchange.h`); the worker drives the lifecycle of the module the
//! group's kernel launches (`ops::moe::exchange::Transport::module`), and a launch takes its
//! direction from the call.
//!
//! - `alltoall`, at the operator's name: every rank maps every rank's workspace through the CUDA
//!   virtual-memory API and moves rows with plain stores and loads over NVLink. Every extent is a
//!   launch value, so one module serves every group whose ranks all hold experts.
//! - DeepEP, at `disaggregated`: DeepEP's elastic dispatch and combine, built against the pinned
//!   NCCL's device communicator, for a group whose leading ranks hold no experts. The extents are
//!   template arguments, so a module is compiled for one group and shape.
//! - MegaMoE, at `fused`: FlashInfer's fused kernel exchanges the tokens, runs the layer's packed
//!   experts and combines in one launch, compiled for one group and shape, its persistent grid
//!   sized to the device's multiprocessors.

use std::ffi::c_void;

use ops::abi::{self, MESSAGE};
use ops::compute::{self, Arg, File, Source};
use ops::moe::exchange::{Call, ExchangeArgs, ExpertExchange, Mode};
use ops::{Error, Kernel, LaunchGrid, Operator, Registry, Result};
use tensor::DType;

use super::{address, to_i64};

/// The `alltoall` module: every entry and the kernels in one unit.
const ALLTOALL: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("alltoall/build.py"),
        },
        File {
            path: "exchange.cu",
            text: include_str!("alltoall/exchange.cu"),
        },
    ],
    module: "build",
};

/// The DeepEP module: DeepEP's kernels behind the host code of one unit.
const DEEPEP: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("deepep/build.py"),
        },
        File {
            path: "exchange.cu",
            text: include_str!("deepep/exchange.cu"),
        },
    ],
    module: "build",
};

/// The MegaMoE module: the pinned kernel compiled by the CuTe DSL with its host launch, and the
/// transport around it.
const MEGAMOE: Source = Source::Cuda {
    files: &[
        File {
            path: "build.py",
            text: include_str!("megamoe/build.py"),
        },
        File {
            path: "entry.cpp",
            text: include_str!("megamoe/entry.cpp"),
        },
        File {
            path: "launcher.py",
            text: include_str!("megamoe/launcher.py"),
        },
        File {
            path: "megamoe.patch",
            text: include_str!("megamoe/megamoe.patch"),
        },
        File {
            path: "stage.cu",
            text: include_str!("megamoe/stage.cu"),
        },
    ],
    module: "build",
};

/// The multiprocessors DeepEP's dispatch and combine run on (its `num_sms`), of the device's: the
/// rest are left to the work beside the exchange. Their copy and reduce epilogues run on every
/// multiprocessor of the device.
const DEEPEP_MULTIPROCESSORS: u32 = 24;

/// The RDMA queue pairs DeepEP's kernels address (its `num_qps`), the allocation DeepEP makes for
/// a buffer that may span RDMA ranks without fast RDMA atomics. A group of this transport is one
/// NVLink domain, whose kernels move every row through peer-mapped windows and use no queue pair.
const QUEUE_PAIRS: u32 = 129;

/// The most routes per token the exchanges carry.
const MAX_TOP: u32 = 32;

pub(crate) fn register(registry: &mut Registry) {
    registry.kernel::<ExpertExchange, _>(crate::PACKAGE, "", Alltoall);
    registry.kernel::<ExpertExchange, _>(crate::PACKAGE, "disaggregated", DeepEp);
    registry.kernel::<ExpertExchange, _>(crate::PACKAGE, "fused", MegaMoe);
}

/// Refuses arguments no exchange launches: the rules every kernel's call meets.
fn check(args: &ExchangeArgs) -> Result<()> {
    const NAME: &str = ExpertExchange::NAME;

    let hidden = u64::from(args.hidden);
    let top = u64::from(args.top);
    let tokens = u64::from(args.tokens);

    if args.tokens > args.max_tokens {
        return Err(Error::argument(
            NAME,
            format!("{tokens} rows exceed the transport's {}", args.max_tokens),
        ));
    }
    if args.top == 0 || args.top > MAX_TOP || args.ranks == 0 || args.attention >= args.ranks {
        return Err(Error::argument(
            NAME,
            format!(
                "{} routes per token over {} ranks of which {} hold no experts",
                args.top, args.ranks, args.attention
            ),
        ));
    }
    if let Some(live) = &args.live {
        live.require_shape(NAME, &[1])?;
        if live.dtype != DType::U32 {
            return Err(Error::argument(
                NAME,
                format!("expected a u32 live count, found {}", abi::name(live.dtype)),
            ));
        }
    }
    if matches!(args.mode, Mode::Dispatch | Mode::Fused) {
        if args.mode == Mode::Dispatch {
            args.state.require_shape(NAME, &[tokens, hidden])?;
            if tokens != 0 {
                args.state.require_row(NAME, args.dtype, hidden)?;
            }
        }
        args.ids.require_shape(NAME, &[tokens, top])?;
        args.weights.require_shape(NAME, &[tokens, top])?;
        if args.ids.dtype != DType::U32 || args.weights.dtype != DType::F32 {
            return Err(Error::argument(
                NAME,
                "a dispatch sends u32 expert ids and FP32 route weights",
            ));
        }
    }
    if matches!(args.mode, Mode::Combine | Mode::Fused) {
        args.out.require_shape(NAME, &[tokens, hidden])?;
        if tokens != 0 {
            args.out.require_row(NAME, args.dtype, hidden)?;
        }
    }
    if (args.mode == Mode::Fused) != args.fused.is_some() {
        return Err(Error::argument(
            NAME,
            "a fused launch states its layer's operands, and no other launch does",
        ));
    }
    Ok(())
}

/// Launches `module` with the call `args` states. Under a meta context nothing is launched; a
/// launching context's call runs over the group's transport, which the context states.
fn launch(module: &compute::Module, args: &ExchangeArgs) -> Result<()> {
    const NAME: &str = ExpertExchange::NAME;

    // The transport is the group's launch resource, like the stream: a profile run computes the
    // call before any transport exists.
    let transport = match args
        .transport
        .filter(|transport| !transport.handle().is_null())
    {
        Some(transport) => transport.handle(),
        None if compute::device()?.is_none() => std::ptr::null_mut(),
        None => {
            return Err(Error::argument(
                NAME,
                "the call passed no transport; the exchange runs over the group's workspace",
            ));
        }
    };

    let mut call = Call {
        transport,
        states: address(&args.state),
        ids: address(&args.ids),
        weights: address(&args.weights),
        live: args.live.as_ref().map_or(std::ptr::null(), address),
        out: address::<c_void>(&args.out).cast_mut(),
        layer: args
            .fused
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
        mode: args.mode as i64,
        tokens: to_i64(NAME, u64::from(args.tokens))?,
        top: i64::from(args.top),
        hidden: i64::from(args.hidden),
        experts: i64::from(args.experts),
        max_tokens: i64::from(args.max_tokens),
        ranks: i64::from(args.ranks),
        dtype: abi::code(args.dtype)?,
        error: [0; MESSAGE],
    };
    compute::launch(
        module,
        LaunchGrid::linear(1)?,
        &mut [Arg::Native(&mut call)],
    )
}

/// `expert_exchange` over the `alltoall` transport.
struct Alltoall;

impl Kernel<ExpertExchange> for Alltoall {
    fn launch(&self, args: ExchangeArgs) -> Result<()> {
        check(&args)?;
        if args.mode == Mode::Fused || args.attention != 0 {
            return Err(Error::argument(
                ExpertExchange::NAME,
                "the alltoall exchange dispatches and combines over ranks that all hold experts",
            ));
        }
        launch(&compute::module(&ALLTOALL, &[])?, &args)
    }
}

/// `expert_exchange` over DeepEP's elastic dispatch and combine.
struct DeepEp;

impl Kernel<ExpertExchange> for DeepEp {
    fn launch(&self, args: ExchangeArgs) -> Result<()> {
        check(&args)?;
        // DeepEP dispatches and combines around each member's experts; its build holds the shape
        // to DeepEP's static assertions.
        if args.mode == Mode::Fused {
            return Err(Error::argument(
                ExpertExchange::NAME,
                "DeepEP dispatches and combines; a fused layer is another kernel's",
            ));
        }
        let module = compute::module(
            &DEEPEP,
            &[
                ("hidden", args.hidden.into()),
                ("top", args.top.into()),
                ("experts", args.experts.into()),
                ("max_tokens", args.max_tokens.into()),
                ("ranks", args.ranks.into()),
                ("attention", args.attention.into()),
                ("multiprocessors", args.multiprocessors.into()),
                ("exchange_multiprocessors", DEEPEP_MULTIPROCESSORS.into()),
                ("queue_pairs", QUEUE_PAIRS.into()),
            ],
        )?;
        launch(&module, &args)
    }
}

/// `expert_exchange` as FlashInfer's fused MegaMoE layer.
struct MegaMoe;

impl Kernel<ExpertExchange> for MegaMoe {
    fn launch(&self, args: ExchangeArgs) -> Result<()> {
        check(&args)?;
        // One launch runs the whole layer over ranks that all hold experts; its build holds the
        // static expert shape to the kernel's tiles.
        if args.mode != Mode::Fused || args.attention != 0 {
            return Err(Error::argument(
                ExpertExchange::NAME,
                format!(
                    "MegaMoE runs a fused layer over ranks that all hold experts, not a {:?} over \
                     {} attention ranks",
                    args.mode, args.attention
                ),
            ));
        }
        let module = compute::module(
            &MEGAMOE,
            &[
                ("hidden", args.hidden.into()),
                ("intermediate", args.intermediate.into()),
                ("top", args.top.into()),
                ("experts", args.experts.into()),
                ("max_tokens", args.max_tokens.into()),
                ("ranks", args.ranks.into()),
                ("multiprocessors", args.multiprocessors.into()),
            ],
        )?;
        launch(&module, &args)
    }
}

#[cfg(test)]
mod tests {
    use ops::moe::exchange::TransportShape;
    use platform::DevicePtr;

    use super::*;

    fn dispatch(ranks: u32) -> ExchangeArgs {
        let shape = TransportShape {
            ranks,
            rank: 0,
            experts: 8,
            hidden: 64,
            intermediate: 128,
            max_tokens: 16,
            top: 2,
            dtype: DType::BF16,
            device: 0,
            multiprocessors: 148,
            attention_ranks: 0,
        };
        let view =
            |dtype, dims: &[u64]| ops::Operand::new(DevicePtr::from_address(0x1000), dtype, dims);
        ExchangeArgs {
            tokens: 4,
            state: view(DType::BF16, &[4, 64]),
            ids: view(DType::U32, &[4, 2]),
            weights: view(DType::F32, &[4, 2]),
            out: view(DType::BF16, &[4, 64]),
            ..shape.args(Mode::Dispatch)
        }
    }

    /// A dispatch whose views meet its shape passes before any transport exists, as a profile run
    /// calls it; the transport is required only by a launch.
    #[test]
    fn a_dispatch_without_a_transport_passes_its_check() {
        check(&dispatch(2)).unwrap();

        // More rows than the transport holds are refused.
        let wide = ExchangeArgs {
            tokens: 32,
            ..dispatch(2)
        };
        assert!(
            check(&wide)
                .unwrap_err()
                .to_string()
                .contains("exceed the transport's 16")
        );
    }

    #[test]
    fn only_a_fused_launch_states_a_layer() {
        let fused = ExchangeArgs {
            mode: Mode::Fused,
            ..dispatch(2)
        };
        let refused = check(&fused).unwrap_err().to_string();
        assert!(
            refused.contains("a fused launch states its layer's operands"),
            "{refused}"
        );
    }
}
