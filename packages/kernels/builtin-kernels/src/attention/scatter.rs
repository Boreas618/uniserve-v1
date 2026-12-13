//! Fused attention output post-processing kernels (`fused_attention.cu`): BF16 verification
//! un-staging (out-of-place and in-place) and `gated_scatter` (`attended * sigmoid(gate)`).

use hlse::compute::{self, Arg, Grid, Value};
use hlse::context;
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};
use layers::ops::{ActAndMulArgs, DEFAULT_SPAN, GatedScatter, GatedScatterArgs, KEYS, activation};

use crate::triton::{contiguous_strides, copy};

use super::paged::stage;
use super::{
    AttentionTactic, FUSED_ATTENTION, Phase, fast_div_u31, heads_of, stated, trtllm_matches, word,
};

/// Fast SM90+ BF16 out-of-place verification un-staging (`hlse_unstage[_w4]_bf16`), returning
/// `Ok(true)` when handled and `Ok(false)` when the caller should fall back to `stage.py`.
pub(super) fn try_launch_unstage_bf16(
    source: &Tensor,
    target: &mut Tensor,
    queries: &Tensor,
    (slots, span, width): (usize, usize, usize),
) -> Result<bool> {
    if source.dtype() != DType::Bf16
        || target.dtype() != DType::Bf16
        || span <= 1
        || source.strides().last() != Some(&1)
        || target.strides().last() != Some(&1)
        || !crate::triton::capability_at_least(9, 0)
    {
        return Ok(false);
    }
    let (kernel_name, grid) = if slots >= 128 && width >= 1024 {
        (
            "hlse_unstage_w4_bf16",
            Grid::new([slots, width.div_ceil(1024), 1]),
        )
    } else {
        (
            "hlse_unstage_bf16",
            Grid::new([slots, width.div_ceil(256), 1]),
        )
    };
    let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
    let (source_stride, target_stride) = (source.strides()[0], target.strides()[0]);
    let (span_mul, span_shift) = fast_div_u31(span);
    compute::launch(
        &module,
        grid,
        &mut [
            Arg::Read(source),
            Arg::Read(queries),
            Arg::Write(target),
            Arg::from(source_stride),
            Arg::from(target_stride),
            Arg::from(word("stage", "width", width)?),
            Arg::from(word("stage", "span", span)?),
            Arg::from(span_mul),
            Arg::from(span_shift),
        ],
    )?;
    Ok(true)
}

/// In-place BF16 verification un-staging (`hlse_unstage_inplace_bf16`) for `staged_attention`.
pub(super) fn launch_unstage_inplace_bf16(
    operator: &str,
    out: &mut Tensor,
    queries: &Tensor,
    (rows, span, width): (usize, usize, usize),
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let module = compute::module(
        FUSED_ATTENTION,
        &[("KERNEL", Value::Text("hlse_unstage_inplace_bf16"))],
    )?;
    let row_stride = out.strides()[0];
    compute::launch(
        &module,
        Grid::new([rows, width.div_ceil(1024), 1]),
        &mut [
            Arg::Write(out),
            Arg::Read(queries),
            Arg::from(row_stride),
            Arg::from(word(operator, "width", width)?),
            Arg::from(word(operator, "span", span)?),
        ],
    )
}

/// Fuses verification output un-staging with sigmoid head gating (`attended * sigmoid(gate)`).
pub(super) struct BuiltinGatedScatter {
    pub(super) tactic: AttentionTactic,
}

impl Kernel<GatedScatter> for BuiltinGatedScatter {
    fn launch(&self, a: GatedScatterArgs<'_>) -> Result<()> {
        const NAME: &str = "gated_scatter";

        let (tokens, q_heads, head_dim) = heads_of(NAME, "attended", a.attended)?;
        let width = q_heads * head_dim;
        let out_dtype = a.attended.dtype();
        if a.gate.shape() != [tokens, width] || a.gate.strides().last() != Some(&1) {
            return Err(Error::new(format!(
                "{NAME}: gate {:?} strides {:?}, [{tokens}, {width}] unit-last expected",
                a.gate.shape(),
                a.gate.strides()
            )));
        }
        if a.out.is_bound() && (a.out.shape() != [tokens, width] || a.out.dtype() != out_dtype) {
            return Err(Error::new(format!(
                "{NAME}: out is {:?} of {:?}, [{tokens}, {width}] {out_dtype:?} expected",
                a.out.shape(),
                a.out.dtype()
            )));
        }
        if tokens == 0 {
            if !a.out.is_bound() {
                *a.out = Tensor::temporary(&[0, width], out_dtype);
            }
            return Ok(());
        }

        let keys = context::pages(a.present, a.layer, KEYS)?;
        let effective_span = if a.span == DEFAULT_SPAN {
            keys.span
        } else {
            a.span
        };
        let queries_col = stated(a.queries, &keys.queries);
        let capability = crate::triton::capability_major();
        let stage_span = if effective_span > 1
            && self.tactic == AttentionTactic::Trtllm
            && trtllm_matches(
                capability,
                (out_dtype, keys.blocks.dtype(), out_dtype),
                head_dim,
                keys.page,
                Phase::Decode,
            ) {
            effective_span
        } else {
            0
        };

        let attended_contig =
            a.attended.strides() == contiguous_strides(&[tokens, q_heads, head_dim]);
        if capability.is_some_and(|major| major >= 9)
            && out_dtype == DType::Bf16
            && a.gate.dtype() == DType::Bf16
            && attended_contig
        {
            let mut allocated =
                (!a.out.is_bound()).then(|| Tensor::temporary(&[tokens, width], DType::Bf16));
            let out = allocated.as_mut().unwrap_or(&mut *a.out);
            let (kernel_name, grid) = if tokens >= 128 && width >= 1024 {
                (
                    "hlse_gated_scatter_w4_bf16",
                    Grid::new([tokens, width.div_ceil(1024), 1]),
                )
            } else {
                (
                    "hlse_gated_scatter_bf16",
                    Grid::new([tokens, width.div_ceil(256), 1]),
                )
            };
            let module = compute::module(FUSED_ATTENTION, &[("KERNEL", Value::Text(kernel_name))])?;
            let gate_stride = a.gate.strides()[0];
            let (span_mul, span_shift) = fast_div_u31(stage_span);
            compute::launch(
                &module,
                grid,
                &mut [
                    Arg::Read(a.attended),
                    Arg::Read(a.gate),
                    Arg::Read(queries_col),
                    Arg::Write(out),
                    Arg::from(gate_stride),
                    Arg::from(word(NAME, "width", width)?),
                    Arg::from(word(NAME, "span", stage_span)?),
                    Arg::from(span_mul),
                    Arg::from(span_shift),
                ],
            )?;
            if let Some(tmp) = allocated {
                *a.out = tmp;
            }
            return Ok(());
        }

        // Exact fallback for non-BF16 or strided inputs.
        let unstaged;
        let flat = if stage_span > 1 {
            let mut tmp = Tensor::temporary(&[tokens, q_heads, head_dim], out_dtype);
            stage(
                a.attended,
                &mut tmp,
                queries_col,
                (stage_span, width),
                false,
            )?;
            unstaged = tmp;
            unstaged.reshape(&[tokens, width])?
        } else {
            a.attended.reshape(&[tokens, width])?
        };
        let mut gated_tmp = Tensor::unbound();
        crate::core::BuiltinActAndMul.launch(ActAndMulArgs {
            gate: a.gate,
            value: &flat,
            activation: activation::SIGMOID,
            stepwise: 0,
            out: &mut gated_tmp,
        })?;
        if a.out.is_bound() {
            copy(&gated_tmp, a.out)
        } else {
            *a.out = gated_tmp;
            Ok(())
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::compute::Properties;
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};
    use hlse::tensor::{DType, Tensor};

    use super::*;

    struct MockScatter {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, Vec<u64>, DType)>,
        pages_handles: Vec<u32>,
        pages_numbers: Vec<u64>,
        launches: Rc<RefCell<Vec<Vec<Argument>>>>,
    }

    impl MockScatter {
        fn new(
            cache_dtype: DType,
            page: usize,
            span: usize,
        ) -> (Self, Rc<RefCell<Vec<Vec<Argument>>>>) {
            let launches = Rc::new(RefCell::new(Vec::new()));
            let mut mock = Self {
                next_handle: 10,
                tensors: BTreeMap::new(),
                pages_handles: Vec::new(),
                pages_numbers: vec![page as u64, span as u64],
                launches: Rc::clone(&launches),
            };
            let blocks = mock.insert_raw(&[4, page, 2, 128], cache_dtype);
            let scales = mock.insert_raw(&[4], DType::F32);
            let written = mock.insert_raw(&[4], DType::U8);
            let tables = mock.insert_raw(&[2, 2], DType::U32);
            let writable = mock.insert_raw(&[2, 2], DType::U32);
            let lengths = mock.insert_raw(&[2], DType::U32);
            let offsets = mock.insert_raw(&[3], DType::U32);
            let queries = mock.insert_raw(&[2], DType::U32);
            let slots = mock.insert_raw(&[8], DType::I64);
            let entries = 0;
            mock.pages_handles = vec![
                blocks, scales, written, tables, lengths, offsets, queries, slots, writable,
                entries,
            ];
            (mock, launches)
        }

        fn insert_raw(&mut self, shape: &[usize], dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            let strides: Vec<u64> = contiguous_strides(shape)
                .into_iter()
                .map(|s| s as u64)
                .collect();
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            self.tensors.insert(id, (shape_u64, strides, dtype));
            id
        }

        fn insert(&mut self, shape: &[usize], dtype: DType) -> Tensor {
            Tensor::from_handle_raw(self.insert_raw(shape, dtype))
        }
    }

    impl Dispatcher for MockScatter {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            let idx = method as usize;
            match interface {
                "Tensor" => match <dyn TensorApi as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.tensors[&handle].0),
                    Some("strides") => output(&self.tensors[&handle].1),
                    Some("dtype") => output(&abi::dtype_code(self.tensors[&handle].2)),
                    Some("context_pages") => {
                        output(&(self.pages_handles.clone(), self.pages_numbers.clone()))
                    }
                    Some("reshape") => {
                        let new_shape: Vec<u64> = abi::decode(input)?;
                        let dtype = self.tensors[&handle].2;
                        let usize_shape: Vec<usize> =
                            new_shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        output(&id)
                    }
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("properties") => output(&Properties {
                        capability: (10, 0),
                        multiprocessors: 148,
                        memory_bandwidth: 0,
                        bf16_throughput: None,
                        nvfp4_throughput: None,
                    }),
                    Some("tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                        let id = self.insert_raw(&usize_shape, dtype);
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (_grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches.borrow_mut().push(args);
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(1),
                other => Err(Error::new(format!("unexpected startup {other}"))),
            }
        }
    }

    #[test]
    fn gated_scatter_binds_output_tensor_for_each_attention_tactic() {
        let mut recorded_launches = Vec::new();
        for tactic in [AttentionTactic::Triton, AttentionTactic::Trtllm] {
            let (mut mock, launches) = MockScatter::new(DType::Bf16, 64, 4);
            let attended = mock.insert(&[8, 4, 128], DType::Bf16);
            let gate = mock.insert(&[8, 512], DType::Bf16);
            let past = mock.insert(&[1], DType::U8);
            let mut present = mock.insert(&[1], DType::U8);
            let unbound = Tensor::unbound();
            let mut out = Tensor::unbound();
            test_objects::scope(Box::new(mock), || {
                BuiltinGatedScatter { tactic }
                    .launch(GatedScatterArgs {
                        attended: &attended,
                        gate: &gate,
                        past: &past,
                        present: &mut present,
                        layer: 0,
                        queries: &unbound,
                        span: DEFAULT_SPAN,
                        out: &mut out,
                    })
                    .expect("gated_scatter launch succeeds");
                assert!(out.is_bound());
                assert_eq!(out.shape(), vec![8, 512]);
                assert_eq!(out.dtype(), DType::Bf16);
            });
            let launches = launches.borrow();
            assert_eq!(launches.len(), 1);
            recorded_launches.push(launches[0].clone());
        }
        // Trtllm staging and Triton linear paths must produce distinct launch configurations on a
        // multi-token verification span (`span = 4`), without coupling the test to kernel ABI
        // argument positions.
        assert_ne!(recorded_launches[0], recorded_launches[1]);
    }

    #[test]
    fn gated_scatter_fallback_binds_unbound_out_and_validates_bound_out() {
        let (mut mock, _) = MockScatter::new(DType::F32, 64, 4);
        let attended = mock.insert(&[8, 4, 128], DType::F32);
        let gate = mock.insert(&[8, 512], DType::F32);
        let past = mock.insert(&[1], DType::U8);
        let mut present = mock.insert(&[1], DType::U8);
        let bad_out = mock.insert(&[8, 256], DType::F32);
        let unbound = Tensor::unbound();
        let mut out = Tensor::unbound();
        test_objects::scope(Box::new(mock), || {
            BuiltinGatedScatter {
                tactic: AttentionTactic::Triton,
            }
            .launch(GatedScatterArgs {
                attended: &attended,
                gate: &gate,
                past: &past,
                present: &mut present,
                layer: 0,
                queries: &unbound,
                span: DEFAULT_SPAN,
                out: &mut out,
            })
            .expect("fallback binds unbound out");
            assert!(out.is_bound());
            assert_eq!(out.shape(), vec![8, 512]);

            let mut mismatched = bad_out;
            let err = BuiltinGatedScatter {
                tactic: AttentionTactic::Triton,
            }
            .launch(GatedScatterArgs {
                attended: &attended,
                gate: &gate,
                past: &past,
                present: &mut present,
                layer: 0,
                queries: &unbound,
                span: DEFAULT_SPAN,
                out: &mut mismatched,
            })
            .unwrap_err();
            assert!(err.to_string().contains("out is"));
        });
    }
}
