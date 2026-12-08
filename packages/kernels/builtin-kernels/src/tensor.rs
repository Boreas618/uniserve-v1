//! The product of the layer library's tensors (`layers::ops::Matmul`): every other tensor
//! operation is a primitive call (`layers::ops::TensorExt`, `crate::primitives`).

use hlse::kernel::Kernel;
use hlse::tensor::Tensor;
use hlse::{Error, Result, register};
use layers::ops::{Matmul, MatmulArgs};

use crate::gemm::{launch_batched_gemm, launch_gemm};

struct BuiltinMatmul;
impl Kernel<Matmul> for BuiltinMatmul {
    fn launch(&self, a: MatmulArgs<'_>) -> Result<()> {
        let lhs_shape = a.lhs.shape();
        let rhs_shape = a.rhs.shape();
        if lhs_shape.len() < 2 || rhs_shape.len() < 2 {
            return Err(Error::new(format!(
                "matmul expects rank >= 2 operands, got {lhs_shape:?} and {rhs_shape:?}"
            )));
        }

        let m = lhs_shape[lhs_shape.len() - 2];
        let k = lhs_shape[lhs_shape.len() - 1];
        let rhs_k = rhs_shape[rhs_shape.len() - 2];
        let n = rhs_shape[rhs_shape.len() - 1];
        if k != rhs_k {
            return Err(Error::new(format!(
                "matmul inner dimension mismatch: lhs {lhs_shape:?} (k={k}) and rhs {rhs_shape:?} (k={rhs_k})"
            )));
        }

        let lhs_batch_dims = &lhs_shape[..lhs_shape.len() - 2];
        let rhs_batch_dims = &rhs_shape[..rhs_shape.len() - 2];
        let batch: usize = lhs_batch_dims.iter().product();
        let rhs_batch: usize = rhs_batch_dims.iter().product();
        let batch_compatible = rhs_batch == 1
            || (batch == rhs_batch
                && lhs_batch_dims
                    .iter()
                    .copied()
                    .filter(|&d| d != 1)
                    .eq(rhs_batch_dims.iter().copied().filter(|&d| d != 1)));
        if !batch_compatible {
            return Err(Error::new(format!(
                "matmul incompatible batch dimensions: lhs {lhs_shape:?} (batch={batch}) and rhs {rhs_shape:?} (batch={rhs_batch})"
            )));
        }

        let mut out_shape = lhs_batch_dims.to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let mut out = Tensor::temporary(&out_shape, a.lhs.dtype());
        if batch == 0 || m == 0 || n == 0 || k == 0 {
            *a.out = out;
            return Ok(());
        }

        if lhs_shape.len() == 2 && rhs_shape.len() == 2 {
            launch_gemm(a.lhs, a.rhs, None, None, &mut out, true, 1.0)?;
        } else if batch == 1 {
            let lhs_2d = a.lhs.reshape(&[m, k])?;
            let rhs_2d = a.rhs.reshape(&[k, n])?;
            let mut out_2d = out.reshape(&[m, n])?;
            launch_gemm(&lhs_2d, &rhs_2d, None, None, &mut out_2d, true, 1.0)?;
        } else {
            let lhs_flat = a.lhs.reshape(&[batch, m, k])?;
            let rhs_flat = a.rhs.reshape(&[rhs_batch, k, n])?;
            let mut out_flat = out.reshape(&[batch, m, n])?;
            let lhs_batch_stride = lhs_flat.strides()[0];
            let rhs_batch_stride = if rhs_batch == 1 {
                0
            } else {
                rhs_flat.strides()[0]
            };
            let out_batch_stride = out_flat.strides()[0];
            launch_batched_gemm(
                &lhs_flat,
                &rhs_flat,
                &mut out_flat,
                (batch, m, n, k),
                (lhs_batch_stride, rhs_batch_stride, out_batch_stride),
                true,
                1.0,
            )?;
        }
        *a.out = out;
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<Matmul>("", BuiltinMatmul);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::rc::Rc;

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};
    use hlse::tensor::{DType, Tensor};

    use super::*;
    use crate::triton::contiguous_strides;

    struct MockGemm {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, Vec<u64>, DType)>,
        launches: Rc<RefCell<Vec<Vec<Argument>>>>,
    }

    impl MockGemm {
        fn new() -> (Self, Rc<RefCell<Vec<Vec<Argument>>>>) {
            let launches = Rc::new(RefCell::new(Vec::new()));
            let mock = Self {
                next_handle: 10,
                tensors: BTreeMap::new(),
                launches: Rc::clone(&launches),
            };
            (mock, launches)
        }

        fn insert(&mut self, shape: &[usize], dtype: DType) -> Tensor {
            let id = self.next_handle;
            self.next_handle += 1;
            let strides: Vec<u64> = contiguous_strides(shape)
                .into_iter()
                .map(|s| s as u64)
                .collect();
            let shape_u64: Vec<u64> = shape.iter().map(|&d| d as u64).collect();
            self.tensors.insert(id, (shape_u64, strides, dtype));
            Tensor::from_handle_raw(id)
        }
    }

    impl Dispatcher for MockGemm {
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
                    Some("reshape") => {
                        let new_shape: Vec<u64> = abi::decode(input)?;
                        let (old_shape, _, dtype) = &self.tensors[&handle];
                        let old_n: u64 = old_shape.iter().product();
                        let new_n: u64 = new_shape.iter().product();
                        if old_n != new_n {
                            return Err(Error::new("reshape element count mismatch"));
                        }
                        let usize_shape: Vec<usize> =
                            new_shape.iter().map(|&d| d as usize).collect();
                        let strides: Vec<u64> = contiguous_strides(&usize_shape)
                            .into_iter()
                            .map(|s| s as u64)
                            .collect();
                        let id = self.next_handle;
                        self.next_handle += 1;
                        self.tensors.insert(id, (new_shape, strides, *dtype));
                        output(&id)
                    }
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let usize_shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
                        let strides: Vec<u64> = contiguous_strides(&usize_shape)
                            .into_iter()
                            .map(|s| s as u64)
                            .collect();
                        let id = self.next_handle;
                        self.next_handle += 1;
                        self.tensors.insert(id, (shape, strides, dtype));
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
    fn matmul_4d_dispatches_single_strided_batched_gemm() {
        let (mut mock, launches) = MockGemm::new();
        let lhs = mock.insert(&[2, 3, 4, 8], DType::Bf16);
        let rhs = mock.insert(&[2, 3, 8, 5], DType::Bf16);
        let mut out = Tensor::unbound();
        test_objects::scope(Box::new(mock), || {
            BuiltinMatmul
                .launch(MatmulArgs {
                    lhs: &lhs,
                    rhs: &rhs,
                    out: &mut out,
                })
                .expect("4D matmul succeeds");
            assert_eq!(out.shape(), vec![2, 3, 4, 5]);
        });
        let launches = launches.borrow();
        assert_eq!(launches.len(), 1);
        let args = &launches[0];
        // m=4, n=5, k=8, batch=6, lhs_bstride=32, rhs_bstride=40, out_bstride=20.
        assert_eq!(args[7], Argument::Integer(4));
        assert_eq!(args[8], Argument::Integer(5));
        assert_eq!(args[9], Argument::Integer(8));
        assert_eq!(args[14], Argument::Integer(6));
        assert_eq!(args[15], Argument::Integer(32));
        assert_eq!(args[16], Argument::Integer(40));
        assert_eq!(args[17], Argument::Integer(20));
    }

    #[test]
    fn matmul_4d_broadcast_rhs_uses_zero_weight_batch_stride() {
        let (mut mock, launches) = MockGemm::new();
        let lhs = mock.insert(&[2, 3, 4, 8], DType::Bf16);
        let rhs = mock.insert(&[8, 5], DType::Bf16);
        let mut out = Tensor::unbound();
        test_objects::scope(Box::new(mock), || {
            BuiltinMatmul
                .launch(MatmulArgs {
                    lhs: &lhs,
                    rhs: &rhs,
                    out: &mut out,
                })
                .expect("4D broadcast matmul succeeds");
            assert_eq!(out.shape(), vec![2, 3, 4, 5]);
        });
        let launches = launches.borrow();
        assert_eq!(launches.len(), 1);
        let args = &launches[0];
        assert_eq!(args[14], Argument::Integer(6));
        assert_eq!(args[15], Argument::Integer(32));
        assert_eq!(args[16], Argument::Integer(0));
        assert_eq!(args[17], Argument::Integer(20));
    }

    #[test]
    fn matmul_rejects_inner_dim_and_batch_mismatches() {
        let (mut mock, _) = MockGemm::new();
        let lhs = mock.insert(&[2, 3, 4, 8], DType::Bf16);
        let bad_k = mock.insert(&[2, 3, 7, 5], DType::Bf16);
        let bad_batch = mock.insert(&[3, 2, 8, 5], DType::Bf16);
        let bad_count = mock.insert(&[2, 4, 8, 5], DType::Bf16);
        test_objects::scope(Box::new(mock), || {
            let mut out = Tensor::unbound();
            let err = BuiltinMatmul
                .launch(MatmulArgs {
                    lhs: &lhs,
                    rhs: &bad_k,
                    out: &mut out,
                })
                .unwrap_err();
            assert!(err.to_string().contains("inner dimension mismatch"));

            let err = BuiltinMatmul
                .launch(MatmulArgs {
                    lhs: &lhs,
                    rhs: &bad_batch,
                    out: &mut out,
                })
                .unwrap_err();
            assert!(err.to_string().contains("incompatible batch dimensions"));

            let err = BuiltinMatmul
                .launch(MatmulArgs {
                    lhs: &lhs,
                    rhs: &bad_count,
                    out: &mut out,
                })
                .unwrap_err();
            assert!(err.to_string().contains("incompatible batch dimensions"));
        });
    }
}
