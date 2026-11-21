//! The product of the layer library's tensors (`layers::ops::Matmul`): every other tensor
//! operation is a primitive call (`layers::ops::TensorExt`, `crate::primitives`).

use layers::ops::{Matmul, MatmulArgs};
use uniserve::kernel::Kernel;
use uniserve::tensor::Tensor;
use uniserve::{Error, Result, register};

use crate::triton::launch_gemm;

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
        let n = rhs_shape[rhs_shape.len() - 1];
        let mut out_shape = lhs_shape[..lhs_shape.len() - 2].to_vec();
        out_shape.push(m);
        out_shape.push(n);
        let mut out = Tensor::temporary(&out_shape, a.lhs.dtype());
        if lhs_shape.len() == 2 && rhs_shape.len() == 2 && k == rhs_shape[0] {
            launch_gemm(a.lhs, a.rhs, None, None, &mut out, true, 1.0)?;
        } else {
            let batch: usize = lhs_shape[..lhs_shape.len() - 2].iter().product();
            let lhs_flat = a.lhs.reshape(&[batch, m, k])?;
            let rhs_flat = a.rhs.reshape(&[batch.min(rhs_shape[0]), k, n])?;
            let out_flat = out.reshape(&[batch, m, n])?;
            for b in 0..batch {
                let l = lhs_flat.narrow(0, b, 1)?.reshape(&[m, k])?;
                let r_idx = if rhs_flat.len() == 1 { 0 } else { b };
                let r = rhs_flat.narrow(0, r_idx, 1)?.reshape(&[k, n])?;
                let mut o = out_flat.narrow(0, b, 1)?.reshape(&[m, n])?;
                launch_gemm(&l, &r, None, None, &mut o, true, 1.0)?;
            }
        }
        *a.out = out;
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<Matmul>("", BuiltinMatmul);
}
