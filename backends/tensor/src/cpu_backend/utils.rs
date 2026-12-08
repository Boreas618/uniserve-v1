//! Helper traits and safe strided iteration maps for CPU kernels.

use crate::layout::StridedBlocks;
use crate::nditer::NdIter;
use crate::{Layout, Result, WithDType};

pub(crate) trait Map1 {
    fn f<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Result<Vec<T>>;
}

pub(crate) trait Map2 {
    const OP: &'static str;
    fn f<T: WithDType>(&self, v1: &[T], l1: &Layout, v2: &[T], l2: &Layout) -> Result<Vec<T>>;
}

pub(crate) trait Map2U8 {
    const OP: &'static str;
    fn f<T: WithDType>(&self, v1: &[T], l1: &Layout, v2: &[T], l2: &Layout) -> Result<Vec<u8>>;
}

pub(crate) fn binary_map<T: Copy, U: Copy, F: FnMut(T, T) -> U>(
    lhs_l: &Layout,
    rhs_l: &Layout,
    lhs: &[T],
    rhs: &[T],
    mut f: F,
) -> Vec<U> {
    let el_count = lhs_l.shape().elem_count();
    let mut result: Vec<U> = Vec::with_capacity(el_count);

    let nd_iter = NdIter::new([lhs_l, rhs_l]);
    let inner_size = nd_iter.inner_size;
    let [inner_ls, inner_rs] = nd_iter.inner_strides;

    for [lhs_off, rhs_off] in nd_iter {
        for i in 0..inner_size {
            result.push(f(lhs[lhs_off + i * inner_ls], rhs[rhs_off + i * inner_rs]));
        }
    }

    result
}

pub(crate) fn binary_map_vec<
    T: Copy + num_traits::Zero,
    F: FnMut(T, T) -> T,
    FV: FnMut(&[T], &[T], &mut [T]),
    FSV: FnMut(T, &[T], &mut [T]),
>(
    lhs_l: &Layout,
    rhs_l: &Layout,
    lhs: &[T],
    rhs: &[T],
    mut f: F,
    mut f_vec: FV,
    mut f_scalar_vec: FSV,
) -> Vec<T> {
    let el_count = lhs_l.shape().elem_count();
    let mut ys: Vec<T> = vec![T::zero(); el_count];

    let nd_iter = NdIter::new([lhs_l, rhs_l]);
    let inner_size = nd_iter.inner_size;
    let [inner_ls, inner_rs] = nd_iter.inner_strides;

    let mut dst_off = 0usize;

    for [lhs_off, rhs_off] in nd_iter {
        let dst = &mut ys[dst_off..dst_off + inner_size];
        match (inner_ls, inner_rs) {
            (1, 1) => f_vec(
                &lhs[lhs_off..lhs_off + inner_size],
                &rhs[rhs_off..rhs_off + inner_size],
                dst,
            ),
            (1, 0) => f_scalar_vec(rhs[rhs_off], &lhs[lhs_off..lhs_off + inner_size], dst),
            (0, 1) => {
                let l = lhs[lhs_off];
                for (d, &r) in dst.iter_mut().zip(&rhs[rhs_off..rhs_off + inner_size]) {
                    *d = f(l, r);
                }
            }
            _ => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = f(lhs[lhs_off + i * inner_ls], rhs[rhs_off + i * inner_rs]);
                }
            }
        }
        dst_off += inner_size;
    }

    ys
}

pub(crate) fn unary_map<T: Copy, U: Copy, F: FnMut(T) -> U>(
    vs: &[T],
    layout: &Layout,
    mut f: F,
) -> Vec<U> {
    match layout.strided_blocks() {
        StridedBlocks::SingleBlock { start_offset, len } => vs[start_offset..start_offset + len]
            .iter()
            .map(|&v| f(v))
            .collect(),
        StridedBlocks::UniformBlocks {
            start_offset,
            block_len,
            count,
            src_stride,
        } => {
            let mut result = Vec::with_capacity(count * block_len);
            if block_len == 1 {
                for i in 0..count {
                    result.push(f(vs[start_offset + i * src_stride]));
                }
            } else {
                for i in 0..count {
                    let src_start = start_offset + i * src_stride;
                    for &v in &vs[src_start..src_start + block_len] {
                        result.push(f(v));
                    }
                }
            }
            result
        }
        StridedBlocks::MultipleBlocks {
            block_start_index,
            block_len,
        } => {
            let mut result = Vec::with_capacity(layout.shape().elem_count());
            if block_len == 1 {
                for index in block_start_index {
                    result.push(f(vs[index]));
                }
            } else {
                for index in block_start_index {
                    for &v in &vs[index..index + block_len] {
                        result.push(f(v));
                    }
                }
            }
            result
        }
    }
}

pub(crate) fn unary_map_vec<
    T: Copy,
    U: Copy + num_traits::Zero,
    F: FnMut(T) -> U,
    FV: FnMut(&[T], &mut [U]),
>(
    vs: &[T],
    layout: &Layout,
    mut f: F,
    mut f_vec: FV,
) -> Vec<U> {
    match layout.strided_blocks() {
        StridedBlocks::SingleBlock { start_offset, len } => {
            let mut ys = vec![U::zero(); len];
            f_vec(&vs[start_offset..start_offset + len], &mut ys);
            ys
        }
        StridedBlocks::UniformBlocks {
            start_offset,
            block_len,
            count,
            src_stride,
        } => {
            let el_count = count * block_len;
            if block_len == 1 {
                let mut result = Vec::with_capacity(count);
                for i in 0..count {
                    result.push(f(vs[start_offset + i * src_stride]));
                }
                result
            } else {
                let mut ys = vec![U::zero(); el_count];
                for (i, dst) in ys.chunks_exact_mut(block_len).enumerate() {
                    let src_start = start_offset + i * src_stride;
                    f_vec(&vs[src_start..src_start + block_len], dst);
                }
                ys
            }
        }
        StridedBlocks::MultipleBlocks {
            block_start_index,
            block_len,
        } => {
            let el_count = layout.shape().elem_count();
            if block_len == 1 {
                let mut result = Vec::with_capacity(el_count);
                for index in block_start_index {
                    result.push(f(vs[index]));
                }
                result
            } else {
                let mut ys = vec![U::zero(); el_count];
                for (src_index, dst) in block_start_index.zip(ys.chunks_exact_mut(block_len)) {
                    f_vec(&vs[src_index..src_index + block_len], dst);
                }
                ys
            }
        }
    }
}
