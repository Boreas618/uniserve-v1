//! Safe elementwise, reduction, indexing, pooling, convolution, and matrix multiplication kernels
//! on host slices.

use super::utils::{Map1, Map2, Map2U8, binary_map, unary_map};
use crate::error::MatMulUnexpectedStriding;
use crate::layout::{StridedBlocks, dims3};
use crate::nditer::NdIter;
use crate::op::CmpOp;
use crate::{DType, Error, IntDType, Layout, Result, Shape, WithDType};

/// Returns `(start, end)` bounding all elements addressed by `layout`, along with a rebased
/// layout starting at offset `0`. Used to avoid widening elements outside a narrowed view.
fn viewed_span(layout: &Layout) -> (usize, usize, Layout) {
    if layout.shape().elem_count() == 0 {
        let rebased = Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0);
        return (0, 0, rebased);
    }
    let start = layout.start_offset();
    let max_delta: usize = layout
        .dims()
        .iter()
        .zip(layout.stride().iter())
        .map(|(&d, &s)| (d - 1) * s)
        .sum();
    let rebased = Layout::new(layout.shape().clone(), layout.stride().to_vec(), 0);
    (start, start + max_delta + 1, rebased)
}

/// Safe dot product of two equal-length slices, accumulating F16/BF16 in F32.
fn dot_slice<T: WithDType>(lhs: &[T], rhs: &[T]) -> T {
    if let (Some(a), Some(b)) = (T::widen_f32(lhs), T::widen_f32(rhs)) {
        let sum: f32 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
        return T::from_f64(f64::from(sum));
    }
    let mut sum = T::zero();
    for (&x, &y) in lhs.iter().zip(rhs) {
        sum += x * y;
    }
    sum
}

pub(super) struct Cmp(pub(super) CmpOp);
impl Map2U8 for Cmp {
    const OP: &'static str = "cmp";
    #[inline(always)]
    fn f<T: WithDType>(
        &self,
        lhs: &[T],
        lhs_l: &Layout,
        rhs: &[T],
        rhs_l: &Layout,
    ) -> Result<Vec<u8>> {
        let dst = match self.0 {
            CmpOp::Eq => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x == y)),
            CmpOp::Ne => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x != y)),
            CmpOp::Lt => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x < y)),
            CmpOp::Le => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x <= y)),
            CmpOp::Gt => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x > y)),
            CmpOp::Ge => binary_map(lhs_l, rhs_l, lhs, rhs, |x, y| u8::from(x >= y)),
        };
        Ok(dst)
    }
}

pub(super) struct WCond<'a, T: IntDType>(pub(super) &'a [T], pub(super) &'a Layout);

#[inline(always)]
fn where_impl<I, T, P, R, G>(
    nd_iter: NdIter<3>,
    ys_to_set: &mut [T],
    (pred, pred_fn): (&[I], P),
    (t, t_fn): (&[T], R),
    (f, f_fn): (&[T], G),
) where
    I: IntDType,
    T: Copy,
    P: Fn(usize, usize, usize) -> usize,
    R: Fn(usize, usize, usize) -> usize,
    G: Fn(usize, usize, usize) -> usize,
{
    let inner_size = nd_iter.inner_size;
    let [inner_ps, inner_ts, inner_fs] = nd_iter.inner_strides;
    let mut dst_off = 0usize;
    for [p_off, t_off, f_off] in nd_iter {
        for i in 0..inner_size {
            let ep = pred[pred_fn(p_off, i, inner_ps)];
            let et = t[t_fn(t_off, i, inner_ts)];
            let ef = f[f_fn(f_off, i, inner_fs)];
            ys_to_set[dst_off + i] = if ep.is_true() { et } else { ef };
        }
        dst_off += inner_size;
    }
}

impl<I: IntDType> Map2 for WCond<'_, I> {
    const OP: &'static str = "where";
    #[inline(always)]
    fn f<T: WithDType>(&self, t: &[T], t_l: &Layout, f: &[T], f_l: &Layout) -> Result<Vec<T>> {
        let vs = match (
            self.1.contiguous_offsets(),
            t_l.contiguous_offsets(),
            f_l.contiguous_offsets(),
        ) {
            (Some((o1, o2)), Some((o_t1, o_t2)), Some((o_f1, o_f2))) => {
                let pred = &self.0[o1..o2];
                let t = &t[o_t1..o_t2];
                let f = &f[o_f1..o_f2];
                pred.iter()
                    .zip(t.iter().zip(f.iter()))
                    .map(|(p, (&t, &f))| if p.is_true() { t } else { f })
                    .collect::<Vec<_>>()
            }
            _ => {
                let el_count = self.1.shape().elem_count();
                let mut ys = vec![T::zero(); el_count];

                let nd_iter = NdIter::new([self.1, t_l, f_l]);
                let [inner_ps, inner_ts, inner_fs] = nd_iter.inner_strides;

                let offset = |off, i, _| off + i;
                let boffset = |off, _, _| off;

                match (inner_ps, inner_ts, inner_fs) {
                    (1, 1, 1) => {
                        where_impl(nd_iter, &mut ys, (self.0, offset), (t, offset), (f, offset))
                    }
                    (1, 1, 0) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, offset),
                        (t, offset),
                        (f, boffset),
                    ),
                    (1, 0, 1) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, offset),
                        (t, boffset),
                        (f, offset),
                    ),
                    (1, 0, 0) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, offset),
                        (t, boffset),
                        (f, boffset),
                    ),
                    (0, 1, 1) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, boffset),
                        (t, offset),
                        (f, offset),
                    ),
                    (0, 1, 0) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, boffset),
                        (t, offset),
                        (f, boffset),
                    ),
                    (0, 0, 1) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, boffset),
                        (t, boffset),
                        (f, offset),
                    ),
                    (0, 0, 0) => where_impl(
                        nd_iter,
                        &mut ys,
                        (self.0, boffset),
                        (t, boffset),
                        (f, boffset),
                    ),
                    _ => {
                        let strided = |off, i, inner| off + i * inner;
                        where_impl(
                            nd_iter,
                            &mut ys,
                            (self.0, strided),
                            (t, strided),
                            (f, strided),
                        );
                    }
                }
                ys
            }
        };
        Ok(vs)
    }
}

pub(super) struct ReduceIndex {
    pub(super) reduce_dim_index: usize,
    pub(super) use_min: bool,
    pub(super) return_index: bool,
}

impl ReduceIndex {
    // The value gets replaced if f(s[current_acc], s[i]) returns true.
    #[inline(always)]
    fn fold_impl<T, U, F, G>(&self, src: &[T], src_l: &Layout, f: F, g: G) -> Result<Vec<U>>
    where
        T: Copy,
        U: Copy,
        F: Fn(T, T) -> bool,
        G: Fn(T, usize) -> U,
    {
        let reduce_dim_size = src_l.dims()[self.reduce_dim_index];
        let reduce_dim_stride = src_l.stride()[self.reduce_dim_index];
        let dst_len = src_l.shape().elem_count() / reduce_dim_size;
        let mut dst = Vec::with_capacity(dst_len);
        match src_l.contiguous_offsets() {
            Some((o1, o2)) => {
                let src = &src[o1..o2];
                if reduce_dim_stride == 1 {
                    for chunk in src.chunks_exact(reduce_dim_size) {
                        let mut acc = 0;
                        let mut val = chunk[0];
                        for (src_i, &s) in chunk.iter().enumerate() {
                            if f(val, s) {
                                acc = src_i;
                                val = s;
                            }
                        }
                        dst.push(g(val, acc));
                    }
                } else {
                    for start_src_i in 0..dst_len {
                        let (p, q) = (
                            start_src_i / reduce_dim_stride,
                            start_src_i % reduce_dim_stride,
                        );
                        let base = p * reduce_dim_stride * reduce_dim_size + q;
                        let src = &src[base..];
                        let mut acc = 0;
                        let mut val = src[0];
                        for src_i in 0..reduce_dim_size {
                            let s = src[src_i * reduce_dim_stride];
                            if f(val, s) {
                                acc = src_i;
                                val = s;
                            }
                        }
                        dst.push(g(val, acc));
                    }
                }
            }
            None => {
                let l = src_l.narrow(self.reduce_dim_index, 0, 1)?;
                for src_index in l.strided_index() {
                    let src = &src[src_index..];
                    let mut acc = 0;
                    let mut val = src[0];
                    for src_i in 0..reduce_dim_size {
                        let s = src[src_i * reduce_dim_stride];
                        if f(val, s) {
                            acc = src_i;
                            val = s;
                        }
                    }
                    dst.push(g(val, acc));
                }
            }
        }
        Ok(dst)
    }

    #[inline(always)]
    pub(super) fn reduce_values<T: WithDType>(&self, src: &[T], src_l: &Layout) -> Result<Vec<T>> {
        if src_l.shape().elem_count() == 0 {
            Err(Error::EmptyTensor { op: "reduce" }.bt())?
        }
        if self.use_min {
            self.fold_impl(src, src_l, |x, y| x > y, |v, _i| v)
        } else {
            self.fold_impl(src, src_l, |x, y| x < y, |v, _i| v)
        }
    }

    #[inline(always)]
    pub(super) fn reduce_indices<T: WithDType>(
        &self,
        src: &[T],
        src_l: &Layout,
    ) -> Result<Vec<u32>> {
        if src_l.shape().elem_count() == 0 {
            Err(Error::EmptyTensor { op: "reduce" }.bt())?
        }
        if self.use_min {
            self.fold_impl(src, src_l, |x, y| x > y, |_v, i| i as u32)
        } else {
            self.fold_impl(src, src_l, |x, y| x < y, |_v, i| i as u32)
        }
    }
}

pub(super) struct ReduceSum<'a> {
    pub(super) dst_shape: &'a Shape,
    pub(super) reduce_dims: &'a [usize],
    pub(super) reduce_dims_and_stride: Vec<(usize, usize)>,
}

impl ReduceSum<'_> {
    #[inline(always)]
    fn fold_impl<T: WithDType>(&self, src: &[T], src_l: &Layout, start_elt: T) -> Result<Vec<T>> {
        let mut dst = vec![start_elt; self.dst_shape.elem_count()];
        match src_l.contiguous_offsets() {
            Some((o1, o2)) => {
                let src = &src[o1..o2];
                let reduce_over_last_dims = self
                    .reduce_dims
                    .iter()
                    .rev()
                    .enumerate()
                    .all(|(i, &v)| v == src_l.shape().rank() - 1 - i);
                if reduce_over_last_dims {
                    let reduce_sz = self
                        .reduce_dims_and_stride
                        .iter()
                        .map(|(u, _)| u)
                        .product::<usize>();
                    if reduce_sz > 0 {
                        for (dst_v, chunk) in dst.iter_mut().zip(src.chunks_exact(reduce_sz)) {
                            let mut sum = start_elt;
                            for &x in chunk {
                                sum += x;
                            }
                            *dst_v = sum;
                        }
                    }
                    return Ok(dst);
                }
                for (unstr_index, &src) in src.iter().enumerate() {
                    let mut dst_index = unstr_index;
                    for &(dim, stride) in self.reduce_dims_and_stride.iter() {
                        let (pre, post) = (dst_index / stride, dst_index % stride);
                        dst_index = (pre / dim) * stride + post;
                    }
                    dst[dst_index] += src;
                }
            }
            None => {
                for (unstr_index, src_index) in src_l.strided_index().enumerate() {
                    let mut dst_index = unstr_index;
                    for &(dim, stride) in self.reduce_dims_and_stride.iter() {
                        let (pre, post) = (dst_index / stride, dst_index % stride);
                        dst_index = (pre / dim) * stride + post;
                    }
                    dst[dst_index] += src[src_index];
                }
            }
        }
        Ok(dst)
    }
}

impl Map1 for ReduceSum<'_> {
    /// The sums of `src` along the reduced dimensions.
    ///
    /// A sum of F16 or BF16 elements widens only the viewed span to F32, accumulates in F32,
    /// and rounds once into the element type.
    #[inline(always)]
    fn f<T: WithDType>(&self, src: &[T], src_l: &Layout) -> Result<Vec<T>> {
        let (start, end, rebased) = viewed_span(src_l);
        let Some(widened) = T::widen_f32(&src[start..end]) else {
            return self.fold_impl(src, src_l, T::zero());
        };
        let sums = self.fold_impl::<f32>(&widened, &rebased, 0.0)?;
        T::narrow_f32(&sums).ok_or_else(|| Error::UnsupportedDTypeForOp(T::DTYPE, "sum").bt())
    }
}

pub(super) struct Affine(pub(super) f64, pub(super) f64);

impl Map1 for Affine {
    fn f<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Result<Vec<T>> {
        let mul = T::from_f64(self.0);
        let add = T::from_f64(self.1);
        Ok(unary_map(vs, layout, |v| v * mul + add))
    }
}

pub(super) struct AvgPool2D(pub(super) (usize, usize), pub(super) (usize, usize));

impl Map1 for AvgPool2D {
    fn f<T: WithDType>(&self, src: &[T], layout: &Layout) -> Result<Vec<T>> {
        let (k_h, k_w) = self.0;
        let (s_h, s_w) = self.1;
        if k_h == 0 || k_w == 0 || s_h == 0 || s_w == 0 {
            crate::bail!("avg_pool2d kernel_size and stride must be non-zero");
        }
        let (b_sz, c, h, w) = layout.shape().dims4()?;
        if h < k_h || w < k_w {
            crate::bail!("avg_pool2d kernel ({k_h}, {k_w}) larger than input ({h}, {w})");
        }
        let stride = layout.stride();
        let (stride_h, stride_w) = (stride[2], stride[3]);
        let h_out = (h - k_h) / s_h + 1;
        let w_out = (w - k_w) / s_w + 1;
        let src_index = layout.start_offset();
        let mut dst = vec![T::zero(); b_sz * c * h_out * w_out];
        let scale = T::from_f64(1f64 / (k_h * k_w) as f64);
        for b_idx in 0..b_sz {
            let dst = &mut dst[b_idx * c * h_out * w_out..];
            let src_index = src_index + b_idx * stride[0];
            for c_idx in 0..c {
                let dst = &mut dst[c_idx * h_out * w_out..];
                let src_index = src_index + c_idx * stride[1];
                for h_idx in 0..h_out {
                    for w_idx in 0..w_out {
                        let mut sum = T::zero();
                        for m in 0..k_h {
                            for n in 0..k_w {
                                let m = s_h * h_idx + m;
                                let n = s_w * w_idx + n;
                                sum += src[src_index + m * stride_h + n * stride_w];
                            }
                        }
                        dst[h_idx * w_out + w_idx] = sum * scale;
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct MaxPool2D(pub(super) (usize, usize), pub(super) (usize, usize));

impl Map1 for MaxPool2D {
    fn f<T: WithDType>(&self, src: &[T], layout: &Layout) -> Result<Vec<T>> {
        let (k_h, k_w) = self.0;
        let (s_h, s_w) = self.1;
        if k_h == 0 || k_w == 0 || s_h == 0 || s_w == 0 {
            crate::bail!("max_pool2d kernel_size and stride must be non-zero");
        }
        let (b_sz, c, h, w) = layout.shape().dims4()?;
        if h < k_h || w < k_w {
            crate::bail!("max_pool2d kernel ({k_h}, {k_w}) larger than input ({h}, {w})");
        }
        let stride = layout.stride();
        let (stride_h, stride_w) = (stride[2], stride[3]);
        let h_out = (h - k_h) / s_h + 1;
        let w_out = (w - k_w) / s_w + 1;
        let src_index = layout.start_offset();
        let mut dst = vec![T::zero(); b_sz * c * h_out * w_out];
        for b_idx in 0..b_sz {
            let dst = &mut dst[b_idx * c * h_out * w_out..];
            let src_index = src_index + b_idx * stride[0];
            for c_idx in 0..c {
                let dst = &mut dst[c_idx * h_out * w_out..];
                let src_index = src_index + c_idx * stride[1];
                for h_idx in 0..h_out {
                    for w_idx in 0..w_out {
                        let mut largest =
                            src[src_index + s_h * h_idx * stride_h + s_w * w_idx * stride_w];
                        for m in 0..k_h {
                            for n in 0..k_w {
                                let m = s_h * h_idx + m;
                                let n = s_w * w_idx + n;
                                let candidate = src[src_index + m * stride_h + n * stride_w];
                                if largest < candidate {
                                    largest = candidate;
                                }
                            }
                        }
                        dst[h_idx * w_out + w_idx] = largest;
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct UpsampleNearest2D(pub(super) usize, pub(super) usize);

impl Map1 for UpsampleNearest2D {
    fn f<T: WithDType>(&self, src: &[T], layout: &Layout) -> Result<Vec<T>> {
        let (dst_h, dst_w) = (self.0, self.1);
        let (b_sz, c, src_h, src_w) = layout.shape().dims4()?;
        if dst_h == 0 || dst_w == 0 || src_h == 0 || src_w == 0 {
            return Ok(vec![T::zero(); b_sz * c * dst_h * dst_w]);
        }
        let stride = layout.stride();
        let (stride_h, stride_w) = (stride[2], stride[3]);
        let src_index = layout.start_offset();
        let scale_h = src_h as f64 / dst_h as f64;
        let scale_w = src_w as f64 / dst_w as f64;
        let mut dst = vec![T::zero(); b_sz * c * dst_h * dst_w];
        let src_h_idxs = (0..dst_h)
            .map(|h_idx| usize::min(src_h - 1, (h_idx as f64 * scale_h) as usize))
            .collect::<Vec<_>>();
        let src_w_idxs = (0..dst_w)
            .map(|w_idx| usize::min(src_w - 1, (w_idx as f64 * scale_w) as usize))
            .collect::<Vec<_>>();
        for b_idx in 0..b_sz {
            let dst = &mut dst[b_idx * c * dst_h * dst_w..];
            let src_index = src_index + b_idx * stride[0];
            for c_idx in 0..c {
                let dst = &mut dst[c_idx * dst_h * dst_w..];
                let src_index = src_index + c_idx * stride[1];
                for (h_idx, src_h_idx) in src_h_idxs.iter().enumerate() {
                    for (w_idx, src_w_idx) in src_w_idxs.iter().enumerate() {
                        let src_index = src_index + src_h_idx * stride_h + src_w_idx * stride_w;
                        dst[h_idx * dst_w + w_idx] = src[src_index];
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct Gather<'a, I: IntDType> {
    pub(super) ids: &'a [I],
    pub(super) ids_l: &'a Layout,
    pub(super) dim: usize,
}

impl<I: IntDType> Map1 for Gather<'_, I> {
    fn f<T: WithDType>(&self, src: &[T], src_l: &Layout) -> Result<Vec<T>> {
        let ids = match self.ids_l.contiguous_offsets() {
            Some((a, b)) => &self.ids[a..b],
            None => Err(Error::RequiresContiguous { op: "gather" }.bt())?,
        };
        let src = match src_l.contiguous_offsets() {
            Some((a, b)) => &src[a..b],
            None => Err(Error::RequiresContiguous { op: "gather" }.bt())?,
        };
        let dim = self.dim;
        let ids_dims = self.ids_l.dims();
        let src_dims = src_l.dims();
        let dst_len: usize = ids_dims.iter().product();
        let dst_left_len: usize = ids_dims[..dim].iter().product();
        let dst_dim_len = ids_dims[dim];
        let dst_right_len: usize = ids_dims[dim + 1..].iter().product();

        let src_dim_len = src_dims[dim];
        let src_right_len: usize = src_dims[dim + 1..].iter().product();

        let mut dst = vec![T::zero(); dst_len];
        for left_i in 0..dst_left_len {
            let start_src_idx = left_i * src_right_len * src_dim_len;
            let start_dst_idx = left_i * dst_right_len * dst_dim_len;
            for i in 0..dst_dim_len {
                let start_dst_idx = start_dst_idx + i * dst_right_len;
                for right_i in 0..dst_right_len {
                    let dst_idx = start_dst_idx + right_i;
                    let index = ids[dst_idx];
                    // `I::max_value()` is the shared cross-backend `ABSENT` sentinel (zero output).
                    if index == I::max_value() {
                        dst[dst_idx] = T::zero();
                    } else {
                        let index = index.as_usize();
                        if index >= src_dim_len {
                            Err(Error::InvalidIndex {
                                index,
                                size: src_dim_len,
                                op: "gather",
                            }
                            .bt())?
                        }
                        let src_idx = start_src_idx + index * src_right_len + right_i;
                        dst[dst_idx] = src[src_idx];
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct IndexSelect<'a, T: IntDType> {
    pub(super) ids: &'a [T],
    pub(super) ids_l: &'a Layout,
    pub(super) dim: usize,
}

impl<I: IntDType> Map1 for IndexSelect<'_, I> {
    fn f<T: WithDType>(&self, src: &[T], layout: &Layout) -> Result<Vec<T>> {
        let src = match layout.contiguous_offsets() {
            Some((a, b)) => &src[a..b],
            None => Err(Error::RequiresContiguous { op: "index-select" }.bt())?,
        };
        let dim = self.dim;
        let n_ids = match self.ids_l.dims() {
            [n_ids] => *n_ids,
            d => Err(Error::UnexpectedNumberOfDims {
                expected: 1,
                got: d.len(),
                shape: self.ids_l.shape().clone(),
            }
            .bt())?,
        };
        let stride_ids = self.ids_l.stride()[0];
        let mut dst_dims = layout.dims().to_vec();
        let src_dim = dst_dims[dim];
        dst_dims[dim] = n_ids;
        let dst_len: usize = dst_dims.iter().product();
        let left_len: usize = dst_dims[..dim].iter().product();
        let right_len: usize = dst_dims[dim + 1..].iter().product();
        let mut dst = vec![T::zero(); dst_len];
        for left_i in 0..left_len {
            let start_src_idx = left_i * right_len * src_dim;
            let start_dst_idx = left_i * right_len * n_ids;
            for i in 0..n_ids {
                let start_dst_idx = start_dst_idx + i * right_len;
                let index = self.ids[self.ids_l.start_offset() + stride_ids * i];
                // `I::max_value()` is the shared cross-backend `ABSENT` sentinel (zero slice).
                if index == I::max_value() {
                    dst[start_dst_idx..start_dst_idx + right_len].fill(T::zero());
                } else {
                    let index = index.as_usize();
                    if index >= src_dim {
                        Err(Error::InvalidIndex {
                            index,
                            size: src_dim,
                            op: "index-select",
                        }
                        .bt())?
                    }
                    let start_src_idx = start_src_idx + index * right_len;
                    dst[start_dst_idx..start_dst_idx + right_len]
                        .copy_from_slice(&src[start_src_idx..start_src_idx + right_len]);
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct IndexAdd<'a, I: IntDType> {
    pub(super) ids: &'a [I],
    pub(super) dim: usize,
}

impl<I: IntDType> Map2 for IndexAdd<'_, I> {
    const OP: &'static str = "index-add";
    fn f<T: WithDType>(&self, v1: &[T], l1: &Layout, src: &[T], src_l: &Layout) -> Result<Vec<T>> {
        let dst_len = l1.shape().elem_count();
        let mut dst = vec![T::zero(); dst_len];
        copy_strided_src_(v1, &mut dst, 0, l1);
        let src = match src_l.contiguous_offsets() {
            None => Err(Error::RequiresContiguous { op: "index-add" }.bt())?,
            Some((o1, o2)) => &src[o1..o2],
        };
        let dim = self.dim;
        let max_idx = l1.dims()[dim];
        let pre_dim = src_l.dims()[..dim].iter().product::<usize>();
        let src_dim_sz = src_l.dims()[dim];
        let post_dim = src_l.dims()[dim + 1..].iter().product::<usize>();
        if dim == 0 {
            for (src_idx, dst_idx) in self.ids.iter().enumerate() {
                if *dst_idx == I::max_value() {
                    continue;
                }
                let dst_idx = dst_idx.as_usize();
                if dst_idx >= max_idx {
                    Err(Error::InvalidIndex {
                        index: dst_idx,
                        op: "index-add",
                        size: max_idx,
                    }
                    .bt())?
                }
                let src_idx = src_idx * post_dim;
                let dst_idx = dst_idx * post_dim;
                let src = &src[src_idx..src_idx + post_dim];
                let dst = &mut dst[dst_idx..dst_idx + post_dim];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        } else {
            for (src_idx, dst_idx) in self.ids.iter().enumerate() {
                if *dst_idx == I::max_value() {
                    continue;
                }
                let dst_idx = dst_idx.as_usize();
                if dst_idx >= max_idx {
                    Err(Error::InvalidIndex {
                        index: dst_idx,
                        op: "index-add",
                        size: max_idx,
                    }
                    .bt())?
                }
                for pre_i in 0..pre_dim {
                    let pre_src_i = (pre_i * src_dim_sz + src_idx) * post_dim;
                    let pre_dst_i = (pre_i * max_idx + dst_idx) * post_dim;
                    let src = &src[pre_src_i..pre_src_i + post_dim];
                    let dst = &mut dst[pre_dst_i..pre_dst_i + post_dim];
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d += s;
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) fn copy2d_<T: Copy>(src: &[T], dst: &mut [T], copy: crate::backend::Copy2d) {
    if copy.src_stride == copy.cols && copy.dst_stride == copy.cols {
        let len = copy.rows * copy.cols;
        dst[copy.dst_offset..copy.dst_offset + len]
            .copy_from_slice(&src[copy.src_offset..copy.src_offset + len]);
        return;
    }
    let mut src_idx = copy.src_offset;
    let mut dst_idx = copy.dst_offset;
    for _ in 0..copy.rows {
        dst[dst_idx..dst_idx + copy.cols].copy_from_slice(&src[src_idx..src_idx + copy.cols]);
        src_idx += copy.src_stride;
        dst_idx += copy.dst_stride;
    }
}

pub(super) fn copy_strided_src_<T: Copy>(
    src: &[T],
    dst: &mut [T],
    dst_offset: usize,
    src_l: &Layout,
) {
    match src_l.strided_blocks() {
        StridedBlocks::SingleBlock { start_offset, len } => dst[dst_offset..dst_offset + len]
            .copy_from_slice(&src[start_offset..start_offset + len]),
        StridedBlocks::UniformBlocks {
            start_offset,
            block_len,
            count,
            src_stride,
        } => copy2d_(
            src,
            dst,
            crate::backend::Copy2d {
                rows: count,
                cols: block_len,
                src_stride,
                dst_stride: block_len,
                src_offset: start_offset,
                dst_offset,
            },
        ),
        StridedBlocks::MultipleBlocks {
            block_start_index,
            block_len: 1,
        } => {
            let n = block_start_index.len();
            let dst = &mut dst[dst_offset..dst_offset + n];
            for (dst_elem, src_index) in dst.iter_mut().zip(block_start_index) {
                *dst_elem = src[src_index];
            }
        }
        StridedBlocks::MultipleBlocks {
            block_start_index,
            block_len,
        } => {
            let n_blocks = block_start_index.len();
            let dst = &mut dst[dst_offset..dst_offset + n_blocks * block_len];
            for (src_index, dst_block) in block_start_index.zip(dst.chunks_exact_mut(block_len)) {
                dst_block.copy_from_slice(&src[src_index..src_index + block_len]);
            }
        }
    }
}

pub(super) struct Im2Col1D {
    pub(super) l_k: usize,
    pub(super) stride: usize,
    pub(super) dilation: usize,
    pub(super) padding: usize,
}

impl Im2Col1D {
    fn l_out(&self, l: usize) -> usize {
        (l + 2 * self.padding - self.dilation * (self.l_k - 1) - 1) / self.stride + 1
    }
}

impl Map1 for Im2Col1D {
    fn f<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Result<Vec<T>> {
        let &Self {
            l_k,
            stride,
            dilation,
            padding,
        } = self;
        let (b, c, l) = layout.shape().dims3()?;
        let l_out = self.l_out(l);
        let src = &vs[layout.start_offset()..];
        let mut dst = vec![T::zero(); b * l_out * c * l_k];
        let (src_s0, src_s1, src_s2) = {
            let s = layout.stride();
            (s[0], s[1], s[2])
        };
        for b_idx in 0..b {
            let src_idx = b_idx * src_s0;
            let dst_idx = b_idx * l_out * c * l_k;
            for l_idx in 0..l_out {
                let dst_idx = dst_idx + l_idx * c * l_k;
                for c_idx in 0..c {
                    let dst_idx = dst_idx + c_idx * l_k;
                    let src_idx = c_idx * src_s1 + src_idx;
                    for l_k_idx in 0..l_k {
                        let src_l = l_idx * stride + l_k_idx * dilation;
                        if padding != 0 && (src_l < padding || src_l >= l + padding) {
                            continue;
                        }
                        let src_l = src_l - padding;
                        dst[dst_idx + l_k_idx] = src[src_idx + src_l * src_s2];
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct Im2Col {
    pub(super) h_k: usize,
    pub(super) w_k: usize,
    pub(super) stride: usize,
    pub(super) dilation: usize,
    pub(super) padding: usize,
}

impl Im2Col {
    fn hw_out(&self, h: usize, w: usize) -> (usize, usize) {
        let h_out = (h + 2 * self.padding - self.dilation * (self.h_k - 1) - 1) / self.stride + 1;
        let w_out = (w + 2 * self.padding - self.dilation * (self.w_k - 1) - 1) / self.stride + 1;
        (h_out, w_out)
    }
}

impl Map1 for Im2Col {
    fn f<T: WithDType>(&self, vs: &[T], layout: &Layout) -> Result<Vec<T>> {
        let &Self {
            h_k,
            w_k,
            stride,
            dilation,
            padding,
        } = self;
        let (b, c, h, w) = layout.shape().dims4()?;
        let (h_out, w_out) = self.hw_out(h, w);
        let src = &vs[layout.start_offset()..];
        let mut dst = vec![T::zero(); b * h_out * w_out * c * h_k * w_k];
        let (src_s0, src_s1, src_s2, src_s3) = {
            let s = layout.stride();
            (s[0], s[1], s[2], s[3])
        };
        for b_idx in 0..b {
            let src_idx = b_idx * src_s0;
            let dst_idx = b_idx * h_out * w_out * c * h_k * w_k;
            for h_idx in 0..h_out {
                let dst_idx = dst_idx + h_idx * w_out * c * h_k * w_k;
                for w_idx in 0..w_out {
                    let dst_idx = dst_idx + w_idx * c * h_k * w_k;
                    for c_idx in 0..c {
                        let dst_idx = dst_idx + c_idx * h_k * w_k;
                        let src_idx = c_idx * src_s1 + src_idx;
                        for h_k_idx in 0..h_k {
                            let src_h = h_idx * stride + h_k_idx * dilation;
                            if padding != 0 && (src_h < padding || src_h >= h + padding) {
                                continue;
                            }
                            let src_h = src_h - padding;
                            let src_idx = src_idx + src_h * src_s2;
                            let dst_idx = dst_idx + h_k_idx * w_k;
                            for w_k_idx in 0..w_k {
                                let src_w = w_idx * stride + w_k_idx * dilation;
                                if padding != 0 && (src_w < padding || src_w >= w + padding) {
                                    continue;
                                }
                                let src_w = src_w - padding;
                                dst[dst_idx + w_k_idx] = src[src_idx + src_w * src_s3];
                            }
                        }
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct Col2Im1D {
    pub(super) stride: usize,
}

impl Map1 for Col2Im1D {
    fn f<T: WithDType>(&self, col: &[T], l: &Layout) -> Result<Vec<T>> {
        let (b_size, l_in, c_out, k_size) = l.shape().dims4()?;
        let stride = self.stride;
        let l_out = (l_in - 1) * stride + k_size;
        let mut im = vec![T::zero(); b_size * c_out * l_out];
        let (dst_s0, dst_s1) = (c_out * l_out, l_out);
        let (src_s0, src_s1, src_s2) = (c_out * k_size * l_in, c_out * k_size, k_size);
        for l_in_i in 0..l_in {
            for k_i in 0..k_size {
                let l_out_i = l_in_i * stride + k_i;
                for b_i in 0..b_size {
                    for c_i in 0..c_out {
                        let dst_idx = b_i * dst_s0 + c_i * dst_s1 + l_out_i;
                        let src_idx = b_i * src_s0 + l_in_i * src_s1 + c_i * src_s2 + k_i;
                        im[dst_idx] += col[src_idx];
                    }
                }
            }
        }
        Ok(im)
    }
}

pub(super) struct ConvTranspose1D<'a>(pub(super) &'a crate::conv::ParamsConvTranspose1D);

impl Map2 for ConvTranspose1D<'_> {
    const OP: &'static str = "conv_transpose1d";
    fn f<T: WithDType>(&self, inp: &[T], inp_l: &Layout, k: &[T], k_l: &Layout) -> Result<Vec<T>> {
        let p = self.0;
        let inp = &inp[inp_l.start_offset()..];
        let k = &k[k_l.start_offset()..];
        let (inp_s0, inp_s1, inp_s2) = dims3(inp_l.stride())?;
        let (k_s0, k_s1, k_s2) = dims3(k_l.stride())?;
        let l_out = p.l_out();

        // Output shape: `[b_size, c_out, l_out]`.
        let mut dst = vec![T::zero(); p.b_size * p.c_out * l_out];
        let dst_s0 = p.c_out * l_out;
        let dst_s1 = l_out;

        let mut inp_cont = vec![T::zero(); p.b_size * p.c_in * p.l_in];
        let cont_s0 = p.l_in * p.c_in;
        let cont_s1 = p.c_in;
        for b_idx in 0..p.b_size {
            for l_idx in 0..p.l_in {
                for c_idx in 0..p.c_in {
                    let src_idx = b_idx * inp_s0 + c_idx * inp_s1 + l_idx * inp_s2;
                    let dst_idx = b_idx * cont_s0 + l_idx * cont_s1 + c_idx;
                    inp_cont[dst_idx] = inp[src_idx];
                }
            }
        }

        let mut k_cont = vec![T::zero(); p.c_in];
        for k_idx in 0..p.k_size {
            for dst_c_idx in 0..p.c_out {
                for (c_in_idx, slot) in k_cont.iter_mut().enumerate() {
                    *slot = k[c_in_idx * k_s0 + dst_c_idx * k_s1 + k_idx * k_s2];
                }
                for b_idx in 0..p.b_size {
                    for l_idx in 0..p.l_in {
                        let out_idx = l_idx * p.stride + k_idx * p.dilation;
                        if out_idx < p.padding {
                            continue;
                        }
                        let out_idx = out_idx - p.padding;
                        if out_idx < l_out {
                            let inp_start = b_idx * cont_s0 + l_idx * cont_s1;
                            let d = dot_slice(&inp_cont[inp_start..inp_start + p.c_in], &k_cont);
                            dst[b_idx * dst_s0 + dst_c_idx * dst_s1 + out_idx] += d;
                        }
                    }
                }
            }
        }
        Ok(dst)
    }
}

pub(super) struct MatMul(pub(super) (usize, usize, usize, usize));

impl MatMul {
    fn striding_error(&self, lhs_l: &Layout, rhs_l: &Layout, msg: &'static str) -> Error {
        Error::MatMulUnexpectedStriding(Box::new(MatMulUnexpectedStriding {
            lhs_l: lhs_l.clone(),
            rhs_l: rhs_l.clone(),
            bmnk: self.0,
            msg,
        }))
        .bt()
    }

    fn ab_skip(&self, lhs_l: &Layout, rhs_l: &Layout) -> Result<(usize, usize)> {
        let lhs_stride = lhs_l.stride();
        let rhs_stride = rhs_l.stride();
        let rank = lhs_stride.len();
        let (_b, m, n, k) = self.0;
        let a_skip: usize = match lhs_stride[..rank - 2] {
            [s1, stride] if s1 == stride * lhs_l.dims()[1] => stride,
            [_, stride] if lhs_l.dims()[0] == 1 => stride,
            [stride, _] if lhs_l.dims()[1] == 1 => stride,
            [stride] => stride,
            [] => m * k,
            _ => Err(self.striding_error(lhs_l, rhs_l, "non-contiguous lhs"))?,
        };
        let b_skip: usize = match rhs_stride[..rank - 2] {
            [s1, stride] if s1 == stride * rhs_l.dims()[1] => stride,
            [_, stride] if rhs_l.dims()[0] == 1 => stride,
            [stride, _] if rhs_l.dims()[1] == 1 => stride,
            [stride] => stride,
            [] => n * k,
            _ => Err(self.striding_error(lhs_l, rhs_l, "non-contiguous rhs"))?,
        };
        Ok((a_skip, b_skip))
    }

    /// Computes the product of two F16 or two BF16 operands in F32, widening only their viewed spans.
    fn f_widened<T: WithDType>(
        &self,
        lhs: &[T],
        lhs_l: &Layout,
        rhs: &[T],
        rhs_l: &Layout,
    ) -> Result<Vec<T>> {
        let (lhs_start, lhs_end, lhs_rebased) = viewed_span(lhs_l);
        let (rhs_start, rhs_end, rhs_rebased) = viewed_span(rhs_l);
        let (Some(lhs), Some(rhs)) = (
            T::widen_f32(&lhs[lhs_start..lhs_end]),
            T::widen_f32(&rhs[rhs_start..rhs_end]),
        ) else {
            return Err(Error::UnsupportedDTypeForOp(T::DTYPE, "matmul").bt());
        };
        let dst = self.f::<f32>(&lhs, &lhs_rebased, &rhs, &rhs_rebased)?;
        T::narrow_f32(&dst).ok_or_else(|| Error::UnsupportedDTypeForOp(T::DTYPE, "matmul").bt())
    }
}

impl Map2 for MatMul {
    const OP: &'static str = "mat_mul";

    fn f<T: WithDType>(
        &self,
        lhs: &[T],
        lhs_l: &Layout,
        rhs: &[T],
        rhs_l: &Layout,
    ) -> Result<Vec<T>> {
        match T::DTYPE {
            DType::F32 | DType::F64 => {}
            DType::F16 | DType::BF16 => return self.f_widened(lhs, lhs_l, rhs, rhs_l),
            _ => Err(Error::UnsupportedDTypeForOp(T::DTYPE, "matmul").bt())?,
        }

        let (b, m, n, k) = self.0;
        let lhs_stride = lhs_l.stride();
        let rhs_stride = rhs_l.stride();
        let rank = lhs_stride.len();
        let lhs_cs = lhs_stride[rank - 1];
        let lhs_rs = lhs_stride[rank - 2];
        let rhs_cs = rhs_stride[rank - 1];
        let rhs_rs = rhs_stride[rank - 2];

        let (a_skip, b_skip) = self.ab_skip(lhs_l, rhs_l)?;
        let mut dst = vec![T::zero(); b * m * n];
        if b == 0 || m == 0 || n == 0 || k == 0 {
            return Ok(dst);
        }

        let lhs = &lhs[lhs_l.start_offset()..];
        let rhs = &rhs[rhs_l.start_offset()..];
        let c_skip = m * n;

        // Safe ikj matrix multiplication: sequential writes across each output row allow
        // auto-vectorization when `rhs_cs == 1` while supporting arbitrary input strides.
        for step in 0..b {
            let lhs_b = &lhs[step * a_skip..];
            let rhs_b = &rhs[step * b_skip..];
            let dst_b = &mut dst[step * c_skip..(step + 1) * c_skip];
            for (i, dst_row) in dst_b.chunks_exact_mut(n).enumerate() {
                let lhs_row = i * lhs_rs;
                for kk in 0..k {
                    let a = lhs_b[lhs_row + kk * lhs_cs];
                    let rhs_row = kk * rhs_rs;
                    if rhs_cs == 1 {
                        let rhs_slice = &rhs_b[rhs_row..rhs_row + n];
                        for (d, &b_val) in dst_row.iter_mut().zip(rhs_slice) {
                            *d += a * b_val;
                        }
                    } else {
                        for (j, d) in dst_row.iter_mut().enumerate() {
                            *d += a * rhs_b[rhs_row + j * rhs_cs];
                        }
                    }
                }
            }
        }
        Ok(dst)
    }
}
