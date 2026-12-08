//! Safe host 2D convolution kernels.

use std::borrow::Cow;

use crate::conv::ParamsConv2D;
use crate::cpu_backend::kernels::{Im2Col, MatMul, copy_strided_src_};
use crate::cpu_backend::utils::{Map1, Map2};
use crate::layout::dims4;
use crate::{Layout, Result, WithDType};

pub(super) struct Conv2D<'a>(pub(super) &'a ParamsConv2D);

impl Map2 for Conv2D<'_> {
    const OP: &'static str = "conv2d";
    fn f<T: WithDType>(&self, inp: &[T], inp_l: &Layout, k: &[T], k_l: &Layout) -> Result<Vec<T>> {
        let p = self.0;

        if p.k_h == 1 && p.k_w == 1 && p.stride == 1 && p.padding == 0 && p.dilation == 1 {
            return conv2d_1x1(p, inp, inp_l, k, k_l);
        } else if p.k_h == 1 && p.k_w == 1 {
            return conv2d_im2col_gemm(p, inp, inp_l, k, k_l);
        }

        conv2d_tiled(p, inp, inp_l, k, k_l)
    }
}

/// Fast kernel for 1x1 convolutions with stride=1, padding=0, dilation=1:
/// `[c_out, c_in] @ [c_in, h * w] -> [c_out, h * w]` per batch item.
fn conv2d_1x1<T: WithDType>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let inp_stride = inp_l.stride();
    let (inp_s0, inp_s1, inp_s2, inp_s3) =
        (inp_stride[0], inp_stride[1], inp_stride[2], inp_stride[3]);
    let k = &k[k_l.start_offset()..];
    let k_stride = k_l.stride();
    let (k_s0, k_s1) = (k_stride[0], k_stride[1]);
    let (out_h, out_w) = (p.out_h(), p.out_w());

    let spatial_size = out_h * out_w;
    let out_batch_elems = p.c_out * spatial_size;
    let mut dst = vec![T::zero(); p.b_size * out_batch_elems];
    let k_reshaped: Cow<[T]> = if k_s0 == p.c_in && k_s1 == 1 {
        Cow::Borrowed(&k[..p.c_out * p.c_in])
    } else {
        let mut k_reshaped = Vec::with_capacity(p.c_out * p.c_in);
        for c_out_idx in 0..p.c_out {
            for c_in_idx in 0..p.c_in {
                k_reshaped.push(k[c_out_idx * k_s0 + c_in_idx * k_s1]);
            }
        }
        Cow::Owned(k_reshaped)
    };
    let k_layout = Layout::contiguous((p.c_out, p.c_in));
    let inp_layout = Layout::contiguous((p.c_in, spatial_size));
    let matmul = MatMul((1, p.c_out, spatial_size, p.c_in));

    if out_batch_elems == 0 {
        return Ok(dst);
    }

    let mut inp_reshaped = Vec::with_capacity(p.c_in * spatial_size);
    for (b_idx, dst_batch) in dst.chunks_exact_mut(out_batch_elems).enumerate() {
        inp_reshaped.clear();
        for c_in_idx in 0..p.c_in {
            for h_idx in 0..p.i_h {
                for w_idx in 0..p.i_w {
                    let inp_idx =
                        b_idx * inp_s0 + c_in_idx * inp_s1 + h_idx * inp_s2 + w_idx * inp_s3;
                    inp_reshaped.push(inp[inp_idx]);
                }
            }
        }
        let result = matmul.f(&k_reshaped, &k_layout, &inp_reshaped, &inp_layout)?;
        dst_batch.copy_from_slice(&result);
    }

    Ok(dst)
}

/// Tiled im2col + matmul 2D convolution using safe disjoint batch slices.
fn conv2d_tiled<T: WithDType>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    k: &[T],
    k_l: &Layout,
) -> Result<Vec<T>> {
    let inp = &inp[inp_l.start_offset()..];
    let (inp_s0, inp_s1, inp_s2, inp_s3) = dims4(inp_l.stride())?;
    let k = &k[k_l.start_offset()..];
    let (k_s0, k_s1, k_s2, k_s3) = dims4(k_l.stride())?;
    let (out_h, out_w) = (p.out_h(), p.out_w());

    let total_out_pixels = out_h * out_w;
    let out_batch_elems = p.c_out * total_out_pixels;
    let mut dst = vec![T::zero(); p.b_size * out_batch_elems];
    if out_batch_elems == 0 {
        return Ok(dst);
    }

    // Convert NCHW input to NHWC layout for tiled im2col.
    let cont_s0 = p.i_h * p.i_w * p.c_in;
    let cont_s1 = p.i_w * p.c_in;
    let cont_s2 = p.c_in;
    let mut inp_cont = vec![T::zero(); p.b_size * p.c_in * p.i_h * p.i_w];
    for b_idx in 0..p.b_size {
        for h_idx in 0..p.i_h {
            for w_idx in 0..p.i_w {
                for c_idx in 0..p.c_in {
                    let src_idx = b_idx * inp_s0 + c_idx * inp_s1 + h_idx * inp_s2 + w_idx * inp_s3;
                    let dst_idx = b_idx * cont_s0 + h_idx * cont_s1 + w_idx * cont_s2 + c_idx;
                    inp_cont[dst_idx] = inp[src_idx];
                }
            }
        }
    }

    // Flatten kernel `[c_out, c_in, k_h, k_w]` into `[c_out, k_h * k_w * c_in]`.
    let k_size = p.c_in * p.k_h * p.k_w;
    let mut k_flat = Vec::with_capacity(p.c_out * k_size);
    for dst_c_idx in 0..p.c_out {
        for kh in 0..p.k_h {
            for kw in 0..p.k_w {
                for c_in_idx in 0..p.c_in {
                    let k_idx = dst_c_idx * k_s0 + c_in_idx * k_s1 + kh * k_s2 + kw * k_s3;
                    k_flat.push(k[k_idx]);
                }
            }
        }
    }
    let k_layout = Layout::contiguous((p.c_out, k_size));

    const TILE_SIZE: usize = 512;
    let num_tiles = total_out_pixels.div_ceil(TILE_SIZE);

    for (b_idx, dst_batch) in dst.chunks_exact_mut(out_batch_elems).enumerate() {
        let inp_offset = b_idx * cont_s0;

        for tile_idx in 0..num_tiles {
            let tile_start = tile_idx * TILE_SIZE;
            let tile_end = (tile_start + TILE_SIZE).min(total_out_pixels);
            let tile_size = tile_end - tile_start;

            let out_coords: Vec<_> = (tile_start..tile_end)
                .map(|idx| (idx / out_w, idx % out_w))
                .collect();

            let mut col_tile = vec![T::zero(); k_size * tile_size];
            for (local_idx, &(out_y, out_x)) in out_coords.iter().enumerate() {
                for c_in in 0..p.c_in {
                    let mut patch_offset = c_in;
                    for kh in 0..p.k_h {
                        let in_y =
                            (out_y * p.stride + kh * p.dilation) as isize - p.padding as isize;
                        if in_y < 0 || in_y >= p.i_h as isize {
                            patch_offset += p.c_in * p.k_w;
                            continue;
                        }
                        for kw in 0..p.k_w {
                            let in_x =
                                (out_x * p.stride + kw * p.dilation) as isize - p.padding as isize;
                            if in_x >= 0 && in_x < p.i_w as isize {
                                let inp_idx = inp_offset
                                    + (in_y as usize) * cont_s1
                                    + (in_x as usize) * cont_s2
                                    + c_in;
                                col_tile[patch_offset * tile_size + local_idx] = inp_cont[inp_idx];
                            }
                            patch_offset += p.c_in;
                        }
                    }
                }
            }

            let col_layout = Layout::contiguous((k_size, tile_size));
            let result = MatMul((1, p.c_out, tile_size, k_size)).f(
                &k_flat,
                &k_layout,
                &col_tile,
                &col_layout,
            )?;

            for (local_idx, &(out_y, out_x)) in out_coords.iter().enumerate() {
                let dst_base = out_y * out_w + out_x;
                for c_out_idx in 0..p.c_out {
                    dst_batch[dst_base + c_out_idx * total_out_pixels] =
                        result[c_out_idx * tile_size + local_idx];
                }
            }
        }
    }

    Ok(dst)
}

/// Full im2col + matmul convolution implementation for 1x1 convolutions with non-unit stride/padding.
fn conv2d_im2col_gemm<T: WithDType>(
    p: &ParamsConv2D,
    inp: &[T],
    inp_l: &Layout,
    kernel: &[T],
    kernel_l: &Layout,
) -> Result<Vec<T>> {
    let op = Im2Col {
        h_k: p.k_h,
        w_k: p.k_w,
        padding: p.padding,
        stride: p.stride,
        dilation: p.dilation,
    };
    let col = op.f(inp, inp_l)?;
    let b = p.b_size;
    let n = p.c_out;
    let (h_out, w_out) = (p.out_h(), p.out_w());
    let k = op.h_k * op.w_k * p.c_in;
    let m = h_out * w_out;
    let col_l = Layout::contiguous((b, m, k));
    let res: Vec<T> = if kernel_l.is_contiguous() {
        let kernel_l = Layout::contiguous_with_offset((1, n, k), kernel_l.start_offset())
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, kernel, &kernel_l)?
    } else {
        let mut kernel_c = vec![T::zero(); kernel_l.shape().elem_count()];
        copy_strided_src_(kernel, &mut kernel_c, 0, kernel_l);
        let kernel_l = Layout::contiguous_with_offset((1, n, k), 0)
            .transpose(1, 2)?
            .broadcast_as((b, k, n))?;
        MatMul((b, m, n, k)).f(&col, &col_l, &kernel_c, &kernel_l)?
    };
    let res_l = Layout::contiguous((b, h_out, w_out, p.c_out))
        .transpose(1, 2)?
        .transpose(1, 3)?;
    let mut res_t = vec![T::zero(); res_l.shape().elem_count()];
    copy_strided_src_(&res, &mut res_t, 0, &res_l);
    Ok(res_t)
}
