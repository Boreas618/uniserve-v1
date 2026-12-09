//! Constructors, reductions, indexing, concatenation, convolutions, and host conversions on [`Tensor`].

use half::{bf16, f16};

use crate::conv::{ParamsConv1D, ParamsConv2D, ParamsConvTranspose1D};
use crate::layout::{Dim, Dims};
use crate::op::ReduceOp;
use crate::scalar::Scalar;
use crate::{DType, Device, Error, Layout, Result, Shape, Storage, Tensor, WithDType, bail};

impl Tensor {
    /// Creates a tensor over a storage viewed contiguously in row-major order from offset zero.
    pub fn from_storage<S: Into<Shape>>(storage: Storage, shape: S) -> Tensor {
        Tensor::of_storage(storage, shape)
    }

    /// Creates a new tensor filled with ones.
    pub fn ones<S: Into<Shape>>(shape: S, dtype: DType, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let one = Scalar::one(dtype)?;
        let mut storage = device.alloc_uninit(&shape, dtype)?;
        let layout = Layout::contiguous(shape.clone());
        storage.const_set(one, &layout)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Creates a new tensor filled with zeros matching `self`'s shape, dtype, and device.
    pub fn zeros_like(&self) -> Result<Self> {
        Tensor::zeros(self.shape(), self.dtype(), self.device())
    }

    /// Allocates a tensor of `shape` and `dtype` on `device` (zero-initialized on CPU).
    pub fn empty<S: Into<Shape>>(shape: S, dtype: DType, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let storage = device.alloc_uninit(&shape, dtype)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Creates a tensor filled with `value`.
    pub fn full<D: WithDType, S: Into<Shape>>(value: D, shape: S, device: &Device) -> Result<Self> {
        let shape = shape.into();
        let mut storage = device.alloc_uninit(&shape, D::DTYPE)?;
        let layout = Layout::contiguous(shape.clone());
        storage.const_set(value.to_scalar(), &layout)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Sets every element viewed by `self` to `value` in place.
    pub fn const_set(&self, value: Scalar) -> Result<()> {
        self.with_storage_mut(|s| s.const_set(value, self.layout()))
    }

    /// Sets every element viewed by `self` to zero in place.
    pub fn zero_set(&self) -> Result<()> {
        let zero = Scalar::zero(self.dtype())?;
        self.const_set(zero)
    }

    pub(crate) fn check_dim(&self, dim: usize, op: &'static str) -> Result<()> {
        if dim >= self.dims().len() {
            Err(Error::DimOutOfRange {
                shape: self.shape().clone(),
                dim: dim as i32,
                op,
            }
            .bt())?
        } else {
            Ok(())
        }
    }

    /// Splits a tensor into up to `chunks` slices along `dim`.
    pub fn chunk<D: Dim>(&self, chunks: usize, dim: D) -> Result<Vec<Self>> {
        if chunks == 0 {
            bail!("chunk count must be non-zero")
        }
        let dim = dim.to_index(self.shape(), "chunk")?;
        let size = self.dim(dim)?;
        if size < chunks {
            (0..size).map(|i| self.narrow(dim, i, 1)).collect()
        } else {
            let chunk_size = size / chunks;
            let cnt_additional = size % chunks;
            let mut tensors = Vec::with_capacity(chunks);
            let mut sum_chunk_size = 0;
            for i in 0..chunks {
                let len = if i < cnt_additional {
                    chunk_size + 1
                } else {
                    chunk_size
                };
                tensors.push(self.narrow(dim, sum_chunk_size, len)?);
                sum_chunk_size += len;
            }
            Ok(tensors)
        }
    }

    pub(crate) fn squeeze_dims(self, dims: &[usize]) -> Result<Self> {
        match dims {
            [] => Ok(self),
            [i] => self.squeeze(*i),
            dims => {
                let dims = self
                    .dims()
                    .iter()
                    .enumerate()
                    .filter_map(|(dim_idx, &v)| (!dims.contains(&dim_idx)).then_some(v))
                    .collect::<Vec<_>>();
                self.reshape(dims)
            }
        }
    }

    fn reduce_impl<D: Dim>(&self, dim: D, keepdim: bool, op: ReduceOp) -> Result<Self> {
        let dim = dim.to_index(self.shape(), op.name())?;
        let storage = self.with_storage(|s| s.reduce(op, self.layout(), &[dim]))?;
        let mut dims = self.dims().to_vec();
        dims[dim] = 1;
        let res = Tensor::of_storage(storage, dims);
        if keepdim {
            Ok(res)
        } else {
            res.squeeze_dims(&[dim])
        }
    }

    fn sum_impl<D: Dims>(&self, sum_dims: D, keepdim: bool) -> Result<Self> {
        let sum_dims = sum_dims.to_indexes(self.shape(), "sum")?;
        let storage = self.with_storage(|s| s.reduce(ReduceOp::Sum, self.layout(), &sum_dims))?;
        let mut dims = self.dims().to_vec();
        for &sum_dim in &sum_dims {
            dims[sum_dim] = 1;
        }
        let sum = Tensor::of_storage(storage, dims);
        if keepdim {
            Ok(sum)
        } else {
            sum.squeeze_dims(&sum_dims)
        }
    }

    pub fn sum<D: Dims>(&self, sum_dims: D) -> Result<Self> {
        self.sum_impl(sum_dims, false)
    }

    pub fn sum_keepdim<D: Dims>(&self, sum_dims: D) -> Result<Self> {
        self.sum_impl(sum_dims, true)
    }

    pub fn sum_all(&self) -> Result<Tensor> {
        let dims: Vec<_> = (0..self.rank()).collect();
        self.sum(dims)
    }

    pub fn mean<D: Dims>(&self, mean_dims: D) -> Result<Self> {
        let mean_dims = mean_dims.to_indexes(self.shape(), "mean")?;
        let reduced_dim: usize = mean_dims.iter().map(|i| self.dims()[*i]).product();
        let scale = 1f64 / (reduced_dim as f64);
        self.sum_impl(mean_dims, false)? * scale
    }

    pub fn max_keepdim<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, true, ReduceOp::Max)
    }

    pub fn max<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, false, ReduceOp::Max)
    }

    pub fn min_keepdim<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, true, ReduceOp::Min)
    }

    pub fn min<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, false, ReduceOp::Min)
    }

    pub fn argmax_keepdim<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, true, ReduceOp::ArgMax)
    }

    pub fn argmax<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, false, ReduceOp::ArgMax)
    }

    pub fn argmin_keepdim<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, true, ReduceOp::ArgMin)
    }

    pub fn argmin<D: Dim>(&self, dim: D) -> Result<Self> {
        self.reduce_impl(dim, false, ReduceOp::ArgMin)
    }

    /// Matrix multiplication with batch broadcasting.
    pub fn broadcast_matmul(&self, rhs: &Self) -> Result<Self> {
        let lhs = self;
        let (l_shape, r_shape) = lhs.shape().broadcast_shape_matmul(rhs.shape())?;
        let l_broadcast = l_shape != *lhs.shape();
        let r_broadcast = r_shape != *rhs.shape();
        match (l_broadcast, r_broadcast) {
            (true, true) => lhs
                .broadcast_as(&l_shape)?
                .contiguous()?
                .matmul(&rhs.broadcast_as(&r_shape)?.contiguous()?),
            (false, true) if rhs.rank() == 2 && lhs.is_contiguous() => {
                let (lhs_dims, rhs_dims) = (lhs.dims(), rhs.dims());
                let (m, k) = (lhs_dims[lhs.rank() - 2], lhs_dims[lhs.rank() - 1]);
                let n = rhs_dims[1];
                let batch: usize = lhs_dims[..lhs.rank() - 2].iter().product();
                let mut out_dims = lhs_dims.to_vec();
                out_dims.pop();
                out_dims.push(n);
                lhs.reshape((batch * m, k))?.matmul(rhs)?.reshape(out_dims)
            }
            (false, true) => lhs.matmul(&rhs.broadcast_as(&r_shape)?.contiguous()?),
            (true, false) => lhs.broadcast_as(&l_shape)?.contiguous()?.matmul(rhs),
            (false, false) => lhs.matmul(rhs),
        }
    }

    /// Selects elements from `on_true` where `self` is non-zero and `on_false` elsewhere.
    pub fn where_cond(&self, on_true: &Self, on_false: &Self) -> Result<Self> {
        let _shape = self.same_shape_binary_op(on_true, "where_cond")?;
        let shape = self.same_shape_binary_op(on_false, "where_cond")?;
        let storage = Tensor::with_three_storages(self, on_true, on_false, |cond_s, t_s, f_s| {
            cond_s.where_cond(self.layout(), t_s, on_true.layout(), f_s, on_false.layout())
        })?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Accumulates slices from `source` along `dim` into a copy of `self` at `indexes`.
    ///
    /// An index equal to its integer type's maximum value (`ABSENT`) skips that slice.
    pub fn index_add<D: Dim>(&self, indexes: &Self, source: &Self, dim: D) -> Result<Self> {
        let dim = dim.to_index(self.shape(), "index-add")?;
        let source_dims = source.dims();
        let self_dims = self.dims();
        let mismatch = source_dims.len() != self_dims.len()
            || self_dims
                .iter()
                .zip(source_dims.iter())
                .enumerate()
                .any(|(i, (&d1, &d2))| i != dim && d1 != d2);
        if mismatch {
            Err(Error::ShapeMismatchBinaryOp {
                op: "index-add (self, source)",
                lhs: self.shape().clone(),
                rhs: source.shape().clone(),
            }
            .bt())?
        }
        let indexes_len = indexes.shape().dims1()?;
        if source_dims[dim] != indexes_len {
            Err(Error::ShapeMismatchBinaryOp {
                op: "index-add (ids, source))",
                lhs: indexes.shape().clone(),
                rhs: source.shape().clone(),
            }
            .bt())?
        }
        let storage = Tensor::with_three_storages(self, indexes, source, |dst_s, ids_s, src_s| {
            dst_s.index_add(
                self.layout(),
                ids_s,
                indexes.layout(),
                src_s,
                source.layout(),
                dim,
            )
        })?;
        Ok(Tensor::of_storage(storage, self.shape()))
    }

    /// Gathers values across `dim` at the indices in `indexes`.
    ///
    /// An index equal to its integer type's maximum value (`ABSENT`) yields zero.
    pub fn gather<D: Dim>(&self, indexes: &Self, dim: D) -> Result<Self> {
        let dim = dim.to_index(self.shape(), "gather")?;
        let self_dims = self.dims();
        let indexes_dims = indexes.dims();
        let mismatch = indexes_dims.len() != self_dims.len()
            || self_dims
                .iter()
                .zip(indexes_dims.iter())
                .enumerate()
                .any(|(i, (&d1, &d2))| i != dim && d1 < d2);
        if mismatch {
            Err(Error::ShapeMismatchBinaryOp {
                op: "gather",
                lhs: self.shape().clone(),
                rhs: indexes.shape().clone(),
            }
            .bt())?
        }
        let storage = Tensor::with_two_storages(self, indexes, |src_s, ids_s| {
            src_s.gather(self.layout(), ids_s, indexes.layout(), dim)
        })?;
        Ok(Tensor::of_storage(storage, indexes.shape()))
    }

    pub fn dim<D: Dim>(&self, dim: D) -> Result<usize> {
        let dim = dim.to_index(self.shape(), "dim")?;
        Ok(self.dims()[dim])
    }

    fn flatten_<D1: Dim, D2: Dim>(
        &self,
        start_dim: Option<D1>,
        end_dim: Option<D2>,
    ) -> Result<Tensor> {
        if self.rank() == 0 {
            self.reshape(1)
        } else {
            let start_dim = match start_dim {
                None => 0,
                Some(dim) => dim.to_index(self.shape(), "flatten")?,
            };
            let end_dim = match end_dim {
                None => self.rank() - 1,
                Some(dim) => dim.to_index(self.shape(), "flatten")?,
            };
            if start_dim < end_dim {
                let dims = self.dims();
                let mut dst_dims = dims[..start_dim].to_vec();
                dst_dims.push(dims[start_dim..end_dim + 1].iter().product::<usize>());
                if end_dim + 1 < dims.len() {
                    dst_dims.extend(&dims[end_dim + 1..]);
                }
                self.reshape(dst_dims)
            } else {
                Ok(self.clone())
            }
        }
    }

    pub fn flatten<D1: Dim, D2: Dim>(&self, start_dim: D1, end_dim: D2) -> Result<Tensor> {
        self.flatten_(Some(start_dim), Some(end_dim))
    }

    pub fn flatten_all(&self) -> Result<Tensor> {
        self.flatten_(None::<usize>, None::<usize>)
    }

    /// Returns the sub-tensor fixing index `i` on axis 0.
    pub fn get(&self, i: usize) -> Result<Tensor> {
        let dims = self.dims();
        if dims.is_empty() {
            return Err(Error::UnexpectedNumberOfDims {
                expected: 1,
                got: 0,
                shape: self.shape().clone(),
            }
            .bt());
        }
        self.narrow(0, i, 1)?.reshape(&dims[1..])
    }

    /// Transposes the last two dimensions of the tensor.
    pub fn t(&self) -> Result<Tensor> {
        let rank = self.rank();
        if rank < 2 {
            Err(Error::UnexpectedNumberOfDims {
                expected: 2,
                got: rank,
                shape: self.shape().clone(),
            }
            .bt())?
        }
        self.transpose(rank - 2, rank - 1)
    }

    /// Returns a contiguous row-major tensor, cloning storage only if non-contiguous.
    pub fn contiguous(&self) -> Result<Tensor> {
        if self.is_contiguous() {
            Ok(self.clone())
        } else {
            let shape = self.shape();
            let mut storage = self.device().alloc_uninit(shape, self.dtype())?;
            self.with_storage(|s| s.copy_strided_src(&mut storage, 0, self.layout()))?;
            Ok(Tensor::of_storage(storage, shape.clone()))
        }
    }

    /// Stacks tensors along a new axis `dim`.
    pub fn stack<A: AsRef<Tensor>, D: Dim>(args: &[A], dim: D) -> Result<Self> {
        if args.is_empty() {
            Err(Error::OpRequiresAtLeastOneTensor { op: "stack" }.bt())?
        }
        let dim = dim.to_index_plus_one(args[0].as_ref().shape(), "stack")?;
        let args = args
            .iter()
            .map(|t| t.as_ref().unsqueeze(dim))
            .collect::<Result<Vec<_>>>()?;
        Self::cat(&args, dim)
    }

    /// Pads `self` with zeros on axis `dim`.
    pub fn pad_with_zeros<D: Dim>(&self, dim: D, left: usize, right: usize) -> Result<Self> {
        if left == 0 && right == 0 {
            return Ok(self.clone());
        }
        let dim = dim.to_index(self.shape(), "pad_with_zeros")?;
        let mut dims = self.dims().to_vec();
        match (left, right) {
            (0, r) => {
                dims[dim] = r;
                let right = Tensor::zeros(dims.as_slice(), self.dtype(), self.device())?;
                Tensor::cat(&[self, &right], dim)
            }
            (l, 0) => {
                dims[dim] = l;
                let left = Tensor::zeros(dims.as_slice(), self.dtype(), self.device())?;
                Tensor::cat(&[&left, self], dim)
            }
            (l, r) => {
                dims[dim] = l;
                let left = Tensor::zeros(dims.as_slice(), self.dtype(), self.device())?;
                dims[dim] = r;
                let right = Tensor::zeros(dims.as_slice(), self.dtype(), self.device())?;
                Tensor::cat(&[&left, self, &right], dim)
            }
        }
    }

    /// Writes the tensor's elements as little-endian bytes.
    pub fn write_bytes<W: std::io::Write>(&self, f: &mut W) -> Result<()> {
        let host = self.to_device(&Device::Cpu)?;
        let (storage, layout) = host.storage_and_layout();
        let Storage::Cpu(cpu) = &*storage else {
            return Err(Error::Msg("expected CPU storage after to_device(Cpu)".to_owned()).bt());
        };
        crate::cpu_backend::write_bytes(cpu, layout, f)
    }

    /// Builds a tensor of `dtype` and `shape` on `device` from little-endian element bytes.
    pub fn from_raw_buffer(
        data: &[u8],
        dtype: DType,
        shape: &[usize],
        device: &Device,
    ) -> Result<Self> {
        let shape = Shape::from(shape);
        let cpu = crate::cpu_backend::from_raw_bytes(data, dtype, &shape)?;
        let storage = device.storage_from_cpu_storage(cpu)?;
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Validates all `cat` inputs once and returns the concatenated shape.
    fn validate_cat<A: AsRef<Tensor>>(args: &[A], dim: usize) -> Result<Vec<usize>> {
        let arg0 = args[0].as_ref();
        let rank = arg0.rank();
        let device = arg0.device();
        let dtype = arg0.dtype();
        let mut cat_dims = arg0.shape().dims().to_vec();
        cat_dims[dim] = 0;

        for (arg_idx, arg) in args.iter().enumerate() {
            let arg = arg.as_ref();
            if arg.dtype() != dtype {
                Err(Error::DTypeMismatchBinaryOp {
                    lhs: dtype,
                    rhs: arg.dtype(),
                    op: "cat",
                }
                .bt())?
            }
            if !arg.device().same_device(device) {
                Err(Error::DeviceMismatchBinaryOp {
                    lhs: device.location(),
                    rhs: arg.device().location(),
                    op: "cat",
                }
                .bt())?
            }
            if rank != arg.rank() {
                Err(Error::UnexpectedNumberOfDims {
                    expected: rank,
                    got: arg.rank(),
                    shape: arg.shape().clone(),
                }
                .bt())?
            }
            for (dim_idx, (v1, v2)) in arg0.dims().iter().zip(arg.dims().iter()).enumerate() {
                if dim_idx == dim {
                    cat_dims[dim] = cat_dims[dim]
                        .checked_add(*v2)
                        .ok_or_else(|| Error::msg("cat dimension overflow"))?;
                } else if v1 != v2 {
                    Err(Error::ShapeMismatchCat {
                        dim: dim_idx,
                        first_shape: arg0.shape().clone(),
                        n: arg_idx + 1,
                        nth_shape: arg.shape().clone(),
                    }
                    .bt())?
                }
            }
        }
        Ok(cat_dims)
    }

    /// Concatenates tensors along `dim`.
    pub fn cat<A: AsRef<Tensor>, D: Dim>(args: &[A], dim: D) -> Result<Self> {
        if args.is_empty() {
            Err(Error::OpRequiresAtLeastOneTensor { op: "cat" }.bt())?
        }
        let arg0 = args[0].as_ref();
        if args.len() == 1 {
            return Ok(arg0.clone());
        }
        let dim = dim.to_index(arg0.shape(), "cat")?;
        for arg in args {
            arg.as_ref().check_dim(dim, "cat")?;
        }
        let cat_dims = Self::validate_cat(args, dim)?;

        let all_copy2d_compat = args.iter().all(|v| {
            let t = v.as_ref();
            t.is_contiguous() || t.layout().outer_stride_for_dim(dim).is_some()
        });
        if all_copy2d_compat {
            Self::cat_contiguous(args, dim, cat_dims)
        } else if dim == 0 {
            Self::cat0(args, cat_dims)
        } else {
            let transposed: Vec<Tensor> = args
                .iter()
                .map(|a| a.as_ref().transpose(0, dim))
                .collect::<Result<Vec<_>>>()?;
            let mut dims0 = cat_dims;
            dims0.swap(0, dim);
            let cat = Self::cat0(&transposed, dims0)?;
            cat.transpose(0, dim)
        }
    }

    fn cat0<A: AsRef<Tensor>>(args: &[A], cat_dims: Vec<usize>) -> Result<Self> {
        let arg0 = args[0].as_ref();
        let shape = Shape::from(cat_dims);
        let mut storage = arg0.device().alloc_uninit(&shape, arg0.dtype())?;
        let mut offset = 0usize;
        for arg in args {
            let arg = arg.as_ref();
            arg.with_storage(|s| s.copy_strided_src(&mut storage, offset, arg.layout()))?;
            offset += arg.elem_count();
        }
        Ok(Tensor::of_storage(storage, shape))
    }

    fn cat_contiguous<A: AsRef<Tensor>>(
        args: &[A],
        dim: usize,
        cat_dims: Vec<usize>,
    ) -> Result<Self> {
        let arg0 = args[0].as_ref();
        let cat_target_dim_len = cat_dims[dim];
        let block_size: usize = cat_dims.iter().skip(1 + dim).product();
        let shape = Shape::from(cat_dims);
        let mut storage = arg0.device().alloc_uninit(&shape, arg0.dtype())?;
        let mut dst_o = 0;
        for arg in args {
            let arg = arg.as_ref();
            let arg_dims = arg.dims();
            let d1: usize = arg_dims.iter().take(dim).product();
            let d2 = block_size * arg_dims[dim];
            let dst_s = block_size * cat_target_dim_len;
            let src_o = arg.layout().start_offset();
            let src_s = if arg.is_contiguous() {
                d2
            } else {
                arg.layout().outer_stride_for_dim(dim).unwrap_or(d2)
            };
            let copy = crate::backend::Copy2d {
                rows: d1,
                cols: d2,
                src_stride: src_s,
                dst_stride: dst_s,
                src_offset: src_o,
                dst_offset: dst_o,
            };
            arg.with_storage(|s| s.copy2d(&mut storage, copy))?;
            dst_o += d2;
        }
        Ok(Tensor::of_storage(storage, shape))
    }

    /// Copies `src` into `self` along `dim` starting at `offset`, mutating `self` in place.
    pub fn slice_set<D: Dim>(&self, src: &Self, dim: D, offset: usize) -> Result<()> {
        let dim = dim.to_index(self.shape(), "slice-set")?;
        if !self.is_contiguous() || !src.is_contiguous() {
            Err(Error::RequiresContiguous { op: "slice-set" }.bt())?
        }
        if self.same_storage(src) {
            crate::bail!("cannot use slice_set when self and src share their storage")
        }
        self.check_same_device_and_dtype(src, "slice-set")?;
        if self.rank() != src.rank() {
            Err(Error::UnexpectedNumberOfDims {
                expected: self.rank(),
                got: src.rank(),
                shape: self.shape().clone(),
            }
            .bt())?
        }
        for (dim_idx, (&v1, &v2)) in self.dims().iter().zip(src.dims().iter()).enumerate() {
            if dim_idx == dim && v2.checked_add(offset).is_none_or(|end| end > v1) {
                crate::bail!("shape mismatch on target dim, dst: {v1}, src: {v2} + {offset}")
            }
            if dim_idx != dim && v1 != v2 {
                crate::bail!("shape mismatch on dim {dim_idx}, {v1} <> {v2}")
            }
        }
        let block_size: usize = src.dims().iter().skip(1 + dim).product();
        let d1: usize = src.dims().iter().take(dim).product();
        let d2 = block_size * src.dims()[dim];
        let dst_o = self.layout().start_offset() + offset * block_size;
        let src_o = src.layout().start_offset();
        let dst_s = block_size * self.dims()[dim];
        let copy = crate::backend::Copy2d {
            rows: d1,
            cols: d2,
            src_stride: d2,
            dst_stride: dst_s,
            src_offset: src_o,
            dst_offset: dst_o,
        };
        Tensor::with_mut_and_read(self, src, |dst_s_ref, src_s_ref| {
            src_s_ref.copy2d(dst_s_ref, copy)
        })
    }

    pub fn avg_pool2d(&self, sz: usize) -> Result<Self> {
        if sz == 0 {
            bail!("avg_pool2d kernel size must be non-zero")
        }
        let kernel_size = (sz, sz);
        let stride = (sz, sz);
        let (n, c, h, w) = self.shape().dims4()?;
        if h < sz || w < sz {
            bail!("kernel-size {kernel_size:?} is larger than the input size {h},{w}")
        }
        let h_out = (h - sz) / sz + 1;
        let w_out = (w - sz) / sz + 1;
        let storage = self.with_storage(|s| s.avg_pool2d(self.layout(), kernel_size, stride))?;
        Ok(Tensor::of_storage(storage, (n, c, h_out, w_out)))
    }

    pub fn max_pool2d(&self, sz: usize) -> Result<Self> {
        if sz == 0 {
            bail!("max_pool2d kernel size must be non-zero")
        }
        let kernel_size = (sz, sz);
        let stride = (sz, sz);
        let (n, c, h, w) = self.shape().dims4()?;
        if h < sz || w < sz {
            bail!("kernel-size {kernel_size:?} is larger than the input size {h},{w}")
        }
        let h_out = (h - sz) / sz + 1;
        let w_out = (w - sz) / sz + 1;
        let storage = self.with_storage(|s| s.max_pool2d(self.layout(), kernel_size, stride))?;
        Ok(Tensor::of_storage(storage, (n, c, h_out, w_out)))
    }

    pub fn upsample_nearest2d(&self, target_h: usize, target_w: usize) -> Result<Self> {
        let (n, c, _h, _w) = self.shape().dims4()?;
        let storage =
            self.with_storage(|s| s.upsample_nearest2d(self.layout(), target_h, target_w))?;
        Ok(Tensor::of_storage(storage, (n, c, target_h, target_w)))
    }

    fn conv1d_single_group(&self, kernel: &Self, params: &ParamsConv1D) -> Result<Self> {
        let storage = Tensor::with_two_storages(self, kernel, |inp_s, k_s| {
            inp_s.conv1d(self.layout(), k_s, kernel.layout(), params)
        })?;
        Ok(Tensor::of_storage(storage, params.out_dims()))
    }

    pub fn conv1d(
        &self,
        kernel: &Self,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        if groups == 0 || stride == 0 || dilation == 0 {
            bail!(
                "conv1d requires non-zero groups ({groups}), stride ({stride}), dilation ({dilation})"
            )
        }
        let (c_out, c_in_k, k_size) = kernel.shape().dims3()?;
        let (b_size, c_in, l_in) = self.shape().dims3()?;
        if c_in != c_in_k * groups {
            Err(Error::Conv1dInvalidArgs {
                inp_shape: self.shape().clone(),
                k_shape: kernel.shape().clone(),
                padding,
                stride,
                msg: "the number of in-channels on the input doesn't match the kernel size",
            }
            .bt())?
        }
        if !c_out.is_multiple_of(groups) {
            bail!("conv1d out_channels ({c_out}) must be divisible by groups ({groups})")
        }
        let params = ParamsConv1D {
            b_size,
            l_in,
            c_out: c_out / groups,
            c_in: c_in / groups,
            k_size,
            padding,
            stride,
            dilation,
        };
        if groups == 1 {
            self.conv1d_single_group(kernel, &params)
        } else {
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv1d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }

    fn conv_transpose1d_single_group(
        &self,
        kernel: &Self,
        params: &ParamsConvTranspose1D,
    ) -> Result<Self> {
        let storage = Tensor::with_two_storages(self, kernel, |inp_s, k_s| {
            inp_s.conv_transpose1d(self.layout(), k_s, kernel.layout(), params)
        })?;
        Ok(Tensor::of_storage(storage, params.out_dims()))
    }

    pub fn conv_transpose1d(
        &self,
        kernel: &Self,
        padding: usize,
        output_padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        if groups == 0 || stride == 0 || dilation == 0 {
            bail!(
                "conv_transpose1d requires non-zero groups ({groups}), stride ({stride}), dilation ({dilation})"
            )
        }
        let (c_in_k, c_out, k_size) = kernel.shape().dims3()?;
        let (b_size, c_in, l_in) = self.shape().dims3()?;
        if c_in != c_in_k {
            bail!("in_channel mismatch between input ({c_in}) and kernel ({c_in_k})")
        }
        if !c_in.is_multiple_of(groups) {
            bail!("in_channel {c_in} is not divisible by the number of groups")
        }
        let params = ParamsConvTranspose1D {
            b_size,
            l_in,
            k_size,
            c_out,
            c_in: c_in / groups,
            padding,
            output_padding,
            stride,
            dilation,
        };
        if groups == 1 {
            self.conv_transpose1d_single_group(kernel, &params)
        } else {
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv_transpose1d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }

    fn conv2d_single_group(&self, kernel: &Self, params: &ParamsConv2D) -> Result<Self> {
        let storage = Tensor::with_two_storages(self, kernel, |inp_s, k_s| {
            inp_s.conv2d(self.layout(), k_s, kernel.layout(), params)
        })?;
        Ok(Tensor::of_storage(storage, params.out_dims()))
    }

    pub fn conv2d(
        &self,
        kernel: &Self,
        padding: usize,
        stride: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        if groups == 0 || stride == 0 || dilation == 0 {
            bail!(
                "conv2d requires non-zero groups ({groups}), stride ({stride}), dilation ({dilation})"
            )
        }
        let (b_size, c_in, i_h, i_w) = self.shape().dims4()?;
        let (c_out, c_in_k, k_h, k_w) = kernel.shape().dims4()?;
        if c_in != c_in_k * groups {
            bail!(
                "in_channel mismatch between input ({c_in}, groups {groups}) and kernel ({c_in_k})"
            )
        }
        if !c_out.is_multiple_of(groups) {
            bail!("conv2d out_channels ({c_out}) must be divisible by groups ({groups})")
        }
        let params = ParamsConv2D {
            b_size,
            i_h,
            i_w,
            k_h,
            k_w,
            c_out: c_out / groups,
            c_in: c_in / groups,
            padding,
            stride,
            dilation,
        };
        if groups == 1 {
            self.conv2d_single_group(kernel, &params)
        } else {
            let blocks = self.chunk(groups, 1)?;
            let kernel = kernel.chunk(groups, 0)?;
            let blocks = blocks
                .iter()
                .zip(&kernel)
                .map(|(block, kernel)| block.conv2d_single_group(kernel, &params))
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&blocks, 1)
        }
    }
}

impl<S: Into<Shape>> From<(Storage, S)> for Tensor {
    fn from((storage, shape): (Storage, S)) -> Self {
        Tensor::of_storage(storage, shape)
    }
}

impl<T: WithDType> TryFrom<&Tensor> for Vec<T> {
    type Error = Error;
    fn try_from(tensor: &Tensor) -> std::result::Result<Self, Self::Error> {
        tensor.to_vec1::<T>()
    }
}

impl<T: WithDType> TryFrom<&Tensor> for Vec<Vec<T>> {
    type Error = Error;
    fn try_from(tensor: &Tensor) -> std::result::Result<Self, Self::Error> {
        tensor.to_vec2::<T>()
    }
}

impl<T: WithDType> TryFrom<&Tensor> for Vec<Vec<Vec<T>>> {
    type Error = Error;
    fn try_from(tensor: &Tensor) -> std::result::Result<Self, Self::Error> {
        tensor.to_vec3::<T>()
    }
}

impl<T: WithDType> TryFrom<Tensor> for Vec<T> {
    type Error = Error;
    fn try_from(tensor: Tensor) -> std::result::Result<Self, Self::Error> {
        Vec::<T>::try_from(&tensor)
    }
}

impl<T: WithDType> TryFrom<Tensor> for Vec<Vec<T>> {
    type Error = Error;
    fn try_from(tensor: Tensor) -> std::result::Result<Self, Self::Error> {
        Vec::<Vec<T>>::try_from(&tensor)
    }
}

impl<T: WithDType> TryFrom<Tensor> for Vec<Vec<Vec<T>>> {
    type Error = Error;
    fn try_from(tensor: Tensor) -> std::result::Result<Self, Self::Error> {
        Vec::<Vec<Vec<T>>>::try_from(&tensor)
    }
}

impl<T: WithDType> TryFrom<&[T]> for Tensor {
    type Error = Error;
    fn try_from(v: &[T]) -> std::result::Result<Self, Self::Error> {
        Tensor::from_slice(v, v.len(), &Device::Cpu)
    }
}

impl<T: WithDType> TryFrom<Vec<T>> for Tensor {
    type Error = Error;
    fn try_from(v: Vec<T>) -> std::result::Result<Self, Self::Error> {
        let len = v.len();
        Tensor::from_vec(v, len, &Device::Cpu)
    }
}

macro_rules! from_tensor {
    ($typ:ident) => {
        impl TryFrom<&Tensor> for $typ {
            type Error = Error;

            fn try_from(tensor: &Tensor) -> std::result::Result<Self, Self::Error> {
                tensor.to_scalar::<$typ>()
            }
        }

        impl TryFrom<Tensor> for $typ {
            type Error = Error;

            fn try_from(tensor: Tensor) -> std::result::Result<Self, Self::Error> {
                $typ::try_from(&tensor)
            }
        }

        impl TryFrom<$typ> for Tensor {
            type Error = Error;

            fn try_from(v: $typ) -> std::result::Result<Self, Self::Error> {
                Tensor::new(v, &Device::Cpu)
            }
        }
    };
}

from_tensor!(f64);
from_tensor!(f32);
from_tensor!(f16);
from_tensor!(bf16);
from_tensor!(i64);
from_tensor!(i32);
from_tensor!(i16);
from_tensor!(u32);
from_tensor!(u8);
