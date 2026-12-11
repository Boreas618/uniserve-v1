//! Open-time weight repacking kernels for the sparse layer: dense four-row tiles
//! ([`PackDenseTiles`]), hyper-connection stream-gate tiles ([`PackStreamGates`]), and NVFP4
//! routed-expert tiles and scales ([`PackExperts`]).

use crate::fused::ops::{
    PackDenseTiles, PackDenseTilesArgs, PackExperts, PackExpertsArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS,
};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use super::super::expect_contiguous;

use super::{EXPERTS, Field, Launch, Stage, expert_segments, module_of, shape_of};

/// The four-row tiles of a dense weight.
pub(super) struct NativePackDenseTiles;

impl Kernel<PackDenseTiles> for NativePackDenseTiles {
    fn launch(&self, a: PackDenseTilesArgs<'_>) -> Result<()> {
        let [columns, inner] = a.weight.shape()[..] else {
            return Err(Error::new(format!(
                "pack_dense_tiles: a weight of {:?}, [columns, inner] expected",
                a.weight.shape()
            )));
        };
        expect_contiguous(
            "pack_dense_tiles",
            "weight",
            a.weight,
            &[columns, inner],
            DType::Bf16,
        )?;
        if !inner.is_multiple_of(8) {
            return Err(Error::new(format!(
                "pack_dense_tiles: an inner dimension of {inner}, a multiple of 8 expected"
            )));
        }
        let module = module_of(shape_of("pack_dense_tiles", a.ranks)?)?;
        let bytes = columns.div_ceil(16) * 8 * inner.div_ceil(128) * 512;
        let mut out = Tensor::new(&[bytes], DType::U8);
        Launch::new(Stage::PackDense)
            .read(Field::PackSource, a.weight)
            .write(Field::PackTiles, &mut out)
            .integer(Field::PackRows, columns)
            .integer(Field::PackColumns, inner)
            .run(&module)?;
        *a.out = out;
        Ok(())
    }
}

/// The four-row tiles of a hyper-connection's up projection.
pub(super) struct NativePackStreamGates;

impl Kernel<PackStreamGates> for NativePackStreamGates {
    fn launch(&self, a: PackStreamGatesArgs<'_>) -> Result<()> {
        let shape = [SPARSE_STREAMS * SPARSE_HIDDEN, SPARSE_GATE_RANK];
        expect_contiguous(
            "pack_stream_gates",
            "up projection",
            a.up,
            &shape,
            DType::Bf16,
        )?;
        let module = module_of(shape_of("pack_stream_gates", a.ranks)?)?;
        let mut out = Tensor::new(&[shape[0] * shape[1] * 2], DType::U8);
        Launch::new(Stage::PackStreamGates)
            .read(Field::PackSource, a.up)
            .write(Field::PackTiles, &mut out)
            .run(&module)?;
        *a.out = out;
        Ok(())
    }
}

/// The routed experts' tiles and scales.
pub(super) struct NativePackExperts;

impl Kernel<PackExperts> for NativePackExperts {
    fn launch(&self, a: PackExpertsArgs<'_>) -> Result<()> {
        const NAME: &str = "pack_experts";
        let shape = shape_of(NAME, a.ranks)?;
        let segments = expert_segments(shape);
        // The stacks pad the rank's columns to a multiple of 64 (`Nvfp4FusedMoe`'s layouts): an
        // expert's gate and up rows to whole 128-row segments, its down rows to whole 64-value
        // steps. The repacks keep that padding zero.
        let padded = 64 * segments;
        let first_rows = 2 * padded;
        expect_contiguous(
            NAME,
            "first products",
            a.first,
            &[EXPERTS, first_rows, SPARSE_HIDDEN / 2],
            DType::U8,
        )?;
        expect_contiguous(
            NAME,
            "first scales",
            a.first_scales,
            &[
                EXPERTS,
                first_rows,
                (SPARSE_HIDDEN / 16).next_multiple_of(4),
            ],
            DType::Fp8,
        )?;
        expect_contiguous(
            NAME,
            "second products",
            a.second,
            &[EXPERTS, SPARSE_HIDDEN, padded / 2],
            DType::U8,
        )?;
        expect_contiguous(
            NAME,
            "second scales",
            a.second_scales,
            &[EXPERTS, SPARSE_HIDDEN, padded / 16],
            DType::Fp8,
        )?;
        expect_contiguous(
            NAME,
            "first weight scales",
            a.first_global,
            &[2, EXPERTS],
            DType::F32,
        )?;
        expect_contiguous(
            NAME,
            "second weight scales",
            a.second_global,
            &[EXPERTS],
            DType::F32,
        )?;
        expect_contiguous(NAME, "input scale", a.input_scale, &[1], DType::F32)?;
        expect_contiguous(
            NAME,
            "intermediate scale",
            a.intermediate_scale,
            &[1],
            DType::F32,
        )?;
        let module = module_of(shape)?;

        // Dedicated temporary scratch for repacked FP4 values + swizzled scales in both
        // `PackSecond` and `PackFirst` so neither stage aliases the output `first_stream`.
        let first_scratch =
            EXPERTS * (2 * shape.columns * SPARSE_HIDDEN / 2 + first_rows * SPARSE_HIDDEN / 16);
        let second_scratch = EXPERTS * (SPARSE_HIDDEN * padded / 2 + SPARSE_HIDDEN * padded / 16);
        let mut pack_scratch = Tensor::temporary(&[first_scratch.max(second_scratch)], DType::U8);

        // The first products' tiles (`[512, segments, 10, 18432]`) and their streaming layout
        // (`[512, segments, 184320]`); the second products' tiles, `[512, 20, 128 · padded · 9 / 16]`
        // (128 rows of `padded` FP4 values and their E4M3 scales).
        let mut first_tiles = Tensor::new(&[EXPERTS * segments * 10 * 18432], DType::U8);
        let mut first_stream = Tensor::new(&[EXPERTS * segments * 184_320], DType::U8);
        let mut second_tiles = Tensor::new(&[EXPERTS * 20 * (128 * padded * 9 / 16)], DType::U8);
        Launch::new(Stage::PackSecond)
            .read(Field::PackSource, a.second)
            .read(Field::PackScales, a.second_scales)
            .write(Field::PackTiles, &mut second_tiles)
            .write(Field::PackScratch, &mut pack_scratch)
            .run(&module)?;
        Launch::new(Stage::PackFirst)
            .read(Field::PackSource, a.first)
            .read(Field::PackScales, a.first_scales)
            .write(Field::PackTiles, &mut first_tiles)
            .write(Field::PackStream, &mut first_stream)
            .write(Field::PackScratch, &mut pack_scratch)
            .run(&module)?;
        drop(pack_scratch);

        let mut first_out = Tensor::new(&[EXPERTS + 2], DType::F32);
        let mut second_out = Tensor::new(&[EXPERTS], DType::F32);
        Launch::new(Stage::PackScales)
            .read(Field::PackSource, a.first_global)
            .read(Field::PackScales, a.second_global)
            .read(Field::PackInputScale, a.input_scale)
            .read(Field::PackIntermediateScale, a.intermediate_scale)
            .write(Field::PackOutput, &mut first_out)
            .write(Field::PackOutputScales, &mut second_out)
            .run(&module)?;

        *a.first_tiles = first_tiles;
        *a.first_stream = first_stream;
        *a.second_tiles = second_tiles;
        *a.first_out_scales = first_out;
        *a.second_out_scales = second_out;
        Ok(())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use crate::fused::ops::SparseShape;
    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};

    use super::*;

    type RecordedLaunches = Arc<Mutex<Vec<([u64; 3], Vec<Argument>)>>>;

    struct MockPackCompute {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, DType)>,
        launches: RecordedLaunches,
    }

    impl MockPackCompute {
        fn new() -> (Self, RecordedLaunches) {
            let launches = Arc::new(Mutex::new(Vec::new()));
            let dispatcher = Self {
                next_handle: 1,
                tensors: BTreeMap::new(),
                launches: Arc::clone(&launches),
            };
            (dispatcher, launches)
        }

        fn insert(&mut self, shape: Vec<u64>, dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            self.tensors.insert(id, (shape, dtype));
            id
        }

        fn strides_of(shape: &[u64]) -> Vec<u64> {
            let mut strides = vec![0; shape.len()];
            let mut stride = 1_u64;
            for (axis, &extent) in shape.iter().enumerate().rev() {
                strides[axis] = stride;
                stride *= extent;
            }
            strides
        }
    }

    impl Dispatcher for MockPackCompute {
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
                    Some("strides") => output(&Self::strides_of(&self.tensors[&handle].0)),
                    Some("dtype") => output(&abi::dtype_code(self.tensors[&handle].1)),
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("tensor_new" | "tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let id = self.insert(shape, dtype);
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches
                            .lock()
                            .map_err(|_| Error::new("mock launch log poisoned"))?
                            .push((grid, args));
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(u32::MAX),
                other => Err(Error::new(format!("unexpected startup service {other}"))),
            }
        }
    }

    #[test]
    fn pack_experts_uses_dedicated_scratch_and_never_aliases_first_stream() -> Result<()> {
        let (dispatcher, launches) = MockPackCompute::new();
        let (_, handles) = test_objects::scope(Box::new(dispatcher), || -> Result<_> {
            let shape = SparseShape::of_ranks(4)
                .ok_or_else(|| Error::new("TP4 sparse shape unavailable"))?;
            let segments = expert_segments(shape);
            let padded = 64 * segments;
            let first_rows = 2 * padded;
            let first = Tensor::new(&[EXPERTS, first_rows, SPARSE_HIDDEN / 2], DType::U8);
            let first_scales = Tensor::new(
                &[
                    EXPERTS,
                    first_rows,
                    (SPARSE_HIDDEN / 16).next_multiple_of(4),
                ],
                DType::Fp8,
            );
            let second = Tensor::new(&[EXPERTS, SPARSE_HIDDEN, padded / 2], DType::U8);
            let second_scales = Tensor::new(&[EXPERTS, SPARSE_HIDDEN, padded / 16], DType::Fp8);
            let first_global = Tensor::new(&[2, EXPERTS], DType::F32);
            let second_global = Tensor::new(&[EXPERTS], DType::F32);
            let input_scale = Tensor::new(&[1], DType::F32);
            let intermediate_scale = Tensor::new(&[1], DType::F32);
            let mut first_tiles = Tensor::unbound();
            let mut first_stream = Tensor::unbound();
            let mut second_tiles = Tensor::unbound();
            let mut first_out_scales = Tensor::unbound();
            let mut second_out_scales = Tensor::unbound();

            NativePackExperts.launch(PackExpertsArgs {
                first: &first,
                first_scales: &first_scales,
                second: &second,
                second_scales: &second_scales,
                first_global: &first_global,
                second_global: &second_global,
                input_scale: &input_scale,
                intermediate_scale: &intermediate_scale,
                ranks: 4,
                first_tiles: &mut first_tiles,
                first_stream: &mut first_stream,
                second_tiles: &mut second_tiles,
                first_out_scales: &mut first_out_scales,
                second_out_scales: &mut second_out_scales,
            })?;
            Ok((
                first_tiles.handle(),
                first_stream.handle(),
                second_tiles.handle(),
            ))
        });

        let (first_tiles, first_stream, second_tiles) = handles?;
        let recorded = launches
            .lock()
            .map_err(|_| Error::new("mock launch log poisoned"))?;
        assert_eq!(recorded.len(), 3);

        // Launch 0 (PackSecond): writes second_tiles and dedicated pack_scratch; never touches
        // first_stream (`Field::PackStream` is null 0).
        let pack_second = &recorded[0].1;
        assert_eq!(
            pack_second[Field::Stage as usize],
            Argument::Integer(Stage::PackSecond as i128)
        );
        assert_eq!(
            pack_second[Field::PackTiles as usize],
            Argument::Write(second_tiles)
        );
        assert_eq!(
            pack_second[Field::PackStream as usize],
            Argument::Integer(0)
        );
        let Argument::Write(scratch_handle) = pack_second[Field::PackScratch as usize] else {
            return Err(Error::new("expected Write(pack_scratch) in PackSecond"));
        };
        assert_ne!(scratch_handle, first_stream);
        assert_ne!(scratch_handle, first_tiles);
        assert_ne!(scratch_handle, second_tiles);

        // Launch 1 (PackFirst): uses the same dedicated pack_scratch and writes final output to
        // first_stream without aliasing.
        let pack_first = &recorded[1].1;
        assert_eq!(
            pack_first[Field::Stage as usize],
            Argument::Integer(Stage::PackFirst as i128)
        );
        assert_eq!(
            pack_first[Field::PackTiles as usize],
            Argument::Write(first_tiles)
        );
        assert_eq!(
            pack_first[Field::PackStream as usize],
            Argument::Write(first_stream)
        );
        assert_eq!(
            pack_first[Field::PackScratch as usize],
            Argument::Write(scratch_handle)
        );
        Ok(())
    }
}
