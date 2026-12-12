//! Open-time weight repacking kernels for the sparse layer: dense four-row tiles
//! ([`PackDenseTiles`]), hyper-connection stream-gate tiles ([`PackStreamGates`]), and NVFP4
//! routed-expert scales ([`ExpertScales`]).

use crate::fused::ops::{
    ExpertScales, ExpertScalesArgs, PackDenseTiles, PackDenseTilesArgs, PackStreamGates,
    PackStreamGatesArgs, SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS,
};
use hlse::kernel::Kernel;
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result};

use super::super::expect_contiguous;

use super::{EXPERTS, Field, Launch, Stage, module_of, shape_of};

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

/// The routed experts' output scales.
pub(super) struct NativeExpertScales;

impl Kernel<ExpertScales> for NativeExpertScales {
    fn launch(&self, a: ExpertScalesArgs<'_>) -> Result<()> {
        const NAME: &str = "expert_scales";
        let shape = shape_of(NAME, a.ranks)?;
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

        // Each expert's gate and up output scales, then the input's and the intermediate's
        // global scales (`pack.cuh`).
        let mut first_out = Tensor::new(&[2 * EXPERTS + 2], DType::F32);
        let mut second_out = Tensor::new(&[EXPERTS], DType::F32);
        Launch::new(Stage::PackScales)
            .read(Field::PackSource, a.first_global)
            .read(Field::PackScales, a.second_global)
            .read(Field::PackInputScale, a.input_scale)
            .read(Field::PackIntermediateScale, a.intermediate_scale)
            .write(Field::PackOutput, &mut first_out)
            .write(Field::PackOutputScales, &mut second_out)
            .run(&module)?;

        *a.first_out_scales = first_out;
        *a.second_out_scales = second_out;
        Ok(())
    }
}
