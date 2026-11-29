//! The conversion of a weight between layouts on its device: [`nn::arrange`] and
//! [`nn::canonical`] of every matrix of a stack as one launch of the gather of runs
//! (`sequence/gather_runs` of `builtin-kernels`), which a derivation of a weight whose partition
//! changes runs between the encoded copies of its sources and its own encoding
//! ([`super::derive`]).
//!
//! A conversion is a gather of equal runs of bytes ([`nn::Runs`]): run `j` of every converted
//! matrix is a run of the same matrix of the input, or zeros where the layout pads. The host
//! states the runs of one matrix once (a few hundred kilobytes for the widest expert matrices)
//! and uploads them to the device; one launch then moves every matrix of the stack, each thread
//! one unit of a run (16, 4 or 1 bytes, the widest that divides the run and both matrices).
//!
//! The kernels are compiled from the built-in package's sources through the process's compile
//! cache and loaded on each device that converts, as the range markers' are
//! (`crate::profiling::markers`). A conversion is ordered on the stream it is launched on; its
//! caller observes its completion before anything reads what it wrote or reuses what it read.

use std::sync::Arc;

use ops::{Arguments, Image, LaunchGrid, Operand};
use platform::{DeviceAllocation, DeviceId, DevicePtr, DeviceRange, Lender, Stream};
use tensor::DType;

use crate::error::{Error, Result};

/// The package whose sources hold the gather of runs.
const PACKAGE: &str = "builtin-kernels";

/// The threads of one block of the gather (eight warps, as its module states).
const THREADS: u64 = 256;

/// The unit widths the gather moves, widest first, each with the entry point that moves it.
const UNITS: [(usize, &str); 3] = [(16, "u128"), (4, "u32"), (1, "u8")];

/// The gather of runs, loaded on one device.
pub(crate) struct Converter {
    device: DeviceId,
    /// The entry points by [`UNITS`], in the same order.
    images: Vec<Arc<Image>>,
}

impl Converter {
    /// The gather of runs of `sources` (the built-in package's kernel sources), compiled through
    /// `compiler` and loaded on `device`.
    ///
    /// # Errors
    ///
    /// When the package holds no gather of runs, a compile job fails, or the device does not
    /// load the module.
    pub(crate) fn new(
        compiler: &crate::modules::kernels::Compiler,
        sources: &ops::compute::Sources,
        device: DeviceId,
    ) -> Result<Self> {
        let file = |path: &'static str| -> Result<compile::File<std::borrow::Cow<'static, str>>> {
            let text = sources
                .file(PACKAGE, &format!("sequence/gather_runs/{path}"))
                .map_err(|error| Error::Invalid(format!("the gather of runs' sources: {error}")))?;
            Ok(compile::File {
                path: path.into(),
                text: text.text.to_string().into(),
            })
        };
        let source = compile::Source::Cuda {
            files: vec![file("build.py")?, file("gather_runs.cu")?],
            module: "build".into(),
        };
        let requests: Vec<(compile::OwnedSource, Vec<compile::OwnedConstant>)> = UNITS
            .iter()
            .map(|(_, function)| {
                (
                    source.clone(),
                    vec![("function".into(), (*function).into())],
                )
            })
            .collect();
        let images = compiler
            .images(device, &requests)
            .map_err(|error| Error::Invalid(format!("compiling the gather of runs: {error:#}")))?;

        Ok(Self { device, images })
    }

    /// Uploads the runs of `runs` to the device, for [`Self::convert`].
    ///
    /// # Errors
    ///
    /// When the device storage cannot be allocated or written.
    pub(crate) fn upload(&self, runs: &nn::Runs, stream: &Stream) -> Result<DeviceRuns> {
        let bytes: Vec<u8> = runs
            .index
            .iter()
            .flat_map(|index| index.to_le_bytes())
            .collect();
        let index = DeviceAllocation::linear(self.device, bytes.len().max(4))?;
        // SAFETY: the allocation holds `bytes.len()` bytes, and the host bytes are read before
        // the call returns (a pageable source makes the copy synchronous with the host).
        unsafe {
            platform::memcpy_async(index.address(), bytes.as_ptr() as u64, bytes.len(), stream)?;
        }
        Ok(DeviceRuns {
            runs: runs.index.len() as u64,
            run: runs.run as u64,
            input: runs.input as u64,
            output: runs.output() as u64,
            index,
        })
    }

    /// Converts `matrices` matrices of `runs` from `source` into `target` on `stream`: matrix `m`
    /// of the input at `source + m * input`, of the output at `target + m * output`.
    ///
    /// # Safety
    ///
    /// `source` holds `matrices` input matrices and `target` as many output matrices on this
    /// converter's device, the two do not overlap, and both and `runs` stay valid until the
    /// stream passes the launch.
    ///
    /// # Errors
    ///
    /// When the launch fails.
    pub(crate) unsafe fn convert(
        &self,
        runs: &DeviceRuns,
        (source, target): (u64, u64),
        matrices: u64,
        stream: &Stream,
    ) -> Result<()> {
        // The widest unit that divides every run and both matrices, so every unit is aligned
        // wherever the allocations are (each at least 256-byte aligned).
        let (position, (unit, _)) = UNITS
            .iter()
            .enumerate()
            .find(|(_, (unit, _))| {
                [runs.run, runs.input, runs.output, source, target]
                    .iter()
                    .all(|bytes| bytes % *unit as u64 == 0)
            })
            .ok_or_else(|| Error::Invariant("every run is whole bytes".into()))?;
        let units = matrices * runs.runs * (runs.run / *unit as u64);
        if units == 0 {
            return Ok(());
        }

        // The launch's operands, each leased for the launch from a lender of this call: the
        // caller keeps the three ranges mapped until the stream passes the launch, and no capture
        // is in progress, so no recording holds a lease past it.
        let lender = Lender::new();
        let operand = |address: u64, bytes: u64| -> Result<Operand> {
            let range = DeviceRange::new(DevicePtr::from_address(address), bytes as usize);
            // SAFETY: as above; the leases drop with this call.
            let lease = unsafe { lender.lease(range) };
            Ok(Operand::leased(&lease, DType::U8, &[bytes])?)
        };
        let index = operand(runs.index.address(), runs.runs * 4)?;
        let source = operand(source, runs.input * matrices)?;
        let target = operand(target, runs.output * matrices)?;
        let mut arguments = Arguments::new("gather_runs");
        arguments
            .pointer("index", &index)
            .pointer("source", &source)
            .pointer("target", &target)
            .i64("runs", runs.runs as i64)
            .i64("run_bytes", runs.run as i64)
            .i64("input", runs.input as i64)
            .i64("output", runs.output as i64)
            .i64("matrices", matrices as i64);
        self.images[position].launch(
            LaunchGrid::covering(units, THREADS)?,
            &mut arguments,
            stream,
        )?;
        Ok(())
    }
}

/// The runs of one matrix's conversion on a device ([`Converter::upload`]).
pub(crate) struct DeviceRuns {
    /// The runs of one converted matrix.
    runs: u64,
    /// The bytes of a run.
    run: u64,
    /// The bytes of one input and one output matrix.
    input: u64,
    output: u64,
    /// Each output run's input run, `u32` each, [`nn::Runs::ZERO`] for zeros.
    index: DeviceAllocation,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gather of runs on a GPU gives the bytes [`nn::arrange`] and [`nn::canonical`] give on
    /// the host, for every layout a weight is held in (padded to the products' tiles among them),
    /// each element width a weight is stored in and padded shapes, over a stack of matrices: a
    /// weight converted on its device is bit-exact with one a load arranges.
    #[test]
    #[ignore = "requires a GPU and the compile environment"]
    fn the_device_converts_every_layout_as_the_host_does() {
        let device = DeviceId(0);
        let mut launch = testkit::serving::launch();
        launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
        let compiler = crate::modules::kernels::start(&launch, false)
            .unwrap()
            .expect("a start of devices makes a compiler");
        let sources = crate::modules::sources(&launch.engine_config.builtins, None, None).unwrap();
        let converter = Converter::new(&compiler, &sources, device).unwrap();
        let stream = Stream::new(device).unwrap();

        let rows = [
            nn::Rows::Stored,
            nn::Rows::Shuffled { gated: false },
            nn::Rows::Shuffled { gated: true },
        ];
        let tiles = [
            nn::Tiles::RowMajor,
            nn::Tiles::BlockMajorK,
            nn::Tiles::Swizzled,
        ];
        let matrices = 3;
        // Each layout unpadded and padded to the products' tiles, as tensor-split expert stacks
        // are held.
        for layout in rows
            .iter()
            .flat_map(|rows| tiles.iter().map(|tiles| nn::Layout::new(*rows, *tiles)))
            .flat_map(|layout| [layout, layout.padded(128, 1), layout.padded(1, 64)])
        {
            for &(r, c) in &[(32, 64), (160, 6), (128, 192), (96, 384), (256, 2048)] {
                if nn::check_arrange("", &[r, c], layout).is_err() {
                    continue;
                }
                for element in [1, 2, 4] {
                    let shape = [matrices, r, c];
                    let plain: Vec<u8> = (0..matrices * r * c * element)
                        .map(|byte| (byte * 7 % 251) as u8)
                        .collect();
                    let held = nn::arrange(&plain, &shape, element, layout).unwrap();

                    let arranged = convert(
                        &converter,
                        &stream,
                        &nn::arrange_runs(r, c, element, layout).unwrap(),
                        &plain,
                        matrices,
                    );
                    assert!(arranged == held, "{layout} {r}x{c}x{element}: arranged");
                    let canonical = convert(
                        &converter,
                        &stream,
                        &nn::canonical_runs(r, c, element, layout).unwrap(),
                        &held,
                        matrices,
                    );
                    assert!(canonical == plain, "{layout} {r}x{c}x{element}: canonical");
                }
            }
        }
    }

    /// `input`, `matrices` input matrices of `runs`, converted on the device.
    fn convert(
        converter: &Converter,
        stream: &Stream,
        runs: &nn::Runs,
        input: &[u8],
        matrices: usize,
    ) -> Vec<u8> {
        let device = DeviceId(0);
        let output = runs.output() * matrices;
        let runs = converter.upload(runs, stream).unwrap();
        let source = DeviceAllocation::linear(device, input.len()).unwrap();
        let target = DeviceAllocation::linear(device, output).unwrap();
        let mut read = vec![0xAA_u8; output];
        // SAFETY: each copy and the launch stay within the allocations, which outlive the
        // stream's synchronization below.
        unsafe {
            platform::memcpy_async(source.address(), input.as_ptr() as u64, input.len(), stream)
                .unwrap();
            converter
                .convert(
                    &runs,
                    (source.address(), target.address()),
                    matrices as u64,
                    stream,
                )
                .unwrap();
            platform::memcpy_async(read.as_mut_ptr() as u64, target.address(), output, stream)
                .unwrap();
        }
        stream.synchronize().unwrap();
        read
    }
}
