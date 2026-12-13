//! The conversion of a weight between layouts on its device: [`weights::arrange`] and
//! [`weights::canonical`] of every matrix of a stack as one launch of the gather of runs
//! (`sequence/gather_runs` of `builtin-kernels`), which a derivation of a weight whose partition
//! changes runs between the encoded copies of its sources and its own encoding
//! ([`crate::storage::derive`]).
//!
//! A conversion is a gather of equal runs of bytes ([`weights::Runs`]): run `j` of every converted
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
use platform::{Background, DeviceId, Lease, Stream};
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
        background: &Background,
        compiler: &crate::modules::kernels::Compiler,
        sources: &ops::compute::Sources,
        device: DeviceId,
    ) -> Result<Self> {
        let file = |path: &'static str| -> Result<builder::File<String>> {
            let text = sources
                .file(PACKAGE, &format!("sequence/gather_runs/{path}"))
                .map_err(|error| Error::Invalid(format!("the gather of runs' sources: {error}")))?;
            Ok(builder::File {
                path: path.to_owned(),
                text: text.text.to_string(),
            })
        };
        let source = hlse::compute::Source::Cuda {
            files: vec![file("build.py")?, file("gather_runs.cu")?],
            module: "build".to_owned(),
        };
        let variants: Vec<_> = UNITS
            .iter()
            .map(|(_, function)| vec![("function".to_owned(), (*function).into())])
            .collect();
        let images = compiler
            .images(background, device, &source, &variants)
            .map_err(|error| Error::Invalid(format!("compiling the gather of runs: {error:#}")))?;

        Ok(Self { images })
    }

    /// The device bytes the index of `runs` takes ([`Self::upload`]): a `u32` per run.
    pub(crate) fn index_bytes(runs: &weights::Runs) -> u64 {
        (runs.index.len() as u64 * 4).max(4)
    }

    /// Queues the asynchronous host-to-device copy of `runs` into `index` on `stream` without
    /// waiting, returning both the [`DeviceRuns`] view and any recording copy event so callers
    /// uploading multiple run tables can join them into a single wait.
    pub(crate) fn upload_async(
        &self,
        background: &Background,
        runs: &weights::Runs,
        index: &Lease,
        stream: &Stream,
    ) -> Result<(DeviceRuns, Option<platform::Event<platform::Recording>>)> {
        let byte_len = runs.index.len() as u64 * 4;
        let to = index.slice(0, byte_len)?;
        let pending = if !runs.index.is_empty() {
            #[cfg(target_endian = "little")]
            {
                let bytes: &[u8] = bytemuck::cast_slice(&runs.index);
                Some(platform::copy_from_host(background, &to, bytes, stream)?)
            }
            #[cfg(not(target_endian = "little"))]
            {
                let bytes: Vec<u8> = runs
                    .index
                    .iter()
                    .flat_map(|index| index.to_le_bytes())
                    .collect();
                Some(platform::copy_from_host(&to, &bytes, stream)?)
            }
        } else {
            None
        };
        let max_run_end = runs
            .index
            .iter()
            .filter(|&&slot| slot != weights::Runs::ZERO)
            .copied()
            .max()
            .map_or(0, |slot| (u64::from(slot) + 1) * runs.run as u64);
        Ok((
            DeviceRuns {
                runs: runs.index.len() as u64,
                run: runs.run as u64,
                input: runs.input as u64,
                output: runs.output() as u64,
                max_run_end,
                index: to,
            },
            pending,
        ))
    }

    /// Writes the runs of `runs` into `index`, device storage of at least
    /// [`Self::index_bytes`] the caller holds while the conversions it is given to run, for
    /// [`Self::convert`].
    ///
    /// # Errors
    ///
    /// When `index` is shorter than the runs' index or the copy fails.
    #[cfg(test)]
    pub(crate) fn upload(
        &self,
        background: &Background,
        runs: &weights::Runs,
        index: &Lease,
        stream: &Stream,
    ) -> Result<DeviceRuns> {
        let (device_runs, pending) = self.upload_async(background, runs, index, stream)?;
        if let Some(event) = pending {
            event.wait()?;
        }
        Ok(device_runs)
    }

    /// Converts `matrices` matrices of `runs` from `source` into `target` on `stream`: matrix `m`
    /// of the input at `source + m * input`, of the output at `target + m * output`.
    ///
    /// The caller ensures `source` and `target` do not overlap and stay valid until `stream`
    /// passes the launch.
    ///
    /// # Errors
    ///
    /// When either lease is shorter than the matrices converted or the launch fails.
    pub(crate) fn convert(
        &self,
        runs: &DeviceRuns,
        (source, target): (&Lease, &Lease),
        matrices: u64,
        stream: &Stream,
    ) -> Result<()> {
        // The widest unit that divides every run and both matrices, so every unit is aligned
        // wherever the allocations are (each at least 256-byte aligned).
        let (position, (unit, _)) = UNITS
            .iter()
            .enumerate()
            .find(|(_, (unit, _))| {
                [
                    runs.run,
                    runs.input,
                    runs.output,
                    source.address(),
                    target.address(),
                ]
                .iter()
                .all(|bytes| bytes % *unit as u64 == 0)
            })
            .ok_or_else(|| Error::Invariant("every run is whole bytes".into()))?;
        let units = matrices * runs.runs * (runs.run / *unit as u64);
        if units == 0 {
            return Ok(());
        }

        let required_source = if runs.max_run_end == 0 {
            0
        } else {
            (matrices - 1)
                .checked_mul(runs.input)
                .and_then(|base| base.checked_add(runs.max_run_end))
                .ok_or_else(|| Error::Invariant("gather source span overflows u64".into()))?
        };
        if source.bytes() < required_source {
            return Err(Error::Invalid(format!(
                "gather source lease ({} bytes) is shorter than required {required_source} bytes",
                source.bytes()
            )));
        }
        let source_bytes = source.bytes();
        let index = Operand::leased(&runs.index, DType::U8, &[runs.runs * 4])?;
        let target_bytes = runs.output * matrices;
        let source = Operand::leased(&source.slice(0, source_bytes)?, DType::U8, &[source_bytes])?;
        let target = Operand::leased(&target.slice(0, target_bytes)?, DType::U8, &[target_bytes])?;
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
    /// The bytes of one input matrix stride and one output matrix.
    input: u64,
    output: u64,
    /// One byte past the highest input run read by matrix 0 (`0` if every run is `ZERO`).
    max_run_end: u64,
    /// Each output run's input run, `u32` each, [`weights::Runs::ZERO`] for zeros, in device storage
    /// retained by this lease.
    index: Lease,
}

#[cfg(test)]
mod tests {
    use platform::DeviceAllocation;

    use super::*;

    /// The gather of runs on a GPU gives the bytes [`weights::arrange`] and [`weights::canonical`] give on
    /// the host, for every layout a weight is held in (padded to the products' tiles among them),
    /// each element width a weight is stored in and padded shapes, over a stack of matrices: a
    /// weight converted on its device is bit-exact with one a load arranges.
    #[test]
    #[ignore = "[hw:gpu1] requires a GPU and the compile environment"]
    fn the_device_converts_every_layout_as_the_host_does() {
        platform::background::run(platform::Admission::Immediate, |background| {
            let device = DeviceId(0);
            let mut launch = testkit::serving::launch();
            launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
            let source_scope = ops::SourceScope::new();
            let _source_guard = source_scope.enter();
            let builder_cfg = launch.engine_config.builder.clone();
            let compiler =
                crate::modules::kernels::start_in(&source_scope, &launch, false, move || {
                    crate::modules::kernels::environment(&builder_cfg)
                })
                .unwrap()
                .expect("a start of devices makes a compiler");
            let sources =
                crate::modules::sources(&launch.engine_config.builtins, None, None).unwrap();
            let converter = Converter::new(background, &compiler, &sources, device).unwrap();
            let stream = Stream::with_least_priority(device).unwrap();

            let rows = [
                weights::Rows::Stored,
                weights::Rows::Shuffled { gated: false },
                weights::Rows::Shuffled { gated: true },
            ];
            let tiles = [
                weights::Tiles::RowMajor,
                weights::Tiles::BlockMajorK,
                weights::Tiles::Swizzled,
            ];
            let matrices = 3;
            // Each layout unpadded and padded to the products' tiles, as tensor-split expert stacks
            // are held.
            for layout in rows
                .iter()
                .flat_map(|rows| {
                    tiles
                        .iter()
                        .map(|tiles| weights::Layout::new(*rows, *tiles))
                })
                .flat_map(|layout| [layout, layout.padded(128, 1), layout.padded(1, 64)])
            {
                for &(r, c) in &[(32, 64), (160, 6), (128, 192), (96, 384), (256, 2048)] {
                    if weights::check_arrange("", &[r, c], layout).is_err() {
                        continue;
                    }
                    for element in [1, 2, 4] {
                        let shape = [matrices, r, c];
                        let plain: Vec<u8> = (0..matrices * r * c * element)
                            .map(|byte| (byte * 7 % 251) as u8)
                            .collect();
                        let held = weights::arrange(&plain, &shape, element, layout).unwrap();

                        let arranged = convert(
                            background,
                            &converter,
                            &stream,
                            &weights::arrange_runs(r, c, element, layout).unwrap(),
                            &plain,
                            matrices,
                        );
                        assert!(arranged == held, "{layout} {r}x{c}x{element}: arranged");
                        let canonical = convert(
                            background,
                            &converter,
                            &stream,
                            &weights::canonical_runs(r, c, element, layout).unwrap(),
                            &held,
                            matrices,
                        );
                        assert!(canonical == plain, "{layout} {r}x{c}x{element}: canonical");
                    }
                }
            }
        });
    }

    /// `input`, `matrices` input matrices of `runs`, converted on the device.
    fn convert(
        background: &Background,
        converter: &Converter,
        stream: &Stream,
        runs: &weights::Runs,
        input: &[u8],
        matrices: usize,
    ) -> Vec<u8> {
        let device = DeviceId(0);
        let output = runs.output() * matrices;
        let index = Arc::new(
            DeviceAllocation::linear(background, device, Converter::index_bytes(runs) as usize)
                .unwrap(),
        );
        let index = index.lease();
        let runs = converter.upload(background, runs, &index, stream).unwrap();
        let source =
            Arc::new(DeviceAllocation::linear(background, device, input.len().max(4)).unwrap());
        let target = Arc::new(DeviceAllocation::linear(background, device, output.max(4)).unwrap());
        let mut read = vec![0xAA_u8; output];
        if !input.is_empty() {
            let to = source.lease().slice(0, input.len() as u64).unwrap();
            platform::copy_from_host(background, &to, input, stream)
                .unwrap()
                .wait()
                .unwrap();
        }
        let source_lease = source.lease();
        let target_lease = target.lease();
        converter
            .convert(
                &runs,
                (&source_lease, &target_lease),
                matrices as u64,
                stream,
            )
            .unwrap();
        if output > 0 {
            let from = target.lease().slice(0, output as u64).unwrap();
            platform::copy_to_host(background, &mut read, &from, stream).unwrap();
        }
        stream.synchronize().unwrap();
        read
    }
}
