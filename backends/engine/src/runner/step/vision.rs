//! Vision image encoding integrated into [`super::StepRunner`].
//!
//! Replaces the standalone `VisionRunner` with a single image-encoding capability attached
//! directly to `StepRunner`, invoking `PackageModel::encode_image` and writing features + rotary
//! coordinates into the rank's content-keyed encoder output region.

use std::borrow::Cow;
use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use nn::capability::PatchFormat;
use platform::Stream;
use tensor::{DType, Tensor};

use crate::batch::{Batch, BatchOutput, MediaRow, StepMode, TimingCounters};
use crate::error::{Error, Result};
use crate::memory::buffers::{BufferMemory, UNIT_BYTES};
use crate::memory::tables::BlockTables;
use crate::package::PackageModel;
use crate::runner::buckets::Bucket;
use crate::runner::graphs::Graphs;
use crate::runner::model::Images;
use crate::runner::{DeviceCopy, address, element_bytes, issue, performed, refused, settle};

const COORDINATE_BYTES: u64 = 4;
const ENTRIES: u64 = 8;

/// Vision-encoding state attached to a [`super::StepRunner`] when the loaded model declares a
/// content-keyed image context.
pub(crate) struct VisionState {
    pub(crate) memory: Arc<BufferMemory>,
    pub(crate) class: u8,
    pub(crate) rows: u32,
    pub(crate) grids: Vec<(Bucket, [u32; 3])>,
    pub(crate) grid: Cell<[u32; 3]>,
    pub(crate) threads: NonZeroUsize,
}

impl Clone for VisionState {
    fn clone(&self) -> Self {
        Self {
            memory: Arc::clone(&self.memory),
            class: self.class,
            rows: self.rows,
            grids: self.grids.clone(),
            grid: Cell::new(self.grid.get()),
            threads: self.threads,
        }
    }
}

type SizedImage = (Arc<[u8]>, (u32, u32), [u32; 3], u64);

pub(crate) fn feature_bytes(model: &PackageModel) -> u32 {
    let Some(vision) = model.images() else {
        return 0;
    };
    let element = ops::abi::bytes(model.dtype()).unwrap_or(0);
    let bytes =
        u64::from(model.hidden()) * element + u64::from(vision.position_axes()) * COORDINATE_BYTES;
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

pub(crate) fn output_bytes(model: &PackageModel, rows: u32) -> Result<u64> {
    let rows = bound(tower(model)?, rows)?;
    Ok(u64::from(rows) * u64::from(feature_bytes(model)))
}

pub(crate) fn region_units(model: &PackageModel, rows: u32) -> Result<u32> {
    let units = output_bytes(model, rows)?.div_ceil(UNIT_BYTES) * ENTRIES;
    u32::try_from(units).map_err(|_| {
        Error::Invalid(format!(
            "a region of {units} units of encoder outputs is more than a session numbers"
        ))
    })
}

pub(crate) fn input_bytes(model: &PackageModel, rows: u32) -> Result<u64> {
    let vision = tower(model)?;
    patch_bytes(&vision.patch_format(), grid(vision, bound(vision, rows)?)?)
}

pub(crate) fn captured(model: &PackageModel, rows: u32) -> Result<Vec<Bucket>> {
    let grids = ladder(tower(model)?, rows)?;
    Ok(grids.into_iter().map(|(bucket, _)| bucket).collect())
}

impl VisionState {
    pub(crate) fn new(
        model: &PackageModel,
        memory: Arc<BufferMemory>,
        class: u8,
        rows: u32,
        threads: NonZeroUsize,
    ) -> Result<Self> {
        let vision = tower(model)?;
        let rows = bound(vision, rows)?;
        let grids = ladder(vision, rows)?;
        let largest = grid(vision, rows)?;

        let from = |start| -> Result<Vec<i32>> {
            Ok(vision
                .image_positions(largest, start)?
                .flatten_all()?
                .to_vec1()?)
        };
        let (zero, one) = (from(0)?, from(1)?);
        if zero.len() != one.len() || zero.iter().zip(&one).any(|(at, moved)| moved - at != 1) {
            return Err(Error::Invalid(
                "the vision tower's rotary coordinates of a block do not move with the position \
                 it starts at"
                    .into(),
            ));
        }

        Ok(Self {
            memory,
            class,
            rows,
            grids,
            grid: Cell::new(largest),
            threads,
        })
    }

    pub(crate) fn captured_grid(&self, bucket: &Bucket) -> Option<[u32; 3]> {
        self.grids
            .iter()
            .find(|(captured, _)| captured == bucket)
            .map(|(_, grid)| *grid)
    }

    pub(crate) fn grid_of(&self, bucket: &Bucket) -> Result<[u32; 3]> {
        let prepared = self.grid.get();
        if bucket_of(prepared)? == *bucket {
            return Ok(prepared);
        }
        self.captured_grid(bucket).ok_or_else(|| {
            Error::Invariant(format!(
                "bucket {bucket} is neither the one of the image grid {prepared:?} being \
                 encoded nor one the runner states"
            ))
        })
    }

    pub(crate) fn forward(
        &self,
        model: &PackageModel,
        graphs: &Graphs,
        bucket: &Bucket,
    ) -> Result<Vec<Tensor>> {
        let vision = tower(model)?;
        let grid = self.grid_of(bucket)?;
        let format = vision.patch_format();
        let pixels = graphs.input(
            0,
            (bucket.tokens as usize, format.width() as usize),
            format.dtype,
        )?;
        let rows = vision.image_rows(grid)? as usize;
        let device = graphs.device();

        // SAFETY: the tower writes every element of `features` before anything reads them.
        let features =
            unsafe { Tensor::empty((rows, model.hidden() as usize), model.dtype(), &device) }?;
        model.encode_image(grid, &pixels, &features)?;

        let coordinates = vision
            .image_positions(grid, 0)?
            .t()?
            .contiguous()?
            .to_device(&device)?;
        Ok(vec![features, coordinates])
    }

    fn size(
        &self,
        model: &PackageModel,
        row: &MediaRow,
        tables: &BlockTables,
    ) -> Result<std::result::Result<SizedImage, String>> {
        let (Some(image), [position], 0) = (&row.image, row.results.as_slice(), row.reads) else {
            return Err(Error::Invalid(format!(
                "request {} is encoded with no image or unexpected results",
                row.request.0
            )));
        };

        let read = || -> std::result::Result<_, String> {
            let bytes = Arc::clone(image);
            let facts = media::probe::probe_image(&bytes)
                .map_err(|error| format!("reading an input image: {error}"))?;
            let grid = tower(model)
                .and_then(|vision| Ok(vision.image_grid(facts.height, facts.width)?))
                .map_err(|error| format!("sizing an input image: {error}"))?;
            Ok((bytes, (facts.width, facts.height), grid))
        };
        let (bytes, size, grid) = match read() {
            Ok(read) => read,
            Err(refusal) => return Ok(Err(refusal)),
        };

        let rows = tower(model)?.image_rows(grid)?;
        if rows > self.rows {
            return Ok(Err(format!(
                "an input image of {rows} rows, beyond the {} rows of an image this rank encodes",
                self.rows
            )));
        }
        let block = u64::from(rows) * u64::from(feature_bytes(model));
        let output = self.memory.lend(
            tables,
            (row.slot, self.class, *position),
            true,
            0,
            &[block as usize],
            DType::U8,
        )?;
        Ok(Ok((bytes, size, grid, address(&output)?)))
    }

    pub(crate) fn serve(
        &self,
        runner: &super::StepRunner,
        model: &PackageModel,
        graphs: &Graphs,
        stream: Option<&Stream>,
        batch: &Batch,
        tables: &BlockTables,
    ) -> Result<BatchOutput> {
        let started = Instant::now();
        if batch.requests.is_empty() {
            return Ok(BatchOutput::default());
        }
        batch.check()?;

        let sized = batch
            .media
            .iter()
            .map(|row| self.size(model, row, tables))
            .collect::<Result<Vec<_>>>()?;

        let mut calls = Vec::with_capacity(sized.len());
        let mut launched = None;
        for image in sized {
            let prepared = match image {
                Ok(image) => {
                    let (bytes, (width, height), grid, _) = &image;
                    let mut rgb = vec![0_u8; *width as usize * *height as usize * 3];
                    let transform = media::read::ImageTransform {
                        resized: (*width, *height),
                        window: (0, 0, *width, *height),
                    };
                    if let Err(error) = media::read::read_image(bytes, &transform, &mut rgb) {
                        Err(format!("decoding an input image: {error}"))
                    } else {
                        let format = tower(model)?.patch_format();
                        let patches = patch_bytes(&format, *grid)? as usize;
                        let bucket = bucket_of(*grid)?;
                        self.grid.set(*grid);
                        // The host values follow the model the image's step computes at.
                        graphs.prepare_inputs(runner.writer(&bucket), &bucket, |block| {
                            let out = block.get_mut(..patches).ok_or_else(|| {
                                Error::Invariant(
                                    "an image's patch rows exceed the input block".into(),
                                )
                            })?;
                            pack_block(&format, &rgb, (*height, *width), *grid, out, self.threads)
                        })?;
                        Ok((bucket, image))
                    }
                }
                Err(refusal) => Err(refusal),
            };
            calls.push(match prepared {
                Ok((bucket, (_, _, grid, block))) => {
                    launched.get_or_insert_with(Instant::now);
                    let outputs = if self.captured_grid(&bucket) == Some(grid) {
                        graphs.replay(&bucket)?
                    } else {
                        graphs.eager(runner, &bucket)?
                    };
                    let [features, coordinates] = outputs.as_slice() else {
                        return Err(Error::Invariant(
                            "a vision forward returns its features and their coordinates".into(),
                        ));
                    };
                    let features_bytes =
                        (features.elem_count() as u64) * element_bytes(model.dtype())?;
                    let coordinates_bytes = coordinates.elem_count() as u64 * COORDINATE_BYTES;
                    let copies: [DeviceCopy; 2] = [
                        (address(features)?, block, features_bytes),
                        (
                            address(coordinates)?,
                            block + features_bytes,
                            coordinates_bytes,
                        ),
                    ];
                    // SAFETY: outputs remain alive in the runner's region until the next forward.
                    unsafe { issue(&copies, stream)? };
                    performed()
                }
                Err(refusal) => refused(refusal),
            });
        }
        settle(stream)?;

        let launched = launched.unwrap_or_else(Instant::now);
        Ok(BatchOutput {
            calls,
            timing: TimingCounters {
                host_us: launched.duration_since(started).as_micros() as u64,
                device_us: launched.elapsed().as_micros() as u64,
                ..TimingCounters::default()
            },
            forward_stats: None,
        })
    }
}

fn tower(model: &PackageModel) -> Result<&Images> {
    model
        .images()
        .ok_or_else(|| Error::Invalid("the model has no vision tower".into()))
}

fn bound(vision: &Images, rows: u32) -> Result<u32> {
    let rows = rows.min(vision.max_image_rows());
    if rows == 0 {
        return Err(Error::Invalid(
            "an image runner encodes at least one row".into(),
        ));
    }
    Ok(rows)
}

fn grid(vision: &Images, rows: u32) -> Result<[u32; 3]> {
    Ok(vision.bucket_grid(rows)?)
}

fn bucket_of(grid: [u32; 3]) -> Result<Bucket> {
    let patches = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
    let tokens = u32::try_from(patches)
        .map_err(|_| Error::Invalid(format!("image grid {grid:?} has too many patches")))?;
    Ok(Bucket {
        function: Cow::Borrowed("encode_image"),
        mode: StepMode::HOST,
        rows: 1,
        tokens,
        extent: crate::batch::Extent::None,
        serves: None,
        capacity: 0,
    })
}

fn ladder(vision: &Images, max_rows: u32) -> Result<Vec<(Bucket, [u32; 3])>> {
    let max_rows = bound(vision, max_rows)?;
    let mut rungs = Vec::new();
    let mut rows = max_rows;
    loop {
        let g = grid(vision, rows)?;
        rungs.push((bucket_of(g)?, g));
        if rows <= 1 {
            break;
        }
        rows = (rows / 2).max(1);
    }
    Ok(rungs)
}

fn patch_bytes(format: &PatchFormat, grid: [u32; 3]) -> Result<u64> {
    let patches = u64::from(grid[0]) * u64::from(grid[1]) * u64::from(grid[2]);
    let element = element_bytes(format.dtype)?;
    Ok(patches * u64::from(format.width()) * element)
}

fn pack_block(
    format: &PatchFormat,
    rgb: &[u8],
    (height, width): (u32, u32),
    grid: [u32; 3],
    out: &mut [u8],
    threads: NonZeroUsize,
) -> Result<()> {
    let (rows, columns) = format.raster(grid);
    let area = height as usize * width as usize;
    let mut planes = vec![0_u8; 3 * area];
    for (idx, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
        planes[idx] = pixel[0];
        planes[area + idx] = pixel[1];
        planes[2 * area + idx] = pixel[2];
    }
    let planes = if (rows, columns) == (height, width) {
        planes
    } else {
        media::resample::bicubic_antialias_u8(&planes, 3, height, width, rows, columns)?
    };
    let [time, g_rows, g_cols] = grid;
    let (patch, merge, temporal) = (
        format.side as usize,
        format.merge as usize,
        format.temporal as usize,
    );
    let channels = format.channels as usize;
    let (h, w) = (
        (g_rows * format.side) as usize,
        (g_cols * format.side) as usize,
    );
    let r_area = h * w;
    let element = element_bytes(format.dtype)? as usize;
    let mean = format.norm.mean.map(|v| v * 255.0);
    let std = format.norm.std.map(|v| v * 255.0);
    let mut values = Vec::with_capacity(channels * 256);
    for c in 0..channels {
        for b in 0..=u8::MAX {
            values.push((f32::from(b) - mean[c]) / std[c]);
        }
    }
    let table = encode_dtype(format.dtype, &values)?;
    let block_rows = g_rows as usize / merge;
    let block_cols = g_cols as usize / merge;
    let width_bytes = format.width() as usize * element;
    let count = time as usize * g_rows as usize * g_cols as usize;
    let band = (count / (time as usize * block_rows).max(1)) * width_bytes;
    let mut bands: Vec<(usize, &mut [u8])> = out.chunks_mut(band.max(1)).enumerate().collect();
    let run = bands.len().div_ceil(threads.get()).max(1);
    std::thread::scope(|scope| {
        for chunk in bands.chunks_mut(run) {
            let planes = &planes;
            let table = &table;
            scope.spawn(move || {
                for (index, out) in chunk {
                    let block_row = *index % block_rows;
                    let mut at = 0usize;
                    for block_col in 0..block_cols {
                        for mr in 0..merge {
                            for mc in 0..merge {
                                let top = (block_row * merge + mr) * patch;
                                let left = (block_col * merge + mc) * patch;
                                for c in 0..channels {
                                    for _ in 0..temporal {
                                        let plane = c * r_area;
                                        for y in 0..patch {
                                            let line = plane + (top + y) * w + left;
                                            for x in 0..patch {
                                                let entry = (c * 256
                                                    + usize::from(planes[line + x]))
                                                    * element;
                                                out[at..at + element].copy_from_slice(
                                                    &table[entry..entry + element],
                                                );
                                                at += element;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

fn encode_dtype(dtype: DType, values: &[f32]) -> Result<Vec<u8>> {
    match dtype {
        DType::F32 => Ok(values.iter().flat_map(|v| v.to_ne_bytes()).collect()),
        DType::BF16 => Ok(values
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_ne_bytes())
            .collect()),
        DType::F16 => Ok(values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_ne_bytes())
            .collect()),
        other => Err(Error::Invalid(format!(
            "unsupported image patch dtype {:?}",
            other
        ))),
    }
}
