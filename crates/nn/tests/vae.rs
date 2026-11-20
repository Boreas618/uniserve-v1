//! The tiled VAE functions, the alias-free activation, the vocoder and the audio encoder: their
//! arithmetic on CPU tensors against each definition written out in loops, and the kernels they
//! state under a meta context.
//!
//! Nothing here touches a GPU.

// The helpers below unwrap; clippy's test detection needs the crate to say it is a test crate.
#![cfg(test)]

use std::ops::Range;

use nn::{DType, Tensor, vae};
use nn_testing::{assert_close, sequence, tensor, values};

/// `value` rounded into BF16, to nearest even, as the library's conversion rounds it.
fn bf16(value: f32) -> f32 {
    values(&tensor(&[value], 1, DType::BF16))[0]
}

/// The one tile of an axis that a single tile covers.
fn whole(length: usize) -> Vec<Range<usize>> {
    std::iter::once(0..length).collect()
}

// ---- Blend ------------------------------------------------------------------------------------

/// The reference's fade of one position: the ramp, its complement, both products and their sum
/// each rounded by `round`.
fn fade(previous: f32, current: f32, position: usize, extent: usize, round: fn(f32) -> f32) -> f32 {
    let ratio = round(round(position as f32) / round(extent as f32));
    let complement = round(1.0 - ratio);
    round(round(previous * complement) + round(current * ratio))
}

#[test]
fn a_blend_fades_the_leading_positions_in_the_element_type() {
    let dims = [2, 3, 4, 5];
    let (previous, current) = (sequence(120, 1), sequence(120, 2));
    let index = |[c, f, h, w]: [usize; 4]| ((c * 3 + f) * 4 + h) * 5 + w;

    for (dtype, round) in [(DType::F32, (|x| x) as fn(f32) -> f32), (DType::BF16, bf16)] {
        let (a, b) = (
            tensor(&previous, &dims, dtype),
            tensor(&current, &dims, dtype),
        );
        let (a_values, b_values) = (values(&a), values(&b));

        // Along the rows, the columns and the frames of a `[channels, frames, rows, columns]`
        // block: the previous block's last positions against the current block's first.
        for (axis, extent) in [(2, 3), (3, 2), (1, 2)] {
            let blended = vae::blend(&a, &b, extent, axis).unwrap();
            assert_eq!(blended.dims(), dims);

            let mut expected = b_values.clone();
            for c in 0..2 {
                for f in 0..3 {
                    for h in 0..4 {
                        for w in 0..5 {
                            let mut at = [c, f, h, w];
                            let position = at[axis];
                            if position >= extent {
                                continue;
                            }
                            at[axis] = dims[axis] - extent + position;

                            expected[index([c, f, h, w])] = fade(
                                a_values[index(at)],
                                b_values[index([c, f, h, w])],
                                position,
                                extent,
                                round,
                            );
                        }
                    }
                }
            }
            assert_eq!(values(&blended), expected, "{dtype:?} along axis {axis}");
        }
    }

    // A clip fades its first frames against its predecessor's tail of exactly those frames.
    let tail = tensor(&previous[..40], (2, 1, 4, 5), DType::F32);
    let clip = tensor(&current, &dims, DType::F32);
    let faded = vae::blend(&tail, &clip, 1, 1).unwrap();
    assert_eq!(faded.dims(), dims);
    assert_eq!(
        values(&faded)[..20],
        previous[..20],
        "position zero is the previous frame"
    );

    assert!(
        vae::blend(&tail, &clip, 0, 1).is_err(),
        "no position to fade"
    );
    assert!(
        vae::blend(&tail, &clip, 2, 1).is_err(),
        "a tail of one frame"
    );
    let narrow = tensor(&current, &dims, DType::BF16);
    assert!(
        vae::blend(&clip, &narrow, 1, 2).is_err(),
        "two element types"
    );
}

// ---- Tiles ------------------------------------------------------------------------------------

/// The tiles of `raster`, `[channels, height, width]` values, cut at `rows` by `columns`.
fn cut(
    raster: &[f32],
    [channels, height, width]: [usize; 3],
    rows: &[Range<usize>],
    columns: &[Range<usize>],
) -> Vec<Tensor> {
    let whole = tensor(raster, (channels, height, width), DType::F32);

    rows.iter()
        .flat_map(|tile_rows| {
            let strip = whole.narrow(1, tile_rows.start, tile_rows.len()).unwrap();
            columns
                .iter()
                .map(move |tile_columns| {
                    strip
                        .narrow(2, tile_columns.start, tile_columns.len())
                        .unwrap()
                        .contiguous()
                        .unwrap()
                })
                .collect::<Vec<Tensor>>()
        })
        .collect()
}

#[test]
fn a_stitch_fades_each_tile_over_its_neighbours_as_they_were_written() {
    // A 10 by 12 raster in 2 by 3 tiles of 6 by 6 cells: the rows share two cells, the columns
    // three.
    let rows = vae::split_tiles(10, 6, 2, 1).unwrap();
    let columns = vae::split_tiles(12, 6, 3, 1).unwrap();
    assert_eq!(
        (rows.clone(), columns.clone()),
        (vec![0..6, 4..10], vec![0..6, 3..9, 6..12])
    );

    // Tiles cut from one raster agree where they overlap, so the stitch is the raster.
    let raster = sequence(2 * 10 * 12, 3);
    let stitched =
        vae::stitch_tiles(&cut(&raster, [2, 10, 12], &rows, &columns), &rows, &columns).unwrap();
    assert_eq!(stitched.dims(), [2, 10, 12]);
    assert_close(&values(&stitched), &raster, 1e-6);

    // Tiles that disagree: each pixel is its own tile's value, faded against the tile above
    // where it lies in their seam and then against the tile to the left, both as written.
    let tiles: Vec<Vec<f32>> = (0..6).map(|tile| sequence(2 * 6 * 6, 10 + tile)).collect();
    let blocks: Vec<Tensor> = tiles
        .iter()
        .map(|tile| tensor(tile, (2, 6, 6), DType::F32))
        .collect();
    let stitched = vae::stitch_tiles(&blocks, &rows, &columns).unwrap();

    // The tile that keeps a position along an axis, the position inside it, and its seam.
    let keeper = |ranges: &[Range<usize>], position: usize| {
        let tile = ranges
            .iter()
            .rposition(|range| range.start <= position)
            .unwrap();
        let seam = if tile == 0 {
            0
        } else {
            ranges[tile - 1].end - ranges[tile].start
        };
        (tile, position - ranges[tile].start, seam)
    };
    let mut expected = Vec::new();
    for channel in 0..2 {
        for y in 0..10 {
            for x in 0..12 {
                let (tile_row, row, row_seam) = keeper(&rows, y);
                let (tile_column, column, column_seam) = keeper(&columns, x);
                let tile = tile_row * 3 + tile_column;
                let at = |tile: usize, row: usize, column: usize| {
                    tiles[tile][(channel * 6 + row) * 6 + column]
                };

                let mut value = at(tile, row, column);
                if row < row_seam {
                    let above = at(tile - 3, 6 - row_seam + row, column);
                    value = fade(above, value, row, row_seam, |x| x);
                }
                if column < column_seam {
                    let left = at(tile - 1, row, 6 - column_seam + column);
                    value = fade(left, value, column, column_seam, |x| x);
                }
                expected.push(value);
            }
        }
    }
    assert_eq!(values(&stitched), expected);

    // A grid takes one block per tile, each of its tile's extents.
    assert!(vae::stitch_tiles(&blocks[..5], &rows, &columns).is_err());
    assert!(vae::stitch_tiles(&blocks, &[0..5, 3..8], &columns).is_err());
    assert!(vae::stitch_tiles(&blocks, &[4..10, 0..6], &columns).is_err());
}

#[test]
fn the_voxels_of_a_tile_are_its_own_cells_frame_by_frame() {
    let (rows, columns) = (vec![0..2, 1..3], whole(2));
    let voxels = vae::tile_voxels(&rows, &columns, 2, 3, 4).unwrap();

    let mut expected = Vec::new();
    for tile_rows in &rows {
        for tile_columns in &columns {
            for frame in 0..2 {
                for row in tile_rows.clone() {
                    for column in tile_columns.clone() {
                        expected.push(((frame * 3 + row) * 4 + column) as u32);
                    }
                }
            }
        }
    }
    assert_eq!(voxels.dtype(), DType::U32);
    assert_eq!(voxels.to_vec1::<u32>().unwrap(), expected);

    // A voxel of the overlap has one entry per tile that holds it.
    assert_eq!(expected.iter().filter(|voxel| **voxel == 4).count(), 2);
    assert!(
        vae::tile_voxels(&rows, &columns, 2, 2, 4).is_err(),
        "a tile below the raster"
    );
}

// ---- The alias-free activation ----------------------------------------------------------------

// ---- Vocoder and audio encoder ----------------------------------------------------------------
