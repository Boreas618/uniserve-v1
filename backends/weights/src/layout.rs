//! Weight layout rearrangement (`arrange`, `canonical`, `Runs`) and element-type conversion.

use half::{bf16, f16};
use tensor::{CpuStorage, DType, Storage, Tensor};

use crate::error::{Error, Result};
use crate::store::{Layout, Rows, Tiles};

/// Column tile width for [`Tiles::BlockMajorK`] packing.
const BLOCK_MAJOR_K_COLS: usize = 64;
/// Row tile height for [`Tiles::Swizzled`] / [`Tiles::SwizzledK`] 128x4 atom packing.
const SWIZZLE_ROWS: usize = 128;
/// Column tile width for [`Tiles::Swizzled`] / [`Tiles::SwizzledK`] 128x4 atom packing.
const SWIZZLE_COLS: usize = 4;
/// Elements per [`Tiles::Swizzled`] / [`Tiles::SwizzledK`] 128x4 atom.
const SWIZZLE_ATOM_ELEMS: usize = SWIZZLE_ROWS * SWIZZLE_COLS;
/// Subgroup row height inside a 128x4 swizzled atom.
const SWIZZLE_SUBGROUP_ROWS: usize = 32;
/// Elements per subgroup row inside a 128x4 swizzled atom.
const SWIZZLE_ROW_STRIDE: usize = (SWIZZLE_ROWS / SWIZZLE_SUBGROUP_ROWS) * SWIZZLE_COLS;

/// Returns the whole-byte element size of `dtype`, or an error naming `tensor` for packed types.
pub(crate) fn whole_byte_size(tensor: &str, dtype: DType) -> Result<u64> {
    ops::abi::bytes(dtype).ok_or_else(|| {
        Error::weight(
            tensor,
            format!("{} has no whole-byte element size", ops::abi::name(dtype)),
        )
    })
}

/// Returns the whole-byte element width of `dtype` as `usize`, or an error naming `tensor`.
pub(crate) fn whole_byte_width(tensor: &str, dtype: DType) -> Result<usize> {
    let bytes = whole_byte_size(tensor, dtype)?;
    usize::try_from(bytes).map_err(|_| {
        Error::weight(
            tensor,
            format!("{} element size exceeds usize", ops::abi::name(dtype)),
        )
    })
}

/// Contiguous column run width shared by a tile packing.
fn tile_width(tiles: Tiles, cols: usize) -> usize {
    match tiles {
        Tiles::RowMajor => cols,
        Tiles::BlockMajorK => BLOCK_MAJOR_K_COLS,
        Tiles::Swizzled | Tiles::SwizzledK => SWIZZLE_COLS,
        Tiles::Blocked { width, .. } => width as usize,
    }
}

/// Visits `(plain_row, held_row)` pairs for one matrix under `rows` and `direction`, propagating
/// errors from `visit`.
fn try_visit_row_pairs<E>(
    rows: Rows,
    stored_rows: usize,
    dest_rows: &[usize],
    direction: Direction,
    mut visit: impl FnMut(usize, usize) -> std::result::Result<(), E>,
) -> std::result::Result<(), E> {
    match rows {
        Rows::Expanded { block } => {
            let block = block as usize;
            match direction {
                Direction::Arrange => {
                    for (r, &held_row) in dest_rows.iter().enumerate() {
                        visit(r / block, held_row)?;
                    }
                }
                Direction::Canonical => {
                    for stored_r in 0..stored_rows {
                        visit(stored_r, dest_rows[stored_r * block])?;
                    }
                }
            }
        }
        Rows::Stored | Rows::Shuffled { .. } | Rows::Interleaved { .. } => {
            for (r, &held_row) in dest_rows.iter().enumerate() {
                visit(r, held_row)?;
            }
        }
    }
    Ok(())
}

/// Infallible row-pair visitor sharing [`try_visit_row_pairs`] without discarding any `Result`.
fn visit_row_pairs(
    rows: Rows,
    stored_rows: usize,
    dest_rows: &[usize],
    direction: Direction,
    mut visit: impl FnMut(usize, usize),
) {
    let Ok(()) = try_visit_row_pairs::<std::convert::Infallible>(
        rows,
        stored_rows,
        dest_rows,
        direction,
        |plain_r, held_r| {
            visit(plain_r, held_r);
            Ok(())
        },
    );
}

/// Validates that logical extents `shape` satisfy all divisibility and rank invariants required
/// by [`arrange`] for `layout`.
pub fn check_arrange(tensor: &str, shape: &[usize], layout: Layout) -> Result<()> {
    if layout == Layout::ROW_MAJOR {
        return Ok(());
    }
    let &[.., rows, cols] = shape else {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires at least 2 axes, found {shape:?}"),
        ));
    };
    if let Rows::Shuffled { .. } = layout.rows
        && !rows.is_multiple_of(32)
    {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires rows ({rows}) % 32 == 0"),
        ));
    }
    if let Rows::Expanded { block: 0 } = layout.rows {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` states each row zero times"),
        ));
    }
    if let Rows::Interleaved { block } = layout.rows
        && (block == 0 || !rows.is_multiple_of(2 * block as usize))
    {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` cannot interleave {rows} rows"),
        ));
    }
    // The tiles arrange the padded matrix.
    let (_, padded_cols) = layout.padding.whole((rows, cols));
    let valid = match layout.tiles {
        Tiles::Blocked {
            rows,
            columns,
            width,
            ..
        } => {
            rows != 0
                && columns != 0
                && width != 0
                && columns.is_multiple_of(width)
                && padded_cols.is_multiple_of(width as usize)
        }
        _ => true,
    };
    if !valid {
        return Err(Error::weight(
            tensor,
            format!("invalid tile dimensions for {shape:?} in `{layout}`"),
        ));
    }
    if layout.tiles == Tiles::BlockMajorK && !padded_cols.is_multiple_of(BLOCK_MAJOR_K_COLS) {
        return Err(Error::weight(
            tensor,
            format!("layout `{layout}` requires cols ({padded_cols}) % {BLOCK_MAJOR_K_COLS} == 0"),
        ));
    }
    Ok(())
}

/// Arranges row-major tensor bytes of logical extents `shape` and element width `element` bytes
/// into `layout` (`Rows` permutation, then `Padding` with zeros, then `Tiles` packing,
/// parallelized across leading matrix stacks). The result holds [`Layout::extents`] of `shape`;
/// positions the layout pads hold zeros.
///
/// # Errors
///
/// When `element` is zero, `shape` does not satisfy [`check_arrange`], or `bytes` is not
/// `shape` elements.
pub fn arrange(bytes: &[u8], shape: &[usize], element: usize, layout: Layout) -> Result<Vec<u8>> {
    convert_layout(bytes, shape, element, layout, Direction::Arrange)
}

/// The row-major bytes of a tensor of logical extents `shape` and element width `element` bytes
/// that `layout` holds as `bytes`: the inverse of [`arrange`], the canonical form every layout
/// of the tensor converts to, whatever it pads dropped.
///
/// # Errors
///
/// When `element` is zero, `shape` does not satisfy [`check_arrange`], or `bytes` is not the
/// extents `layout` holds `shape` in ([`Layout::extents`]).
pub fn canonical(bytes: &[u8], shape: &[usize], element: usize, layout: Layout) -> Result<Vec<u8>> {
    convert_layout(bytes, shape, element, layout, Direction::Canonical)
}

/// Which way [`convert_layout`] converts: from the row-major form into a layout, or back.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Arrange,
    Canonical,
}

/// Converts between the row-major bytes of a tensor of logical extents `shape` and the bytes
/// `layout` holds it in, in `direction`.
///
/// Each matrix (the last two axes; every leading axis a stack of them) is converted on its own.
/// Element `(r, c)` of a matrix lies in the held matrix at one position ([`held_position`]), and
/// the elements of a row that share a run of the layout's tile width lie back to back there, so
/// both directions copy whole runs.
fn convert_layout(
    bytes: &[u8],
    shape: &[usize],
    element: usize,
    layout: Layout,
    direction: Direction,
) -> Result<Vec<u8>> {
    if element == 0 {
        return Err(Error::weight("", "arrange requires non-zero element width"));
    }
    if layout == Layout::ROW_MAJOR {
        let expected = shape
            .iter()
            .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
            .and_then(|elems| elems.checked_mul(element))
            .ok_or_else(|| Error::weight("", "arrange byte length overflow"))?;
        if bytes.len() != expected {
            return Err(Error::weight(
                "",
                format!(
                    "a layout conversion received {} bytes, expected {expected} for {shape:?} in \
                     `{layout}` ({element} B/elem)",
                    bytes.len()
                ),
            ));
        }
        return Ok(bytes.to_vec());
    }
    check_arrange("", shape, layout)?;

    let &[ref leading @ .., stored_rows, cols] = shape else {
        unreachable!("check_arrange verified rank >= 2");
    };
    let matrices = leading.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::weight("", "arrange leading extent overflow"))
    })?;
    let row_major = matrices
        .checked_mul(stored_rows)
        .and_then(|v| v.checked_mul(cols))
        .and_then(|v| v.checked_mul(element))
        .ok_or_else(|| Error::weight("", "arrange byte length overflow"))?;
    let held_shape = layout.extents(shape);
    let held_elems = held_shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| Error::weight("", "arrange output extent overflow"))
    })?;
    let held_bytes = held_elems
        .checked_mul(element)
        .ok_or_else(|| Error::weight("", "arrange output byte length overflow"))?;

    let (input, output) = match direction {
        Direction::Arrange => (row_major, held_bytes),
        Direction::Canonical => (held_bytes, row_major),
    };
    if bytes.len() != input {
        return Err(Error::weight(
            "",
            format!(
                "a layout conversion received {} bytes, expected {input} for {shape:?} in \
                 `{layout}` ({element} B/elem)",
                bytes.len()
            ),
        ));
    }
    let rows = match layout.rows {
        Rows::Expanded { block } => stored_rows
            .checked_mul(block as usize)
            .ok_or_else(|| Error::weight("", "arrange expanded row count overflow"))?,
        _ => stored_rows,
    };
    if matrices == 0 || rows == 0 || cols == 0 {
        return Ok(vec![0u8; output]);
    }

    let dest_rows = held_rows(layout.rows, rows);
    // The tiles arrange the padded matrix: its rows and columns past the matrix's own are the
    // zeros the output starts as.
    let (padded_rows, padded_cols) = layout.padding.whole((rows, cols));
    let width = tile_width(layout.tiles, cols);
    let row_major_matrix = stored_rows * cols * element;
    let held_matrix = held_bytes / matrices;

    // One matrix: each run of `width` columns of each row, copied between its row-major
    // position and its held one. Expanded rows replicate each stored row `block` times on arrange
    // and recover the first copy on canonicalization.
    let convert_matrix = |source: &[u8], target: &mut [u8]| {
        visit_row_pairs(
            layout.rows,
            stored_rows,
            &dest_rows,
            direction,
            |plain_r, held_r| {
                for c in (0..cols).step_by(width) {
                    let run = width.min(cols - c) * element;
                    let plain = (plain_r * cols + c) * element;
                    let held =
                        held_position(layout.tiles, padded_rows, padded_cols, held_r, c) * element;
                    let (from, to) = match direction {
                        Direction::Arrange => (plain, held),
                        Direction::Canonical => (held, plain),
                    };
                    target[to..to + run].copy_from_slice(&source[from..from + run]);
                }
            },
        );
    };
    let (source_matrix, target_matrix) = match direction {
        Direction::Arrange => (row_major_matrix, held_matrix),
        Direction::Canonical => (held_matrix, row_major_matrix),
    };

    let mut out = vec![0u8; output];
    if matrices == 1 {
        convert_matrix(bytes, &mut out);
        return Ok(out);
    }

    // Parallel across the leading matrix stacks via `service::fork_join` (nice 19): each worker
    // claims one disjoint chunk of whole matrices.
    let workers = service::fork_join_threads().min(matrices).max(1);
    let chunk_matrices = matrices.div_ceil(workers);
    let chunks: Vec<(&[u8], std::sync::Mutex<&mut [u8]>)> = out
        .chunks_mut(chunk_matrices * target_matrix)
        .enumerate()
        .map(|(chunk_idx, target_chunk)| {
            let first = chunk_idx * chunk_matrices;
            let count = target_chunk.len() / target_matrix;
            let source_chunk = &bytes[first * source_matrix..(first + count) * source_matrix];
            (source_chunk, std::sync::Mutex::new(target_chunk))
        })
        .collect();
    service::fork_join(&chunks, |(source_chunk, target_chunk)| {
        let mut target_chunk = service::lock(target_chunk);
        let count = target_chunk.len() / target_matrix;
        for local in 0..count {
            convert_matrix(
                &source_chunk[local * source_matrix..(local + 1) * source_matrix],
                &mut target_chunk[local * target_matrix..(local + 1) * target_matrix],
            );
        }
    });
    Ok(out)
}

/// A layout conversion of one matrix as a gather of equal runs of bytes, which a device runs as
/// one kernel over every matrix of a stack: the converted matrix is its runs in order, run `j`
/// the input matrix's run `index[j]`, or zeros where `index[j]` is [`Runs::ZERO`] (a position the
/// layout pads). [`arrange_runs`] and [`canonical_runs`] state [`arrange`] and [`canonical`] of
/// one matrix this way; applying them gives the same bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Runs {
    /// The bytes of every run of both matrices.
    pub run: usize,
    /// The bytes of one input matrix.
    pub input: usize,
    /// For each run of the converted matrix, in order, the input run it copies.
    pub index: Vec<u32>,
}

impl Runs {
    /// The index of a run the converted matrix holds zeros in.
    pub const ZERO: u32 = u32::MAX;

    /// The bytes of one converted matrix.
    pub fn output(&self) -> usize {
        self.index.len() * self.run
    }

    /// The conversion of `matrices` input matrices back to back in `input`, on the host.
    ///
    /// # Errors
    ///
    /// When `input` is not `matrices` input matrices.
    pub fn apply(&self, input: &[u8], matrices: usize) -> Result<Vec<u8>> {
        let expected_input = matrices
            .checked_mul(self.input)
            .ok_or_else(|| Error::weight("", "gather input byte length overflow"))?;
        if input.len() != expected_input {
            return Err(Error::weight(
                "",
                format!(
                    "a gather of runs received {} bytes, not {matrices} matrices of {}",
                    input.len(),
                    self.input
                ),
            ));
        }
        let output_per_matrix = self.output();
        let total_output = matrices
            .checked_mul(output_per_matrix)
            .ok_or_else(|| Error::weight("", "gather output byte length overflow"))?;
        let mut output = vec![0u8; total_output];
        for matrix in 0..matrices {
            let from = &input[matrix * self.input..(matrix + 1) * self.input];
            let into = &mut output[matrix * output_per_matrix..(matrix + 1) * output_per_matrix];
            for (run, &source) in self.index.iter().enumerate() {
                if source != Self::ZERO {
                    let at = source as usize * self.run;
                    into[run * self.run..(run + 1) * self.run]
                        .copy_from_slice(&from[at..at + self.run]);
                }
            }
        }
        Ok(output)
    }
}

/// [`arrange`] of one matrix of `rows` x `cols` elements of `element` bytes into `layout`, as a
/// gather of runs from its row-major bytes.
///
/// # Errors
///
/// As [`check_arrange`], and when `element` is zero.
pub fn arrange_runs(rows: usize, cols: usize, element: usize, layout: Layout) -> Result<Runs> {
    layout_runs(rows, cols, element, layout, Direction::Arrange)
}

/// [`canonical`] of one matrix of `rows` x `cols` elements of `element` bytes held in `layout`,
/// as a gather of runs from its held bytes.
///
/// # Errors
///
/// As [`check_arrange`], and when `element` is zero.
pub fn canonical_runs(rows: usize, cols: usize, element: usize, layout: Layout) -> Result<Runs> {
    layout_runs(rows, cols, element, layout, Direction::Canonical)
}

/// The runs of [`arrange_runs`] or [`canonical_runs`]. A run is the widest stretch of a row that
/// lies back to back in both forms and divides every row: the layout's tile width, or the row,
/// whichever divides the other ([`convert_layout`] copies the same stretches).
fn layout_runs(
    stored_rows: usize,
    cols: usize,
    element: usize,
    layout: Layout,
    direction: Direction,
) -> Result<Runs> {
    if element == 0 || stored_rows == 0 || cols == 0 {
        return Err(Error::weight(
            "",
            "a gather of runs converts a matrix of whole elements",
        ));
    }
    check_arrange("", &[stored_rows, cols], layout)?;

    let rows = match layout.rows {
        Rows::Expanded { block } => stored_rows
            .checked_mul(block as usize)
            .ok_or_else(|| Error::weight("", "arrange expanded row count overflow"))?,
        _ => stored_rows,
    };
    let width = tile_width(layout.tiles, cols);
    // The tiles arrange the padded matrix ([`convert_layout`]): a run divides its rows, a tile
    // and a padded row, so every run starts at a multiple of its length in both forms.
    let (padded_rows, padded_cols) = layout.padding.whole((rows, cols));
    let run_elements = gcd(gcd(width, cols), padded_cols);
    let run = run_elements
        .checked_mul(element)
        .ok_or_else(|| Error::weight("", "gather run byte length overflow"))?;
    let plain_elems = stored_rows
        .checked_mul(cols)
        .ok_or_else(|| Error::weight("", "gather plain element count overflow"))?;
    let plain_runs = plain_elems / run_elements;
    let held_elems =
        layout
            .extents(&[stored_rows, cols])
            .iter()
            .try_fold(1usize, |acc, &dim| {
                acc.checked_mul(dim)
                    .ok_or_else(|| Error::weight("", "gather held element count overflow"))
            })?;
    let held_runs = held_elems / run_elements;
    let to_index = |value: usize| {
        u32::try_from(value)
            .ok()
            .filter(|value| *value != Runs::ZERO)
            .ok_or_else(|| Error::weight("", "a matrix of more runs than a gather numbers"))
    };

    let (input, length) = match direction {
        Direction::Arrange => (plain_runs, held_runs),
        Direction::Canonical => (held_runs, plain_runs),
    };
    let input_bytes = input
        .checked_mul(run)
        .ok_or_else(|| Error::weight("", "gather input byte size overflow"))?;
    let mut index = vec![Runs::ZERO; length];
    let dest_rows = held_rows(layout.rows, rows);
    try_visit_row_pairs::<Error>(
        layout.rows,
        stored_rows,
        &dest_rows,
        direction,
        |plain_r, held_r| {
            for c in (0..cols).step_by(run_elements) {
                let plain = (plain_r * cols + c) / run_elements;
                let held =
                    held_position(layout.tiles, padded_rows, padded_cols, held_r, c) / run_elements;
                match direction {
                    Direction::Arrange => index[held] = to_index(plain)?,
                    Direction::Canonical => index[plain] = to_index(held)?,
                }
            }
            Ok(())
        },
    )?;

    Ok(Runs {
        run,
        input: input_bytes,
        index,
    })
}

/// The greatest common divisor of `a` and `b`.
fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The row each row of a matrix of `rows` rows is held at under `order`.
fn held_rows(order: Rows, rows: usize) -> Vec<usize> {
    match order {
        Rows::Stored | Rows::Expanded { .. } => (0..rows).collect(),
        Rows::Interleaved { block } => {
            let width = block as usize;
            let half = rows / 2;
            (0..rows)
                .map(|r| {
                    let in_half = r % half;
                    (2 * (in_half / width) + usize::from(r < half)) * width + in_half % width
                })
                .collect()
        }
        Rows::Shuffled { gated } => {
            let half = rows / 2;
            (0..rows)
                .map(|r| {
                    let interleaved = match (gated, r < half) {
                        (true, true) => 2 * r,
                        (true, false) => 2 * (r - half) + 1,
                        (false, _) => r,
                    };
                    (interleaved / 32) * 32 + (interleaved % 4) * 8 + (interleaved % 32) / 4
                })
                .collect()
        }
    }
}

/// The element of a held matrix of `rows` x `cols` logical elements under `tiles` that holds
/// column `c` of the row held at `row`.
fn held_position(tiles: Tiles, rows: usize, cols: usize, row: usize, c: usize) -> usize {
    match tiles {
        Tiles::RowMajor => row * cols + c,
        // `[cols / BLOCK_MAJOR_K_COLS, rows, BLOCK_MAJOR_K_COLS]`.
        Tiles::BlockMajorK => {
            (c / BLOCK_MAJOR_K_COLS * rows + row) * BLOCK_MAJOR_K_COLS + c % BLOCK_MAJOR_K_COLS
        }
        // The 128x4 atom over columns padded to 4 ([`Tiles::Swizzled`]).
        Tiles::Swizzled | Tiles::SwizzledK => {
            let tile = if tiles == Tiles::SwizzledK {
                (c / SWIZZLE_COLS) * rows.div_ceil(SWIZZLE_ROWS) + row / SWIZZLE_ROWS
            } else {
                (row / SWIZZLE_ROWS) * cols.div_ceil(SWIZZLE_COLS) + c / SWIZZLE_COLS
            };
            tile * SWIZZLE_ATOM_ELEMS
                + (row % SWIZZLE_SUBGROUP_ROWS) * SWIZZLE_ROW_STRIDE
                + ((row % SWIZZLE_ROWS) / SWIZZLE_SUBGROUP_ROWS) * SWIZZLE_COLS
                + c % SWIZZLE_COLS
        }
        Tiles::Blocked {
            rows: m,
            columns: n,
            width,
            column_major,
        } => {
            let (m, n, width) = (m as usize, n as usize, width as usize);
            let (top, left) = (row / m * m, c / n * n);
            // Edge tiles are unpadded. Full tile rows and columns span the corresponding matrix dimension.
            let height = m.min(rows - top);
            let base = if column_major {
                left * rows + top * n.min(cols - left)
            } else {
                top * cols + left * height
            };
            base + ((c - left) / width * height + row - top) * width + c % width
        }
    }
}

/// The elements of `tensor`, a contiguous or strided CPU tensor of integers or floats, as the
/// bytes a device holds them in: row-major, little-endian.
///
/// # Errors
///
/// When `tensor` is not on the CPU device, or its element type is a packed one, which no module
/// computes a table in.
pub(crate) fn host_bytes(name: &str, tensor: &Tensor) -> Result<Vec<u8>> {
    let tensor = tensor.contiguous()?;
    let (storage, layout) = tensor.storage_and_layout();
    let Storage::Cpu(storage) = &*storage else {
        return Err(Error::weight(
            name,
            "a table a module computes is a CPU tensor until it is published",
        ));
    };
    let (start, end) = layout.contiguous_offsets().ok_or_else(|| {
        Error::weight(
            name,
            "a contiguous tensor's elements are one range of its storage",
        )
    })?;

    /// The little-endian bytes of `values`, each through `bytes`.
    fn collect<T: Copy, const N: usize>(values: &[T], bytes: impl Fn(T) -> [u8; N]) -> Vec<u8> {
        values.iter().flat_map(|value| bytes(*value)).collect()
    }

    Ok(match storage {
        CpuStorage::U8(values) | CpuStorage::I8(values) | CpuStorage::F8E8M0(values) => {
            values[start..end].to_vec()
        }
        CpuStorage::F8E4M3(values) => values[start..end].iter().map(|v| v.to_bits()).collect(),
        CpuStorage::U32(values) => collect(&values[start..end], u32::to_le_bytes),
        CpuStorage::I16(values) => collect(&values[start..end], i16::to_le_bytes),
        CpuStorage::I32(values) => collect(&values[start..end], i32::to_le_bytes),
        CpuStorage::I64(values) => collect(&values[start..end], i64::to_le_bytes),
        CpuStorage::BF16(values) => {
            collect(&values[start..end], |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::F16(values) => {
            collect(&values[start..end], |value| value.to_bits().to_le_bytes())
        }
        CpuStorage::F32(values) => collect(&values[start..end], f32::to_le_bytes),
        CpuStorage::F64(values) => collect(&values[start..end], f64::to_le_bytes),
        _ => {
            return Err(Error::weight(
                name,
                format!(
                    "a table of {} elements has no host values to publish",
                    ops::abi::name(tensor.dtype())
                ),
            ));
        }
    })
}

/// Converts the floating-point elements of `bytes` from `from` to `to`.
///
/// The checkpoint is stored in one of the three floating-point formats every model here uses,
/// and a conversion goes through `f32`: a checkpoint's own representation is kept unless the
/// launch states another, and an explicit statement is one conversion. `tensor` is what the
/// refusal names when the pair is not one this loader converts.
///
/// Every narrowing rounds to the nearest value of the target type, ties to even: the IEEE rule
/// the tensor library's `to_dtype` applies, so a weight the loader narrows holds the value a
/// cast of the stored one holds.
///
/// # Errors
///
/// When the pair is not converted, or `bytes` is not whole elements of `from`.
pub fn convert(from: DType, to: DType, bytes: &[u8], tensor: &str) -> Result<Vec<u8>> {
    conversion(from, to, tensor)?;
    if from == to {
        return Ok(bytes.to_vec());
    }

    let (source_bytes, target_bytes) = (
        whole_byte_width(tensor, from)?,
        whole_byte_width(tensor, to)?,
    );
    if !bytes.len().is_multiple_of(source_bytes) {
        return Err(Error::weight(
            tensor,
            format!(
                "{} bytes are not whole {} elements",
                bytes.len(),
                ops::abi::name(from)
            ),
        ));
    }

    let count = bytes.len() / source_bytes;
    let mut converted = Vec::with_capacity(count * target_bytes);
    for index in 0..count {
        let chunk = &bytes[index * source_bytes..][..source_bytes];
        let value = match from {
            DType::BF16 => bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32(),
            DType::F16 => f16::from_le_bytes([chunk[0], chunk[1]]).to_f32(),
            DType::F32 => f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            // A PCM sample is an integer that F32 holds exactly, so the read is lossless.
            DType::I16 => f32::from(i16::from_le_bytes([chunk[0], chunk[1]])),
            other => {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "converting {} is not a floating-point conversion",
                        ops::abi::name(other)
                    ),
                ));
            }
        };

        match to {
            DType::BF16 => converted.extend_from_slice(&bf16::from_f32(value).to_le_bytes()),
            DType::F16 => converted.extend_from_slice(&f16::from_f32(value).to_le_bytes()),
            DType::F32 => converted.extend_from_slice(&value.to_le_bytes()),
            DType::I16 => converted.extend_from_slice(&f32_to_i16(value).to_le_bytes()),
            other => {
                return Err(Error::weight(
                    tensor,
                    format!(
                        "converting to {} is not a floating-point conversion",
                        ops::abi::name(other)
                    ),
                ));
            }
        }
    }
    Ok(converted)
}

/// Whether [`convert`] converts `from` to `to`: one of its pairs, or the same type.
///
/// A load decides this from the element types alone, before any byte is read, so a meta load
/// refuses the pairs a device load refuses.
pub(crate) fn conversion(from: DType, to: DType, tensor: &str) -> Result<()> {
    match (from, to) {
        (DType::BF16, DType::F32)
        | (DType::BF16, DType::F16)
        | (DType::F16, DType::F32)
        | (DType::F16, DType::BF16)
        | (DType::F32, DType::BF16)
        | (DType::F32, DType::F16)
        | (DType::F32, DType::I16)
        | (DType::I16, DType::F32) => Ok(()),
        (same, target) if same == target => Ok(()),
        (source, target) => Err(Error::weight(
            tensor,
            format!(
                "converting {} to {} is not implemented",
                ops::abi::name(source),
                ops::abi::name(target)
            ),
        )),
    }
}

/// The `i16` a sample becomes: nearest, ties to even, saturating at both ends.
///
/// A PCM track is a clip, not a wrap: a sample beyond the range stores at the end of it instead
/// of folding to the opposite sign, and a NaN stores as zero (the saturating cast's value, and a
/// NaN in a checkpoint is already corrupt).
fn f32_to_i16(value: f32) -> i16 {
    let rounded = value.round_ties_even();

    if rounded >= f32::from(i16::MAX) {
        i16::MAX
    } else if rounded <= f32::from(i16::MIN) {
        i16::MIN
    } else {
        rounded as i16
    }
}

/// The `f32` values of `bytes`, which hold `dtype` elements.
pub(crate) fn to_f32(dtype: DType, bytes: &[u8], tensor: &str) -> Result<Vec<f32>> {
    let converted = convert(dtype, DType::F32, bytes, tensor)?;

    Ok(converted
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

/// `values` as `dtype` elements.
pub(super) fn from_f32(dtype: DType, values: &[f32], tensor: &str) -> Result<Vec<u8>> {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    convert(DType::F32, dtype, &bytes, tensor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every layout a weight is held in: each row order beside each tile packing.
    fn layouts() -> Vec<Layout> {
        let rows = [
            Rows::Stored,
            Rows::Shuffled { gated: false },
            Rows::Shuffled { gated: true },
            Rows::Interleaved { block: 8 },
        ];
        let tiles = [
            Tiles::RowMajor,
            Tiles::BlockMajorK,
            Tiles::Swizzled,
            Tiles::SwizzledK,
            Tiles::Blocked {
                rows: 64,
                columns: 32,
                width: 8,
                column_major: false,
            },
            Tiles::Blocked {
                rows: 64,
                columns: 32,
                width: 8,
                column_major: true,
            },
        ];
        rows.iter()
            .flat_map(|rows| tiles.iter().map(|tiles| Layout::new(*rows, *tiles)))
            .flat_map(|layout| [layout, layout.padded(128, 1), layout.padded(1, 64)])
            .collect()
    }

    /// A conversion as a gather of runs gives the bytes [`arrange`] and [`canonical`] give, for
    /// every layout (padded to the products' tiles among them), element width and matrix shape
    /// a layout holds (padded rows and columns among them), over a stack of matrices: the
    /// device's conversion is bit-exact with the host's.
    #[test]
    fn a_gather_of_runs_converts_every_layout_as_the_host_does() {
        let matrices = 3;
        for layout in layouts() {
            for &(rows, cols) in &[(32, 64), (64, 128), (160, 6), (128, 192), (96, 384)] {
                if check_arrange("", &[rows, cols], layout).is_err() {
                    continue;
                }
                for element in [1, 2, 4] {
                    let shape = [matrices, rows, cols];
                    let plain: Vec<u8> = (0..matrices * rows * cols * element)
                        .map(|byte| (byte * 7 % 251) as u8)
                        .collect();
                    let held = arrange(&plain, &shape, element, layout).unwrap();

                    let runs = arrange_runs(rows, cols, element, layout).unwrap();
                    assert_eq!(
                        runs.apply(&plain, matrices).unwrap(),
                        held,
                        "{layout} {rows}x{cols}x{element}: arranged"
                    );
                    let runs = canonical_runs(rows, cols, element, layout).unwrap();
                    assert_eq!(
                        runs.apply(&held, matrices).unwrap(),
                        canonical(&held, &shape, element, layout).unwrap(),
                        "{layout} {rows}x{cols}x{element}: canonical"
                    );
                }
            }
        }
    }

    /// Row-major bytes of `shape` elements of `element` bytes, every byte distinct where it can be.
    fn plain(shape: &[usize], element: usize) -> Vec<u8> {
        let count = shape.iter().product::<usize>() * element;
        (0..count).map(|index| (index % 251) as u8 + 1).collect()
    }

    #[test]
    fn every_layout_converts_back_to_its_row_major_form() {
        let layouts = [
            Layout::new(Rows::Shuffled { gated: true }, Tiles::RowMajor),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::RowMajor),
            Layout::new(Rows::Stored, Tiles::BlockMajorK),
            Layout::new(Rows::Shuffled { gated: true }, Tiles::BlockMajorK),
            Layout::new(Rows::Shuffled { gated: false }, Tiles::BlockMajorK),
            Layout::new(Rows::Stored, Tiles::Swizzled),
        ];
        for layout in layouts {
            // A stack of two matrices whose rows and columns the layout's units divide, of two-
            // byte elements.
            let shape = [2, 64, 128];
            let bytes = plain(&shape, 2);
            let held = arrange(&bytes, &shape, 2, layout).unwrap();
            assert_eq!(
                canonical(&held, &shape, 2, layout).unwrap(),
                bytes,
                "{layout}"
            );
        }
    }

    #[test]
    fn swizzled_scales_pad_with_zeros_and_drop_the_padding_back() {
        // 130 rows of 6 one-byte scales: held as 256 rows of 8 columns.
        let layout = Layout::new(Rows::Stored, Tiles::Swizzled);
        let shape = [130, 6];
        let bytes = plain(&shape, 1);
        let held = arrange(&bytes, &shape, 1, layout).unwrap();
        assert_eq!(held.len(), 256 * 8);

        // Every byte the rows and columns hold lies once in the held form; the rest are zero.
        assert_eq!(held.iter().filter(|byte| **byte != 0).count(), 130 * 6);
        assert_eq!(canonical(&held, &shape, 1, layout).unwrap(), bytes);

        // A held form of other extents is refused.
        assert!(canonical(&held[..held.len() - 1], &shape, 1, layout).is_err());
    }

    /// A PCM sample converts to its nearest integer, ties to even, and clamps at both ends: a
    /// clip does not wrap, and the two ends are the values an audio codec actually reaches.
    #[test]
    fn a_sample_converts_to_the_nearest_sixteen_bit_integer() {
        let bytes: Vec<u8> = [
            0.0f32, 0.5, 1.5, 2.5, -0.5, -1.5, 32767.4, 32768.0, -32768.4, -40000.0, 3.0,
        ]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

        let converted = convert(DType::F32, DType::I16, &bytes, "pcm").unwrap();
        let samples: Vec<i16> = converted
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| i16::from_le_bytes(*pair))
            .collect();
        assert_eq!(
            samples,
            [0, 0, 2, 2, 0, -2, 32767, 32767, -32768, -32768, 3],
            "nearest with ties to even, saturated at both ends"
        );

        // And back: every one of those integers is a float exactly.
        let floats = to_f32(DType::I16, &converted, "pcm").unwrap();
        assert_eq!(
            floats,
            [
                0.0, 0.0, 2.0, 2.0, 0.0, -2.0, 32767.0, 32767.0, -32768.0, -32768.0, 3.0
            ]
        );
    }

    /// Every other pair that names I16 is refused, and the refusal names both types.
    #[test]
    fn a_sample_converts_only_to_and_from_f32() {
        for (from, to) in [
            (DType::BF16, DType::I16),
            (DType::I16, DType::BF16),
            (DType::F16, DType::I16),
            (DType::I16, DType::F16),
            (DType::U8, DType::I16),
            (DType::I16, DType::U8),
        ] {
            let error = convert(from, to, &[0u8; 2], "pcm").unwrap_err().to_string();
            assert!(
                error.contains(ops::abi::name(from)) && error.contains(ops::abi::name(to)),
                "{} to {} was refused without naming both: {error}",
                ops::abi::name(from),
                ops::abi::name(to)
            );
        }
    }

    /// A weight narrowed to BF16 rounds to the nearest value, ties to even, as the tensor
    /// library's conversion does.
    #[test]
    fn a_weight_narrowed_to_bf16_rounds_to_nearest_even() {
        // 1 + 2⁻⁸ + 2⁻⁹ lies three quarters of a BF16 step above one: the nearest value is the
        // next one up. 1 + 2⁻⁸ lies half a step above one: the tie goes to the even one.
        for (value, expected) in [
            (1.0_f32 + 2f32.powi(-8) + 2f32.powi(-9), 0x3f81_u16),
            (1.0_f32 + 2f32.powi(-8), 0x3f80),
        ] {
            let narrowed = convert(DType::F32, DType::BF16, &value.to_le_bytes(), "w").unwrap();
            assert_eq!(u16::from_le_bytes([narrowed[0], narrowed[1]]), expected);

            let library = Tensor::new(&[value], &tensor::Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
                .to_vec1::<bf16>()
                .unwrap();
            assert_eq!(library[0].to_bits(), expected);
        }
    }

    #[test]
    fn a_computed_table_s_bytes_are_its_elements_in_row_major_order() {
        let table = Tensor::arange(0_u32, 6, &tensor::Device::Cpu)
            .unwrap()
            .reshape((2, 3))
            .unwrap();
        // The transpose is a strided view: its bytes are the elements it names, in its order.
        let bytes = host_bytes("table", &table.t().unwrap()).unwrap();
        let elements: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        assert_eq!(elements, [0, 3, 1, 4, 2, 5]);
    }

    #[test]
    fn row_major_arrange_and_canonical_validate_byte_length() {
        let short = [0u8; 4];
        assert!(arrange(&short, &[2, 2], 2, Layout::ROW_MAJOR).is_err());
        assert!(canonical(&short, &[2, 2], 2, Layout::ROW_MAJOR).is_err());
        let ok = [1u8; 8];
        assert_eq!(arrange(&ok, &[2, 2], 2, Layout::ROW_MAJOR).unwrap(), ok);
    }
}
