//! The packed sequence a request is computed in: the row layout of its prompt, its conditions
//! and its generated audio and video, and the host tables each step reads of it.
//!
//! A request's **document** is its rows in reference order: the prompt's tokens, each condition's
//! audio rows and visual rows (keyframes first, then references), the generated audio's rows and
//! the generated video's patches (`packed_sequence.py` of the reference). A **layout** places the
//! document in the rows a step computes:
//!
//! - dense: the generated video first, then the generated audio, then the prompt and the
//!   conditions, then padding rows up to the layout's capacities;
//! - tiled (video sparse attention): every segment from a whole tile, a video segment's patches
//!   cut into tiles of its grid (`[frames, rows, columns]` tiles of [`VsaConfig::tile_shape`]), each
//!   tile's padding after its valid rows.
//!
//! A padding row holds the document's row count, past every document row. Everything here is
//! host arithmetic of integers and of FP64 coordinates rounded once to FP32, so it computes the
//! same values on every host.

use crate::config::{TransformerConfig, VsaConfig};
use crate::request::{
    AUDIO_CHANNELS, AUDIO_HOP, AUDIO_LATENTS_PER_SECOND, FPS, FRAMES, LATENT_COMPRESSION,
    PATCH_PIXELS, PATCH_SIDE,
};

/// The modality tag of a row, which picks its third of a block's modulation row.
pub(crate) const TAG_VIDEO: u32 = 0;
pub(crate) const TAG_TEXT: u32 = 1;
pub(crate) const TAG_AUDIO: u32 = 2;

/// The timestep group of a row: which level of the step's schedule modulates it.
pub(crate) const GROUP_VIDEO: u32 = 0;
pub(crate) const GROUP_AUDIO: u32 = 1;
pub(crate) const GROUP_VISUAL_CONDITION: u32 = 2;
pub(crate) const GROUP_AUDIO_CONDITION: u32 = 3;

/// The spatial coordinate scale of a raster's axis (`packed_sequence.py`'s `interp`).
const INTERP: f64 = 32.0;

/// The time a latent frame spans in rotary coordinates: `5 / 3` of its source frames, the first
/// latent frame one source frame and every later one four.
const FRAME_RESCALE: f64 = 5.0 / 3.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];

/// How a condition relates to the generated video.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// An image anchoring the first frame.
    FirstFrame,
    /// An image anchoring the last frame.
    LastFrame,
    /// Media conditioning the whole generation.
    Reference,
}

/// One condition of a request as its media was read: an image is one frame, audio alone has no
/// raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Condition {
    pub(crate) role: Role,
    pub(crate) frames: u32,
    pub(crate) height: u32,
    pub(crate) width: u32,
    /// Samples of the condition's soundtrack.
    pub(crate) audio_samples: u32,
}

/// What a request asks of the model, as its record states it: the base reads the client's
/// fields, probes the media and encodes the prompt, and the model lays the request out from these.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoRequest {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) frames: u32,
    pub(crate) fps: u32,
    /// Prompt tokens, vision tokens included.
    pub(crate) text_tokens: u32,
    pub(crate) conditions: Vec<Condition>,
    /// The prompt rows each image replaces: its first row and its rows.
    pub(crate) vision_spans: Vec<(u32, u32)>,
}

/// One latent tensor's extents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Latent {
    pub(crate) channels: u32,
    pub(crate) frames: u32,
    pub(crate) height: u32,
    pub(crate) width: u32,
}

impl Latent {
    /// The tensor's elements.
    pub(crate) fn elements(&self) -> usize {
        [self.channels, self.frames, self.height, self.width]
            .iter()
            .map(|extent| *extent as usize)
            .product()
    }
}

/// The layout a request is computed in: its latents and the capacities of its prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub(crate) video: Latent,
    pub(crate) audio: Latent,
    /// The prompt rows every layout of the deployment holds.
    pub(crate) text_rows: u32,
    /// The condition rows the request's rung holds.
    pub(crate) condition_rows: u32,
    /// Elements of every condition's draw, which lead the request's noise stream.
    pub(crate) condition_elements: u32,
}

impl Layout {
    /// The prefix's row of zeros: past the prompt's and the conditions' capacities.
    pub(crate) fn zero_row(&self) -> usize {
        (self.text_rows + self.condition_rows) as usize
    }
}

fn is_keyframe(condition: &Condition) -> bool {
    condition.role != Role::Reference
}

/// The patch grid `[latent frames, rows, columns]` of a condition's raster.
fn token_grid(condition: &Condition) -> [usize; 3] {
    if condition.width == 0 || condition.height == 0 {
        return [0; 3];
    }

    [
        FRAMES.latent_frames(condition.frames) as usize,
        (condition.height / PATCH_PIXELS) as usize,
        (condition.width / PATCH_PIXELS) as usize,
    ]
}

/// Audio latent steps of a condition's soundtrack.
fn audio_steps(condition: &Condition) -> usize {
    condition.audio_samples.div_ceil(AUDIO_HOP) as usize
}

/// A condition's audio rows and visual rows.
pub(crate) fn condition_rows(condition: &Condition) -> (usize, usize) {
    let [frames, rows, columns] = token_grid(condition);

    (
        AUDIO_CHANNELS as usize * audio_steps(condition),
        frames * rows * columns,
    )
}

/// The conditions in packed order: keyframes, then references, each in request order.
pub(crate) fn condition_order(request: &VideoRequest) -> Vec<usize> {
    let conditions = &request.conditions;
    let keyframes = (0..conditions.len()).filter(|index| is_keyframe(&conditions[*index]));
    let references = (0..conditions.len()).filter(|index| !is_keyframe(&conditions[*index]));

    keyframes.chain(references).collect()
}

/// The audio latent steps of a clip of `frames` video frames (a count of the frame rule): its
/// duration at [`FPS`] in steps of [`AUDIO_LATENTS_PER_SECOND`], rounded half to even.
pub(crate) fn clip_audio_steps(frames: u32) -> u32 {
    (f64::from(frames) * f64::from(AUDIO_LATENTS_PER_SECOND) / f64::from(FPS)).round_ties_even()
        as u32
}

/// The layout of `request` at the deployment's prompt capacity `text_rows` and the request's
/// condition rung `condition_rows`.
pub(crate) fn layout(
    request: &VideoRequest,
    transformer: &TransformerConfig,
    text_rows: u32,
    condition_rows: u32,
) -> Layout {
    let frames = FRAMES.align_up(request.frames);
    let steps = clip_audio_steps(frames);
    let condition_elements: usize = request
        .conditions
        .iter()
        .map(|condition| self::condition_rows(condition).1 * transformer.patch_width() as usize)
        .sum();

    Layout {
        video: Latent {
            channels: transformer.video_channels,
            frames: FRAMES.latent_frames(frames),
            height: request.height.next_multiple_of(PATCH_PIXELS) / LATENT_COMPRESSION,
            width: request.width.next_multiple_of(PATCH_PIXELS) / LATENT_COMPRESSION,
        },
        audio: Latent {
            channels: AUDIO_CHANNELS * transformer.audio_channels,
            frames: steps,
            height: 1,
            width: 1,
        },
        text_rows,
        condition_rows,
        condition_elements: condition_elements as u32,
    }
}

/// The generated video's patch grid.
fn target_grid(layout: &Layout) -> [usize; 3] {
    [
        layout.video.frames as usize,
        (layout.video.height / PATCH_SIDE) as usize,
        (layout.video.width / PATCH_SIDE) as usize,
    ]
}

/// The generated audio's latent steps.
fn target_audio_steps(layout: &Layout) -> usize {
    layout.audio.frames as usize
}

/// The rows of each segment of the document: the prompt's, each condition's audio and visual
/// rows in packed order, the generated audio's and the generated video's.
fn segment_rows(request: &VideoRequest, layout: &Layout) -> Vec<usize> {
    let mut rows = vec![request.text_tokens as usize];

    for index in condition_order(request) {
        let (audio, visual) = condition_rows(&request.conditions[index]);
        rows.extend([audio, visual]);
    }

    let [frames, height, width] = target_grid(layout);
    rows.extend([
        AUDIO_CHANNELS as usize * target_audio_steps(layout),
        frames * height * width,
    ]);
    rows
}

/// The document's rows.
pub(crate) fn document_rows(request: &VideoRequest, layout: &Layout) -> usize {
    segment_rows(request, layout).iter().sum()
}

/// The coordinates of a raster axis of `extent` latent cells, one per patch, centred on the
/// raster and scaled by the raster's area.
fn axis_grid(extent: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = extent as f64 / sqrt_area;
    let left = (1.0 - ratio) * 1.0 / 2.0;
    let right = left + ratio * 1.0;

    let count = extent / PATCH_SIDE as usize;
    let step = (right - left) / count as f64;

    (0..count)
        .map(|index| (index as f64 * step + left) * INTERP + 0.0)
        .collect()
}

fn axis_grids(height: usize, width: usize) -> (Vec<f64>, Vec<f64>) {
    let sqrt_area = ((height * width) as f64).sqrt();

    (axis_grid(height, sqrt_area), axis_grid(width, sqrt_area))
}

fn axis_ends(axis: &[f64]) -> (f64, f64) {
    (axis[0], axis[axis.len() - 1])
}

fn frame_span(frame: usize) -> f64 {
    FRAME_RESCALE * FRAME_PER_TOKEN[frame % FRAME_PER_TOKEN.len()]
}

fn video_span(frames: usize) -> f64 {
    (0..frames).map(frame_span).sum()
}

/// The time of each latent frame from `origin`.
fn video_times(frames: usize, origin: f64) -> Vec<f64> {
    let mut elapsed = 0.0_f64;
    (0..frames)
        .map(|frame| {
            let before = elapsed;
            elapsed += frame_span(frame);
            before * 1.0 + origin
        })
        .collect()
}

/// `(time, row, column)` of every patch of frames at `times` over the axes `rows` and `columns`.
fn video_positions(times: &[f64], rows: &[f64], columns: &[f64], out: &mut Vec<[f64; 3]>) {
    for time in times {
        for row in rows {
            for column in columns {
                out.push([*time, *row, *column]);
            }
        }
    }
}

/// The coordinates of an audio segment of `steps` steps per channel: both channels on one clock
/// from `origin`, at the two ends of the column axis.
fn audio_positions(steps: usize, origin: f64, (first, last): (f64, f64), out: &mut Vec<[f64; 3]>) {
    for column in [first, last] {
        for step in 0..steps {
            out.push([step as f64 * 1.0 + origin, 0.0, column]);
        }
    }
}

/// The rotary coordinates `(time, row, column)` of every document row.
pub(crate) fn positions(request: &VideoRequest, layout: &Layout) -> Vec<[f64; 3]> {
    let text_rows = request.text_tokens as usize;
    let [frames, _, _] = target_grid(layout);
    let (target_rows, target_columns) =
        axis_grids(layout.video.height as usize, layout.video.width as usize);
    let target_ends = axis_ends(&target_columns);

    // The clock the references leave: each advances it by its own span, in packed order.
    let order = condition_order(request);
    let advance = |condition: &Condition| -> f64 {
        let [frames, _, _] = token_grid(condition);

        match (frames, audio_steps(condition)) {
            (0, steps) => steps as f64,
            (1, _) => 1.0,
            (frames, steps) => (steps as f64).max(video_span(frames)),
        }
    };
    let target_origin = order
        .iter()
        .map(|index| &request.conditions[*index])
        .filter(|condition| !is_keyframe(condition))
        .fold(text_rows as f64, |origin, condition| {
            origin + advance(condition)
        });

    let mut out: Vec<[f64; 3]> = (0..text_rows).map(|row| [row as f64, 0.0, 0.0]).collect();
    let mut origin = text_rows as f64;

    for index in order {
        let condition = &request.conditions[index];
        let [condition_frames, height, width] = token_grid(condition);
        let steps = audio_steps(condition);

        // A keyframe: one frame of the generated video's grid, at the first frame's time or at
        // the last one's.
        if is_keyframe(condition) {
            let time = match condition.role {
                Role::FirstFrame => target_origin,
                _ => target_origin + video_span(frames) - FRAME_RESCALE,
            };
            video_positions(&[time], &target_rows, &target_columns, &mut out);
            continue;
        }

        // A reference's soundtrack sits at the ends of its own video's column axis, and a track
        // alone at the ends of the generated video's.
        let (rows, columns) = if condition_frames > 0 {
            axis_grids(height * PATCH_SIDE as usize, width * PATCH_SIDE as usize)
        } else {
            (target_rows.clone(), target_columns.clone())
        };

        if steps > 0 {
            let ends = match condition_frames {
                0 => target_ends,
                _ => axis_ends(&columns),
            };
            audio_positions(steps, origin, ends, &mut out);
        }
        if condition_frames > 0 {
            let times = video_times(condition_frames, origin);
            video_positions(&times, &rows, &columns, &mut out);
        }

        origin += advance(condition);
    }

    let steps = target_audio_steps(layout);
    if steps > 0 {
        audio_positions(steps, target_origin, target_ends, &mut out);
    }
    let times = video_times(frames, target_origin);
    video_positions(&times, &target_rows, &target_columns, &mut out);
    out
}

/// Each document row's modality tag; a prompt row an image replaced is a video row.
pub(crate) fn tags(request: &VideoRequest, layout: &Layout) -> Vec<u32> {
    let mut tags = vec![TAG_TEXT; request.text_tokens as usize];
    for (first, rows) in &request.vision_spans {
        for tag in &mut tags[*first as usize..(first + rows) as usize] {
            *tag = TAG_VIDEO;
        }
    }

    // After the prompt the segments alternate: each condition's audio and visual rows, then the
    // generated audio and video.
    for pair in segment_rows(request, layout)[1..].chunks(2) {
        tags.extend(std::iter::repeat_n(TAG_AUDIO, pair[0]));
        tags.extend(std::iter::repeat_n(TAG_VIDEO, pair[1]));
    }
    tags
}

/// Each document row's timestep group.
pub(crate) fn groups(request: &VideoRequest, layout: &Layout) -> Vec<u32> {
    let rows = segment_rows(request, layout);
    let generated = rows.len() - 2;

    let mut groups = vec![GROUP_VIDEO; rows[0]];
    for pair in rows[1..generated].chunks(2) {
        groups.extend(std::iter::repeat_n(GROUP_AUDIO_CONDITION, pair[0]));
        groups.extend(std::iter::repeat_n(GROUP_VISUAL_CONDITION, pair[1]));
    }
    groups.extend(std::iter::repeat_n(GROUP_AUDIO, rows[generated]));
    groups.extend(std::iter::repeat_n(GROUP_VIDEO, rows[generated + 1]));
    groups
}

/// The conditioning's row each document row of the prefix gathers: the prompt's rows, then the
/// conditions' after the prompt capacity; every generated row gathers the row of zeros.
pub(crate) fn prefix_index(request: &VideoRequest, layout: &Layout) -> Vec<u32> {
    let rows = segment_rows(request, layout);
    let generated = rows.len() - 2;

    let text = rows[0];
    let conditions: usize = rows[1..generated].iter().sum();
    let capacity = layout.text_rows as usize;
    let zero_row = layout.zero_row();

    let mut index: Vec<u32> = (0..text as u32).collect();
    index.extend((capacity..capacity + conditions).map(|row| row as u32));
    index.extend(std::iter::repeat_n(
        zero_row as u32,
        rows[generated] + rows[generated + 1],
    ));
    index
}

/// The rows of a dense layout aligned to `align` ranks.
pub(crate) fn dense_len(layout: &Layout, align: usize) -> usize {
    let [frames, height, width] = target_grid(layout);
    let rows = frames * height * width
        + AUDIO_CHANNELS as usize * target_audio_steps(layout)
        + layout.text_rows as usize
        + layout.condition_rows as usize;

    rows.next_multiple_of(align.max(1))
}

/// The document row each row of a dense layout holds: the generated video, the generated audio,
/// the prefix, then padding.
pub(crate) fn dense_rows(request: &VideoRequest, layout: &Layout, align: usize) -> Vec<u32> {
    let rows = segment_rows(request, layout);
    let document: usize = rows.iter().sum();

    let video = rows[rows.len() - 1];
    let audio = rows[rows.len() - 2];
    let prefix = document - audio - video;

    let mut order: Vec<u32> = (prefix + audio..document).map(|row| row as u32).collect();
    order.extend((prefix..prefix + audio).map(|row| row as u32));
    order.extend((0..prefix).map(|row| row as u32));
    order.extend(std::iter::repeat_n(
        document as u32,
        dense_len(layout, align) - document,
    ));
    order
}

fn grid_tiles(grid: [usize; 3], shape: [u32; 3]) -> usize {
    grid.iter()
        .zip(shape)
        .map(|(extent, tile)| extent.div_ceil(tile as usize))
        .product()
}

/// The rows of a tiled layout before the padding that whole intervals add.
pub(crate) fn tiled_len(layout: &Layout, vsa: &VsaConfig) -> usize {
    let tile = vsa.tile_rows as usize;
    let audio = AUDIO_CHANNELS as usize * target_audio_steps(layout);

    layout.text_rows as usize
        + layout.condition_rows as usize
        + audio.next_multiple_of(tile)
        + grid_tiles(target_grid(layout), vsa.tile_shape()) * tile
}

/// Calls `run` with each segment of the document in tile order: the tile it starts at, its
/// document rows, and its patch grid when it is a video tiled over it.
fn tile_runs(
    request: &VideoRequest,
    layout: &Layout,
    vsa: &VsaConfig,
    mut run: impl FnMut(usize, std::ops::Range<usize>, Option<[usize; 3]>),
) {
    let tile = vsa.tile_rows as usize;
    let shape = vsa.tile_shape();
    let dense_tiles = |rows: usize| rows.div_ceil(tile);

    let text = request.text_tokens as usize;
    run(0, 0..text, None);

    let mut tiles = layout.text_rows as usize / tile;
    let mut row = text;
    for index in condition_order(request) {
        let condition = &request.conditions[index];
        let (audio, visual) = condition_rows(condition);
        let grid = token_grid(condition);

        if audio > 0 {
            run(tiles, row..row + audio, None);
            tiles += dense_tiles(audio);
            row += audio;
        }
        if visual > 0 {
            // More than one latent frame is a video, tiled over its grid; a keyframe and an
            // image stay dense.
            let video = (!is_keyframe(condition) && grid[0] > 1).then_some(grid);
            run(tiles, row..row + visual, video);

            tiles += video.map_or(dense_tiles(visual), |grid| grid_tiles(grid, shape));
            row += visual;
        }
    }

    let audio = AUDIO_CHANNELS as usize * target_audio_steps(layout);
    let tiles = (layout.text_rows + layout.condition_rows) as usize / tile;
    if audio > 0 {
        run(tiles, row..row + audio, None);
    }

    let grid = target_grid(layout);
    run(
        tiles + dense_tiles(audio),
        row + audio..row + audio + grid.iter().product::<usize>(),
        Some(grid),
    );
}

/// The rows of a video segment from document row `first` over `grid`, cut into tiles of
/// `shape`: each tile's cells in raster order, then `pad` for the cells past the grid.
fn video_tile_rows(
    first: usize,
    grid: [usize; 3],
    shape: [u32; 3],
    pad: usize,
    out: &mut Vec<u32>,
) {
    let [frames, height, width] = grid;
    let [tile_frames, tile_height, tile_width] = shape.map(|extent| extent as usize);
    let across = [
        frames.div_ceil(tile_frames),
        height.div_ceil(tile_height),
        width.div_ceil(tile_width),
    ];

    for tile_frame in 0..across[0] {
        for tile_row in 0..across[1] {
            for tile_column in 0..across[2] {
                let start = out.len();
                for frame in tile_frame * tile_frames..(tile_frame + 1) * tile_frames {
                    for row in tile_row * tile_height..(tile_row + 1) * tile_height {
                        for column in tile_column * tile_width..(tile_column + 1) * tile_width {
                            if frame < frames && row < height && column < width {
                                out.push((first + (frame * height + row) * width + column) as u32);
                            }
                        }
                    }
                }
                let cells = tile_frames * tile_height * tile_width;
                out.extend(std::iter::repeat_n(pad as u32, cells - (out.len() - start)));
            }
        }
    }
}

/// The document row each row of a tiled layout holds.
pub(crate) fn tiled_rows(request: &VideoRequest, layout: &Layout, vsa: &VsaConfig) -> Vec<u32> {
    let tile = vsa.tile_rows as usize;
    let shape = vsa.tile_shape();
    let document = document_rows(request, layout);

    let mut out: Vec<u32> = Vec::new();
    tile_runs(request, layout, vsa, |first_tile, rows, grid| {
        // The tiles a capacity leaves between two segments hold padding.
        let filled = out.len();
        out.extend(std::iter::repeat_n(
            document as u32,
            first_tile * tile - filled,
        ));

        match grid {
            Some(grid) => video_tile_rows(rows.start, grid, shape, document, &mut out),
            None => {
                let len = rows.len();
                out.extend(rows.map(|row| row as u32));
                out.extend(std::iter::repeat_n(
                    document as u32,
                    len.next_multiple_of(tile) - len,
                ));
            }
        }
    });
    out
}

/// The tile tables of a tiled layout of `rows`: each tile's valid rows (U32), the video segment
/// it belongs to (I32, `-1` for none) and each segment's kept tiles (U32, zero past the last
/// segment).
pub(crate) fn tile_table(
    rows: &[u32],
    request: &VideoRequest,
    layout: &Layout,
    vsa: &VsaConfig,
) -> (Vec<u32>, Vec<i32>, Vec<u32>) {
    let tile = vsa.tile_rows as usize;
    let tiles = rows.len() / tile;
    let document = document_rows(request, layout) as u32;

    let sizes = rows
        .chunks(tile)
        .map(|chunk| chunk.iter().filter(|row| **row < document).count() as u32)
        .collect();

    // The tiles of each video segment, in tile order.
    let mut spans: Vec<std::ops::Range<usize>> = Vec::new();
    tile_runs(request, layout, vsa, |first_tile, _, grid| {
        if let Some(grid) = grid {
            spans.push(first_tile..first_tile + grid_tiles(grid, vsa.tile_shape()));
        }
    });

    let mut segments = vec![-1_i32; tiles];
    for (segment, span) in spans.iter().enumerate() {
        for entry in &mut segments[span.clone()] {
            *entry = segment as i32;
        }
    }

    // The last segment is the generated video's; the ones before it are references.
    let (reference_rate, target_rate) = vsa.keep_rates();
    let mut keep = vec![0_u32; tiles];
    for (segment, span) in spans.iter().enumerate() {
        let rate = match segment + 1 == spans.len() {
            true => target_rate,
            false => reference_rate,
        };
        keep[segment] = VsaConfig::kept_tiles(rate, span.len() as u32);
    }

    (sizes, segments, keep)
}

/// `document` gathered in the layout's order `rows`, a padding row reading `fill`.
pub(crate) fn packed<T: Copy>(document: &[T], rows: &[u32], fill: T) -> Vec<T> {
    rows.iter()
        .map(|row| document.get(*row as usize).copied().unwrap_or(fill))
        .collect()
}

/// The layout rows of the document rows `first..first + count`, in document order.
pub(crate) fn layout_rows_of(rows: &[u32], first: usize, count: usize) -> Vec<u32> {
    let mut places = vec![0_u32; count];
    for (place, row) in rows.iter().enumerate() {
        let row = *row as usize;
        if row >= first && row < first + count {
            places[row - first] = place as u32;
        }
    }
    places
}
