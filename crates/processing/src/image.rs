//! Image input of a chat family, as request processing lowers it.
//!
//! A chat template writes one placeholder token where a message's image stands. Request processing
//! replaces that placeholder by the image's block: the block takes as many cache rows as the
//! family's vision tower encodes the image to, and advances the rotary position of the text after
//! it by its span. Both follow from the image's size by the family's processor rule, which the
//! family states once ([`ImageProcessor::block`]); the worker sizes the image by the same rule when
//! it encodes it ([`ImageProcessor::grid`]), lays its pixels out as the processor does
//! ([`ImageProcessor::patches`]) and places the block's rows at the processor's rotary coordinates
//! ([`ImageProcessor::coordinates`]).

/// The block an image takes in a request's context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageBlock {
    /// Cache rows the block writes: the tower's merged rows of the image.
    pub tokens: u32,
    /// Logical positions the block spans: the advance of the rotary position of the text after
    /// it.
    pub positions: u32,
}

/// How a processor lays an image's pixels out as the patch rows its encoder reads, as
/// Hugging Face's image processors emit `pixel_values`: one row a patch of the grid, channel-major
/// (`channels · temporal · side²`), each element `(pixel / 255 - mean) / std`, the patches of each
/// `merge × merge` block together, and a temporal patch short of frames repeating the last one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImagePatches {
    /// Pixels a patch spans along each side.
    pub side: u32,
    /// Frames a temporal patch spans: an image is one frame repeated.
    pub temporal: u32,
    /// Patches a merge block spans along each side: the patches one block row of the encoder
    /// merges.
    pub merge: u32,
    /// The raster's channels.
    pub channels: u32,
    /// The per-channel means and standard deviations of the normalization.
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// A chat family's image processor, bound to one checkpoint's processor files.
pub trait ImageProcessor: Send + Sync {
    /// The token text the family's chat template writes for one image, which the image's block
    /// replaces.
    fn placeholder(&self) -> &str;

    /// The text a chat template that flattens message content to a string is given for one
    /// image: the family's own image markup around [`ImageProcessor::placeholder`], as the
    /// template writes it for an image part it reads itself.
    fn markup(&self) -> &str;

    /// The block an image of `width` x `height` pixels takes.
    ///
    /// # Errors
    ///
    /// Refuses an image the processor cannot size, naming why.
    fn block(&self, width: u32, height: u32) -> Result<ImageBlock, String>;

    /// The patch grid `[time, rows, columns]` an image of `width` x `height` pixels is resized
    /// to: the grid its block's rows are encoded from.
    ///
    /// # Errors
    ///
    /// As [`ImageProcessor::block`].
    fn grid(&self, width: u32, height: u32) -> Result<[u32; 3], String>;

    /// How the processor lays an image's pixels out as patch rows.
    fn patches(&self) -> ImagePatches;

    /// The most rows a block takes: the block of the largest image the processor sizes.
    fn max_tokens(&self) -> u32;

    /// The rotary coordinates of the rows of a block of `grid`, the block starting at position
    /// 0: one vector of the block's rows per rotary axis. A block starting at position `p` takes
    /// these plus `p` on every axis, and the text after it continues from `p` plus the block's
    /// [`ImageBlock::positions`].
    ///
    /// # Errors
    ///
    /// A grid that is not whole merge blocks.
    fn coordinates(&self, grid: [u32; 3]) -> Result<Vec<Vec<i32>>, String>;
}

/// The image side of a chat family, as request processing serves it.
pub trait ImageFamily: Send + Sync {
    /// The checkpoint files the processor reads, relative to the checkpoint's root.
    fn processor_files(&self) -> &'static [&'static str];

    /// Binds the processor to the contents of [`ImageFamily::processor_files`], in that order,
    /// with the deployment's processor options (`mm_processor_kwargs`), which the family alone
    /// reads and validates.
    ///
    /// # Errors
    ///
    /// Fails when the files are not the family's processor files, or the options are not the
    /// family's.
    fn bind(
        &self,
        files: &[String],
        options: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<Box<dyn ImageProcessor>, String>;
}
