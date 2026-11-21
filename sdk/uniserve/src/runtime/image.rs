//! The image processor interface: how a multimodal model sizes an image into its context block,
//! computes its patch grid, normalizes its patch rows, and assigns rotary coordinates.
//!
//! Unlike chat [`Processor`](crate::processor::Processor), an [`ImageProcessor`] is consulted on
//! device ranks as well as on the request host because worker ranks size vision graph buckets and
//! lay out patch rows from it. Registrations via [`crate::register::image_processor`] therefore
//! stay in the module's device slice.

use std::marker::PhantomData;

use serde::{Deserialize, Serialize};

use crate::checkpoint::Checkpoint;
use crate::interface::{self, Interface, output, unknown};
use crate::{Error, Result, abi};

/// The block an image takes in a request's context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageBlock {
    /// Cache rows the block writes: the vision tower's merged rows of the image.
    pub tokens: u32,
    /// Logical positions the block spans: the advance of the rotary position of the text after it.
    pub positions: u32,
}

/// How a processor lays an image's pixels out as patch rows (`pixel_values`): one row per patch of
/// the grid, channel-major (`channels * temporal * side^2`), each element `(pixel / 255 - mean) /
/// std`, the patches of each `merge x merge` block grouped together.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ImagePatches {
    /// Pixels a patch spans along each side.
    pub side: u32,
    /// Frames a temporal patch spans: an image is one frame repeated.
    pub temporal: u32,
    /// Patches a merge block spans along each side.
    pub merge: u32,
    /// Raster channel count.
    pub channels: u32,
    /// Per-channel normalization means.
    pub mean: [f32; 3],
    /// Per-channel normalization standard deviations.
    pub std: [f32; 3],
}

/// A model package's image processor, opened over a checkpoint's files.
pub trait ImageProcessor: Sized + 'static {
    /// Opens the image processor over the checkpoint's files.
    fn open(checkpoint: &Checkpoint) -> Result<Self>;

    /// The block an image of `width` x `height` pixels takes in a request's context.
    fn block(&self, width: u32, height: u32) -> Result<ImageBlock>;

    /// The patch grid `[time, rows, columns]` an image of `width` x `height` pixels resizes to.
    fn grid(&self, width: u32, height: u32) -> Result<[u32; 3]>;

    /// How the processor lays an image's pixels out as patch rows.
    fn patches(&self) -> ImagePatches;

    /// The maximum merged rows a single image block takes.
    fn max_tokens(&self) -> u32;

    /// The rotary coordinates of the merged rows of a block of `grid` starting at position 0:
    /// one vector of length `rows` per rotary axis.
    fn coordinates(&self, grid: [u32; 3]) -> Result<Vec<Vec<i32>>>;
}

/// An image processor as the base calls it without its concrete Rust type.
pub trait ImageProcessing {
    fn open(&self, checkpoint: &Checkpoint) -> Result<u64>;
    fn block(&self, processor: u64, width: u32, height: u32) -> Result<ImageBlock>;
    fn grid(&self, processor: u64, width: u32, height: u32) -> Result<[u32; 3]>;
    fn patches(&self, processor: u64) -> Result<ImagePatches>;
    fn max_tokens(&self, processor: u64) -> Result<u32>;
    fn coordinates(&self, processor: u64, grid: [u32; 3]) -> Result<Vec<Vec<i32>>>;
}

impl Interface for dyn ImageProcessing {
    const NAME: &'static str = "ImageProcessor";
    const METHODS: &'static [&'static str] = &[
        "open",
        "block",
        "grid",
        "patches",
        "max_tokens",
        "coordinates",
    ];
    const ACCESS: &'static [interface::Access] = &[
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
        interface::Access::Read,
    ];

    fn dispatch(processing: &mut Self, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        match method {
            // open(checkpoint) -> opaque handle that lives for the instance's lifetime.
            0 => {
                let checkpoint: u32 = abi::decode(input)?;
                let handle = processing.open(&Checkpoint::from_handle(checkpoint))?;
                output(&handle)
            }
            // block(processor, width, height) -> ImageBlock
            1 => {
                let (processor, width, height): (u64, u32, u32) = abi::decode(input)?;
                output(&processing.block(processor, width, height)?)
            }
            // grid(processor, width, height) -> [u32; 3]
            2 => {
                let (processor, width, height): (u64, u32, u32) = abi::decode(input)?;
                output(&processing.grid(processor, width, height)?)
            }
            // patches(processor) -> ImagePatches
            3 => {
                let processor: u64 = abi::decode(input)?;
                output(&processing.patches(processor)?)
            }
            // max_tokens(processor) -> u32
            4 => {
                let processor: u64 = abi::decode(input)?;
                output(&processing.max_tokens(processor)?)
            }
            // coordinates(processor, grid) -> Vec<Vec<i32>>
            5 => {
                let (processor, grid): (u64, [u32; 3]) = abi::decode(input)?;
                output(&processing.coordinates(processor, grid)?)
            }
            other => Err(unknown(Self::NAME, other)),
        }
    }
}

/// An opened image processor tagged by its lexical type name rather than `TypeId` so host-only
/// edits in other modules of the same model crate never perturb the device slice digest.
#[repr(C)]
struct Opened<P> {
    name: &'static str,
    processor: P,
}

/// The [`ImageProcessing`] adapter for concrete processor `P`.
pub(crate) struct Typed<P>(PhantomData<P>);

impl<P> Typed<P> {
    pub(crate) const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<P: ImageProcessor> Typed<P> {
    fn processor(handle: u64) -> Result<&'static P> {
        let ptr = handle as usize as *const &'static str;
        // SAFETY: `handle` was returned by `Typed::open` as a leaked `Box<Opened<P>>` whose
        // first `#[repr(C)]` field is `name: &'static str`.
        let name = unsafe { *ptr };
        if name != std::any::type_name::<P>() {
            return Err(Error::new(
                "the image processor was opened by another architecture",
            ));
        }
        // SAFETY: `name` matched `type_name::<P>()`, so `handle` points to `Opened<P>`.
        Ok(unsafe { &(*(handle as usize as *const Opened<P>)).processor })
    }
}

impl<P: ImageProcessor> ImageProcessing for Typed<P> {
    fn open(&self, checkpoint: &Checkpoint) -> Result<u64> {
        let opened = Opened {
            name: std::any::type_name::<P>(),
            processor: P::open(checkpoint)?,
        };
        Ok(Box::into_raw(Box::new(opened)) as usize as u64)
    }

    fn block(&self, processor: u64, width: u32, height: u32) -> Result<ImageBlock> {
        Self::processor(processor)?.block(width, height)
    }

    fn grid(&self, processor: u64, width: u32, height: u32) -> Result<[u32; 3]> {
        Self::processor(processor)?.grid(width, height)
    }

    fn patches(&self, processor: u64) -> Result<ImagePatches> {
        Ok(Self::processor(processor)?.patches())
    }

    fn max_tokens(&self, processor: u64) -> Result<u32> {
        Ok(Self::processor(processor)?.max_tokens())
    }

    fn coordinates(&self, processor: u64, grid: [u32; 3]) -> Result<Vec<Vec<i32>>> {
        Self::processor(processor)?.coordinates(grid)
    }
}
