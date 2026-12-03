//! The resolution rule of a video family: how a display aspect resolves to the raster it generates, and
//! how an image is fitted onto a raster.
//!
//! A family states the rule's values once ([`ResolutionRule`]); the request processing resolves a
//! requested or a keyframe's aspect with it, and the family names the resolutions it serves by it.

use serde::{Deserialize, Serialize};

use super::Resolution;

/// How a display aspect resolves to a resolution.
///
/// The short edge starts at [`Self::short_edge`] pixels, an area above [`Self::max_pixels`] scales
/// both sides down, and each side rounds half to even to a multiple of [`Self::multiple`], at least
/// one multiple, so the final area may end up slightly above the cap. Only aspects from
/// [`Self::narrowest`] to [`Self::widest`] resolve. A family states the four values of its
/// resolution class.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolutionRule {
    /// The short edge a resolution starts at, in pixels: the resolution class the rule generates.
    pub short_edge: u32,
    /// The area above which both sides scale down, in pixels.
    pub max_pixels: u32,
    /// What every side is a multiple of, in pixels.
    pub multiple: u32,
    /// The narrowest aspect that resolves, as `(width, height)` of the ratio.
    pub narrowest: (u32, u32),
    /// The widest aspect that resolves, as `(width, height)` of the ratio.
    pub widest: (u32, u32),
}

/// An aspect the resolution rule cannot resolve ([`ResolutionRule::resolution`]).
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum ResolutionError {
    /// A side is zero, negative or not a number.
    #[error("aspect must be positive, got {width}:{height}")]
    NonPositive {
        /// The aspect's width.
        width: f64,
        /// The aspect's height.
        height: f64,
    },
    /// The width-to-height ratio lies outside the rule's range.
    #[error(
        "aspect {width}:{height} lies outside {}:{} to {}:{}",
        narrowest.0, narrowest.1, widest.0, widest.1
    )]
    OutOfRange {
        /// The aspect's width.
        width: f64,
        /// The aspect's height.
        height: f64,
        /// The narrowest aspect the rule resolves.
        narrowest: (u32, u32),
        /// The widest aspect the rule resolves.
        widest: (u32, u32),
    },
}

impl ResolutionRule {
    /// The narrowest width-to-height ratio that resolves.
    pub fn min_ratio(&self) -> f64 {
        f64::from(self.narrowest.0) / f64::from(self.narrowest.1)
    }

    /// The widest width-to-height ratio that resolves.
    pub fn max_ratio(&self) -> f64 {
        f64::from(self.widest.0) / f64::from(self.widest.1)
    }

    /// Whether a `width` x `height` raster lies within the rule's aspects, compared exactly in
    /// integers.
    pub fn admits(&self, width: u32, height: u32) -> bool {
        let (width, height) = (u64::from(width), u64::from(height));
        width * u64::from(self.widest.1) <= u64::from(self.widest.0) * height
            && width * u64::from(self.narrowest.1) >= u64::from(self.narrowest.0) * height
    }

    /// Resolves a display aspect into a resolution.
    ///
    /// Only the ratio of the arguments matters.
    ///
    /// # Errors
    ///
    /// Returns [`ResolutionError`] when the ratio is not finite and positive or lies outside the rule's
    /// range.
    pub fn resolution(
        &self,
        aspect_width: f64,
        aspect_height: f64,
    ) -> Result<Resolution, ResolutionError> {
        if !(aspect_width > 0.0 && aspect_height > 0.0) {
            return Err(ResolutionError::NonPositive {
                width: aspect_width,
                height: aspect_height,
            });
        }
        let ratio = aspect_width / aspect_height;
        if !(self.min_ratio()..=self.max_ratio()).contains(&ratio) {
            return Err(ResolutionError::OutOfRange {
                width: aspect_width,
                height: aspect_height,
                narrowest: self.narrowest,
                widest: self.widest,
            });
        }
        let short_edge = f64::from(self.short_edge);
        let (mut width, mut height) = if ratio >= 1.0 {
            (short_edge * ratio, short_edge)
        } else {
            (short_edge, short_edge / ratio)
        };
        let area = width * height;
        let max_pixels = f64::from(self.max_pixels);
        if area > max_pixels {
            // `powf(0.5)` rather than `sqrt` reproduces the reference's `** 0.5`.
            let scale = (max_pixels / area).powf(0.5);
            width *= scale;
            height *= scale;
        }
        Ok(Resolution {
            width: self.nearest_multiple(width),
            height: self.nearest_multiple(height),
        })
    }

    /// Rounds a side half to even to the nearest multiple of [`Self::multiple`], at least one
    /// multiple.
    pub fn nearest_multiple(&self, value: f64) -> u32 {
        let multiple = f64::from(self.multiple);
        // Sides stay far below `u32::MAX`, so the conversion is exact.
        ((value / multiple).round_ties_even() * multiple).max(multiple) as u32
    }
}

/// An aspect-preserving resize followed by a centred crop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CoverCrop {
    /// Width the image is resized to before cropping.
    pub width: u32,
    /// Height the image is resized to before cropping.
    pub height: u32,
    /// Left edge of the crop in the resized image.
    pub left: u32,
    /// Top edge of the crop in the resized image.
    pub top: u32,
}

/// The resize and centred crop of a `width` x `height` image that cover `resolution`.
///
/// The scale is the larger of the two side ratios; each resized side rounds half to even and never
/// falls below the resolution, and the crop is centred with floor division.
pub fn cover_crop(width: u32, height: u32, resolution: Resolution) -> CoverCrop {
    let scale = (f64::from(resolution.width) / f64::from(width))
        .max(f64::from(resolution.height) / f64::from(height));
    let resized_width = resolution
        .width
        .max((f64::from(width) * scale).round_ties_even() as u32);
    let resized_height = resolution
        .height
        .max((f64::from(height) * scale).round_ties_even() as u32);
    CoverCrop {
        width: resized_width,
        height: resized_height,
        left: (resized_width - resolution.width) / 2,
        top: (resized_height - resolution.height) / 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rule of a 512-pixel short edge, a cap of `512 * 896` pixels, a 64-pixel grid and aspects
    /// from 1:3 to 3:1.
    const RULE: ResolutionRule = ResolutionRule {
        short_edge: 512,
        max_pixels: 512 * 896,
        multiple: 64,
        narrowest: (1, 3),
        widest: (3, 1),
    };

    #[test]
    fn an_aspect_resolves_to_its_resolution_on_the_grid() {
        let resolution = |width, height| RULE.resolution(width, height).unwrap();
        // 910 x 512 exceeds the cap and scales by `sqrt(458752 / 466033)` to 903 x 508, which
        // round to 14 and 8 multiples of 64.
        assert_eq!(
            resolution(16.0, 9.0),
            Resolution {
                width: 896,
                height: 512
            }
        );
        // 683 x 512 is under the cap; 683 is 10.67 multiples and rounds to 11.
        assert_eq!(
            resolution(4.0, 3.0),
            Resolution {
                width: 704,
                height: 512
            }
        );
        assert_eq!(
            resolution(1.0, 1.0),
            Resolution {
                width: 512,
                height: 512
            }
        );
        let error = RULE.resolution(4.0, 1.0).unwrap_err();
        assert_eq!(error.to_string(), "aspect 4:1 lies outside 1:3 to 3:1");
        assert!(RULE.resolution(0.0, 1.0).is_err());
    }

    #[test]
    fn the_range_is_compared_exactly() {
        assert!(RULE.admits(300, 100) && RULE.admits(100, 300));
        assert!(!RULE.admits(301, 100) && !RULE.admits(100, 301));
    }

    #[test]
    fn a_cover_crop_covers_the_resolution_and_centres_it() {
        let crop = cover_crop(
            1000,
            1000,
            Resolution {
                width: 896,
                height: 512,
            },
        );
        assert_eq!(
            crop,
            CoverCrop {
                width: 896,
                height: 896,
                left: 0,
                top: 192
            }
        );
    }
}
