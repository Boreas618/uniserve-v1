//! Input staging stage: device input-block layout and fill, content/vision staging, and
//! per-slot device state tables for [`super::ModelRunner`].

pub(crate) mod columns;
pub(crate) mod content;
pub(crate) mod slots;

pub(crate) use columns::{
    BOUNDS, Column, Layout, PROGRESS_FIELDS, Refusal, SAMPLED_FIELDS, fill, idle, join, refusals,
    slot_row, without_writes,
};
pub(crate) use content::ContentState;
pub(crate) use slots::Slots;
