//! `copy_pages`: the copies of an overwritten context's pages inside the device arena, every
//! layer field in one call (`hlse::context::CopyPages`, whose kernel a package registers).
//!
//! ```text
//! arena[into[f, r] ..][.. bytes[f]] = arena[from[f, pick[r]] ..][.. bytes[f]]
//!     pick[r] ≥ 0, both offsets name a page (non-negative as I64) and differ
//! ```
//!
//! The page columns are I64 byte offsets into the arena, `u64::MAX` for no page.

use crate::kernel::elements;
use crate::{Argument, Extents, Op, Operand, Span};

/// The arguments of `copy_pages`, in the order of `hlse::context::CopyPagesArgs`.
///
/// A call writes, of the arena, the pages of the rows it copies alone ([`Extents`]).
#[derive(Clone, crate::Args)]
#[listed]
#[extents]
pub struct PagesArgs {
    /// `[arena bytes]` u8: the device arena, written in place.
    #[written]
    pub arena: Operand,
    /// `[fields, rows]` i64: each row's page of each field that receives a copy.
    pub into: Operand,
    /// `[fields, sources]` i64: the pages a row's copy may come from.
    pub from: Operand,
    /// `[rows]` i32: the column of `from` each row's copy comes from, −1 for none.
    pub pick: Operand,
    /// `[fields]` i64: the bytes of one page of each field.
    pub bytes: Operand,
    /// The bytes of the largest page of any field, which no entry of `bytes` exceeds.
    pub page: u64,
}

impl PagesArgs {
    /// The arguments of a call as a package's kernel takes them, in field order
    /// ([`crate::Args::list`]): what a module's own call of `copy_pages` passes.
    ///
    /// # Errors
    ///
    /// A list of other arguments than the operator's.
    pub(crate) fn listed(arguments: &[Argument<'_>]) -> crate::Result<Self> {
        let refused = || {
            crate::Error::Shape(
                "copy_pages takes the arena written, four columns read and the largest page"
                    .to_owned(),
            )
        };
        let [
            Argument::Write(arena),
            Argument::Read(into),
            Argument::Read(from),
            Argument::Read(pick),
            Argument::Read(bytes),
            Argument::Integer(page),
        ] = arguments
        else {
            return Err(refused());
        };
        Ok(Self {
            arena: (*arena).clone(),
            into: (*into).clone(),
            from: (*from).clone(),
            pick: (*pick).clone(),
            bytes: (*bytes).clone(),
            page: u64::try_from(*page).map_err(|_| refused())?,
        })
    }
}

impl Extents for PagesArgs {
    /// A page of each field for each row, of `page` bytes at most, and no more than the arena.
    fn bounds(&self) -> Vec<u64> {
        let pages = self.into.numel();
        let arena = crate::comparison::whole_bytes(&self.arena).unwrap_or(0);
        vec![pages.saturating_mul(self.page).min(arena)]
    }

    /// The pages of the arena the kernel may write: for every row `r` that copies
    /// (`pick[r] ≥ 0`) and every field `f`, `bytes[f]` bytes from the offset `into[f, r]` when it
    /// names a page.
    ///
    /// # Errors
    ///
    /// A page that does not end inside the arena or is larger than `page`, or columns of other
    /// shapes than the kernel reads.
    fn spans(
        &self,
        read: &mut dyn FnMut(&Operand) -> crate::Result<Vec<u8>>,
    ) -> crate::Result<Vec<Vec<Span>>> {
        let refused = |reason: String| crate::Error::Shape(format!("copy_pages: {reason}"));
        let &[fields, rows] = self.into.dims() else {
            return Err(refused(format!("receiving pages {:?}", self.into.dims())));
        };
        let into: Vec<i64> = elements::<8>(&read(&self.into)?)
            .map(i64::from_ne_bytes)
            .collect();
        let pick: Vec<i32> = elements::<4>(&read(&self.pick)?)
            .map(i32::from_ne_bytes)
            .collect();
        let bytes: Vec<i64> = elements::<8>(&read(&self.bytes)?)
            .map(i64::from_ne_bytes)
            .collect();
        if into.len() != fields * rows || pick.len() != rows || bytes.len() != fields {
            return Err(refused(
                "the receiving pages, picks and page sizes disagree in their extents".to_owned(),
            ));
        }

        let arena = self.arena.numel();
        let mut pages = Vec::new();
        for row in (0..rows).filter(|&row| pick[row] >= 0) {
            for field in 0..fields {
                let (Ok(at), Ok(size)) = (
                    u64::try_from(into[field * rows + row]),
                    u64::try_from(bytes[field]),
                ) else {
                    continue;
                };
                if size > self.page {
                    return Err(refused(format!(
                        "a page of {size} bytes is larger than the {} the call states",
                        self.page
                    )));
                }
                if at.checked_add(size).is_none_or(|end| end > arena) {
                    return Err(refused(format!(
                        "a page of {size} bytes at {at} ends past the arena's {arena}"
                    )));
                }
                pages.push(Span { at, bytes: size });
            }
        }
        Ok(vec![Span::merged(pages)])
    }
}

/// The name of `index_put` (`layers::ops::IndexPut`), the operator of the shared layers a
/// module calls to write rows of a tensor in place:
///
/// ```text
/// into[at[i]] = source[i]    i < count, at[i] ≥ 0
/// ```
///
/// `source` is `[count, columns]` contiguous and `at` I64. `into` is `[rows, columns]` or
/// `[outer, inner, columns]`, its last axis contiguous and its leading axes at any strides: row
/// `r` of a three-axis `into` is `into[r / inner, r % inner]`. Its kernel is a package's; the
/// base states only what a call writes ([`PutArgs`]).
pub(crate) const INDEX_PUT: &str = "index_put";

/// The arguments of [`INDEX_PUT`], in the order of `layers::ops::IndexPutArgs`.
///
/// A call writes, of `into`, the rows `at` names alone ([`Extents`]).
#[derive(Clone)]
pub(crate) struct PutArgs {
    /// `[rows, columns]` or `[outer, inner, columns]`: written in place at the rows `at` names.
    pub into: Operand,
    /// `[count]` or longer, I64: the row of `into` each row of `source` goes to, −1 for none.
    pub at: Operand,
    /// `[count, columns]`: the rows written.
    pub source: Operand,
}

impl PutArgs {
    /// The arguments of a call as a package's kernel takes them, in field order: what a
    /// module's own call of [`INDEX_PUT`] passes.
    ///
    /// # Errors
    ///
    /// A list of other arguments than the operator's.
    pub(crate) fn listed(arguments: &[Argument<'_>]) -> crate::Result<Self> {
        let [
            Argument::Write(into),
            Argument::Read(at),
            Argument::Read(source),
        ] = arguments
        else {
            return Err(crate::Error::Shape(
                "index_put takes the tensor written, the rows and the source read".to_owned(),
            ));
        };
        Ok(Self {
            into: (*into).clone(),
            at: (*at).clone(),
            source: (*source).clone(),
        })
    }

    /// The bytes of one row of `into`.
    fn row_bytes(&self) -> Option<u64> {
        let columns = *self.into.dims().last()? as u64;
        Some(columns * crate::abi::bytes(self.into.dtype)?)
    }
}

impl Extents for PutArgs {
    /// A row of `into` for each row of `source`, and no more than `into`.
    fn bounds(&self) -> Vec<u64> {
        let whole = crate::comparison::whole_bytes(&self.into).unwrap_or(0);
        let count = self.source.dims().first().map_or(0, |&count| count as u64);
        vec![
            self.row_bytes()
                .map_or(whole, |row| count.saturating_mul(row).min(whole)),
        ]
    }

    /// The rows of `into` the kernel writes: row `at[i]` for every row `i` of `source` whose
    /// `at[i]` is non-negative, at `into`'s own strides.
    ///
    /// # Errors
    ///
    /// A row past `into`'s rows, an `into` of another layout than the kernel writes, or fewer
    /// rows in `at` than in `source`.
    fn spans(
        &self,
        read: &mut dyn FnMut(&Operand) -> crate::Result<Vec<u8>>,
    ) -> crate::Result<Vec<Vec<Span>>> {
        let refused = |reason: String| crate::Error::Shape(format!("index_put: {reason}"));
        // Each leading row of `into`, as (rows, inner, outer stride, row stride) in elements.
        let (rows, inner, outer, stride) = match (self.into.dims(), self.into.strides()) {
            (&[rows, _], &[stride, 1]) => (rows, 1, stride, 0),
            (&[outer, inner, _], &[outer_stride, stride, 1]) => {
                (outer * inner, inner, outer_stride, stride)
            }
            (dims, strides) => {
                return Err(refused(format!(
                    "rows of contiguous columns are written into {dims:?} at strides {strides:?}"
                )));
            }
        };
        let (Some(row), Some(width)) = (self.row_bytes(), crate::abi::bytes(self.into.dtype))
        else {
            return Err(refused("rows of no whole-byte elements".to_owned()));
        };
        if self.at.dtype != tensor::DType::I64 {
            return Err(refused(format!(
                "expected I64 row indices, got {:?}",
                self.at.dtype
            )));
        }
        let count = self.source.dims().first().copied().unwrap_or(0);
        let at: Vec<i64> = elements::<8>(&read(&self.at)?)
            .map(i64::from_ne_bytes)
            .collect();
        let Some(at) = at.get(..count) else {
            return Err(refused(format!(
                "{} rows named for {count} rows of the source",
                at.len()
            )));
        };

        let [inner, outer, stride] = [inner, outer, stride].map(|extent| extent as u64);
        let mut written = Vec::with_capacity(count);
        for target in at.iter().filter_map(|&target| usize::try_from(target).ok()) {
            if target >= rows {
                return Err(refused(format!("row {target} of {rows}")));
            }
            let target = target as u64;
            written.push(Span {
                at: (target / inner * outer + target % inner * stride) * width,
                bytes: row,
            });
        }
        Ok(vec![Span::merged(written)])
    }
}

/// Copies an overwritten context's pages inside the device arena.
pub struct CopyPages;

impl Op for CopyPages {
    const NAME: &'static str = "copy_pages";

    type Args<'a> = PagesArgs;
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use tensor::DType;

    use super::*;

    /// A module's call of `copy_pages`, as its kernel takes it: an arena of 4096 bytes, two
    /// fields of three rows, pages of 64 and 32 bytes, and the largest page `page`.
    fn listed_call(page: u64) -> PagesArgs {
        let at = |address: u64, dtype, dims: &[u64]| Operand::meta(address, dtype, dims);
        let (arena, into, from, pick, bytes) = (
            at(0x10_000, DType::U8, &[4096]),
            at(0x1000, DType::I64, &[2, 3]),
            at(0x2000, DType::I64, &[2, 1]),
            at(0x3000, DType::I32, &[3]),
            at(0x4000, DType::I64, &[2]),
        );
        PagesArgs::listed(&[
            Argument::Write(&arena),
            Argument::Read(&into),
            Argument::Read(&from),
            Argument::Read(&pick),
            Argument::Read(&bytes),
            Argument::Integer(i128::from(page)),
        ])
        .unwrap()
    }

    fn read(operand: &Operand) -> crate::Result<Vec<u8>> {
        // Field 0 receives at 0, 128 and 256, field 1 at 1024, no page and 2048; row 1 picks
        // nothing.
        let into: [i64; 6] = [0, 128, 256, 1024, -1, 2048];
        let pick: [i32; 3] = [0, -1, 0];
        let bytes: [i64; 2] = [64, 32];
        Ok(match operand.address() {
            0x1000 => into.iter().flat_map(|page| page.to_ne_bytes()).collect(),
            0x3000 => pick.iter().flat_map(|row| row.to_ne_bytes()).collect(),
            0x4000 => bytes.iter().flat_map(|size| size.to_ne_bytes()).collect(),
            address => panic!("the copy's spans read the operand at {address:#x}"),
        })
    }

    /// A copy writes, of the arena, each field's page of every row that picks a source, at most
    /// the largest page for each field of each row.
    #[test]
    fn a_copy_writes_the_pages_its_picked_rows_receive() {
        let call = listed_call(64);
        assert_eq!(call.bounds(), [2 * 3 * 64]);
        assert_eq!(
            call.spans(&mut read).unwrap(),
            [vec![
                Span { at: 0, bytes: 64 },
                Span { at: 256, bytes: 64 },
                Span {
                    at: 1024,
                    bytes: 32
                },
                Span {
                    at: 2048,
                    bytes: 32
                },
            ]]
        );
    }

    /// A call whose page sizes exceed the largest page it states names no parts, so its
    /// comparison refuses it rather than carve past the bound.
    #[test]
    fn a_page_larger_than_the_call_states_is_refused() {
        assert!(listed_call(32).spans(&mut read).is_err());
    }

    /// A put writes, of a three-axis view, the row each source row's target names at the view's
    /// own strides, and nothing for a target of −1; a target past the view's rows is refused.
    #[test]
    fn a_put_writes_the_rows_its_targets_name() {
        let at = |address: u64, dtype, dims: &[u64]| Operand::meta(address, dtype, dims);
        // Three blocks of four rows of two BF16 columns, the blocks 32 elements apart.
        let into = Operand::meta_strided(0x10_000, DType::BF16, &[3, 4, 2], &[32, 2, 1]);
        let (rows, source) = (
            at(0x1000, DType::I64, &[4]),
            at(0x2000, DType::BF16, &[3, 2]),
        );
        let call = PutArgs::listed(&[
            Argument::Write(&into),
            Argument::Read(&rows),
            Argument::Read(&source),
        ])
        .unwrap();
        let named = |targets: [i64; 4]| {
            move |operand: &Operand| -> crate::Result<Vec<u8>> {
                assert_eq!(operand.address(), 0x1000);
                Ok(targets.iter().flat_map(|row| row.to_ne_bytes()).collect())
            }
        };

        // Row 5 is block 1's row 1, row 0 block 0's; the fourth target is past the source's rows.
        assert_eq!(call.bounds(), [3 * 2 * 2]);
        assert_eq!(
            call.spans(&mut named([5, -1, 0, 11])).unwrap(),
            [vec![
                Span { at: 0, bytes: 4 },
                Span {
                    at: (32 + 2) * 2,
                    bytes: 4
                },
            ]]
        );
        assert!(call.spans(&mut named([12, 0, 0, 0])).is_err());

        // Dual-arena ring views on GB200 exceed `i32::MAX` rows (e.g. 167 GiB / 16 B > 10B rows).
        let huge_into = Operand::meta(0x20_000, DType::I32, &[12_000_000_000, 4]);
        let huge_rows = at(0x1000, DType::I64, &[2]);
        let huge_src = at(0x2000, DType::I32, &[2, 4]);
        let huge_call = PutArgs::listed(&[
            Argument::Write(&huge_into),
            Argument::Read(&huge_rows),
            Argument::Read(&huge_src),
        ])
        .unwrap();
        let high_row: i64 = 10_448_142_336;
        let huge_named = [high_row, -1];
        assert_eq!(
            huge_call
                .spans(&mut |operand: &Operand| {
                    assert_eq!(operand.address(), 0x1000);
                    Ok(huge_named
                        .iter()
                        .flat_map(|row| row.to_ne_bytes())
                        .collect())
                })
                .unwrap(),
            [vec![Span {
                at: (high_row as u64) * 16,
                bytes: 16,
            }]]
        );
    }
}
