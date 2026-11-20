//! Pretty printing of tensors on host storage.
//!
//! This implementation follows the PyTorch tensor printer (`torch/_tensor_str.py`).

use crate::{CpuStorage, DType, DeviceLocation, Layout, WithDType};

/// What a tensor's description says about its device: nothing on the CPU, `, kind:ordinal` on a
/// backend device.
fn device_suffix(location: DeviceLocation) -> String {
    match location {
        DeviceLocation::Cpu => String::new(),
        DeviceLocation::Backend { kind, ordinal } => format!(", {kind}:{ordinal}"),
    }
}

/// Options for Tensor pretty printing.
#[derive(Debug, Clone)]
pub struct PrinterOptions {
    pub precision: usize,
    pub threshold: usize,
    pub edge_items: usize,
    pub line_width: usize,
    pub sci_mode: Option<bool>,
}

static PRINT_OPTS: std::sync::Mutex<PrinterOptions> =
    std::sync::Mutex::new(PrinterOptions::const_default());

impl PrinterOptions {
    const fn const_default() -> Self {
        Self {
            precision: 4,
            threshold: 1000,
            edge_items: 3,
            line_width: 80,
            sci_mode: None,
        }
    }
}

pub fn print_options() -> &'static std::sync::Mutex<PrinterOptions> {
    &PRINT_OPTS
}

/// The print options, locked for reading or writing.
#[expect(
    clippy::unwrap_used,
    reason = "the options are poisoned only by a panic while they were held, which is not               recovered from"
)]
fn locked_options() -> std::sync::MutexGuard<'static, PrinterOptions> {
    PRINT_OPTS.lock().unwrap()
}

pub fn set_print_options(options: PrinterOptions) {
    *locked_options() = options
}

pub fn set_print_options_default() {
    *locked_options() = PrinterOptions::const_default()
}

pub fn set_print_options_short() {
    *locked_options() = PrinterOptions {
        precision: 2,
        threshold: 1000,
        edge_items: 2,
        line_width: 80,
        sci_mode: None,
    }
}

pub fn set_print_options_full() {
    *locked_options() = PrinterOptions {
        precision: 4,
        threshold: usize::MAX,
        edge_items: 3,
        line_width: 80,
        sci_mode: None,
    }
}

pub fn set_line_width(line_width: usize) {
    locked_options().line_width = line_width
}

pub fn set_precision(precision: usize) {
    locked_options().precision = precision
}

pub fn set_edge_items(edge_items: usize) {
    locked_options().edge_items = edge_items
}

pub fn set_threshold(threshold: usize) {
    locked_options().threshold = threshold
}

pub fn set_sci_mode(sci_mode: Option<bool>) {
    locked_options().sci_mode = sci_mode
}

struct FmtSize {
    current_size: usize,
}

impl FmtSize {
    fn new() -> Self {
        Self { current_size: 0 }
    }

    fn final_size(self) -> usize {
        self.current_size
    }
}

impl std::fmt::Write for FmtSize {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.current_size += s.len();
        Ok(())
    }
}

fn layout_slice_at(layout: &Layout, index: usize) -> Layout {
    let dims = &layout.dims()[1..];
    let stride = &layout.stride()[1..];
    let start_offset = layout.start_offset() + index * layout.stride()[0];
    Layout::new(dims.into(), stride.to_vec(), start_offset)
}

fn collect_summarized<T: Copy>(slice: &[T], layout: &Layout, edge_items: usize, out: &mut Vec<T>) {
    let dims = layout.dims();
    match dims {
        [] => out.push(slice[layout.start_offset()]),
        [n] => {
            let stride = layout.stride()[0];
            let base = layout.start_offset();
            if *n > 2 * edge_items {
                for i in 0..edge_items {
                    out.push(slice[base + i * stride]);
                }
                for i in (*n - edge_items)..*n {
                    out.push(slice[base + i * stride]);
                }
            } else {
                for i in 0..*n {
                    out.push(slice[base + i * stride]);
                }
            }
        }
        _ => {
            if dims[0] > 2 * edge_items {
                for i in 0..edge_items {
                    collect_summarized(slice, &layout_slice_at(layout, i), edge_items, out);
                }
                for i in (dims[0] - edge_items)..dims[0] {
                    collect_summarized(slice, &layout_slice_at(layout, i), edge_items, out);
                }
            } else {
                for i in 0..dims[0] {
                    collect_summarized(slice, &layout_slice_at(layout, i), edge_items, out);
                }
            }
        }
    }
}

fn collect_all<T: Copy>(slice: &[T], layout: &Layout) -> Vec<T> {
    layout.strided_index().map(|i| slice[i]).collect()
}

trait TensorFormatter {
    type Elem: WithDType;

    fn fmt<W: std::fmt::Write>(&self, v: Self::Elem, max_w: usize, f: &mut W) -> std::fmt::Result;

    fn max_width(&self, values: &[Self::Elem]) -> usize {
        let mut max_width = 1;
        for &v in values {
            let mut fmt_size = FmtSize::new();
            let _ = self.fmt(v, 1, &mut fmt_size);
            max_width = usize::max(max_width, fmt_size.final_size());
        }
        max_width
    }

    fn write_newline_indent(i: usize, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        writeln!(f)?;
        for _ in 0..i {
            write!(f, " ")?
        }
        Ok(())
    }

    fn fmt_view(
        &self,
        (slice, layout): (&[Self::Elem], &Layout),
        indent: usize,
        max_w: usize,
        summarize: bool,
        po: &PrinterOptions,
        f: &mut std::fmt::Formatter,
    ) -> std::fmt::Result {
        let dims = layout.dims();
        let edge_items = po.edge_items;
        write!(f, "[")?;
        match dims {
            [] => {
                self.fmt(slice[layout.start_offset()], max_w, f)?;
            }
            [v] if summarize && *v > 2 * edge_items => {
                let stride = layout.stride()[0];
                let base = layout.start_offset();
                for i in 0..edge_items {
                    self.fmt(slice[base + i * stride], max_w, f)?;
                    write!(f, ", ")?;
                }
                write!(f, "...")?;
                for i in (*v - edge_items)..*v {
                    write!(f, ", ")?;
                    self.fmt(slice[base + i * stride], max_w, f)?;
                }
            }
            [v] => {
                let elements_per_line = usize::max(1, po.line_width / (max_w + 2));
                let stride = layout.stride()[0];
                let base = layout.start_offset();
                for i in 0..*v {
                    if i > 0 {
                        if i % elements_per_line == 0 {
                            write!(f, ",")?;
                            Self::write_newline_indent(indent, f)?;
                        } else {
                            write!(f, ", ")?;
                        }
                    }
                    self.fmt(slice[base + i * stride], max_w, f)?;
                }
            }
            _ => {
                if summarize && dims[0] > 2 * edge_items {
                    for i in 0..edge_items {
                        self.fmt_view(
                            (slice, &layout_slice_at(layout, i)),
                            indent + 1,
                            max_w,
                            summarize,
                            po,
                            f,
                        )?;
                        write!(f, ",")?;
                        Self::write_newline_indent(indent, f)?;
                    }
                    write!(f, "...")?;
                    Self::write_newline_indent(indent, f)?;
                    for i in (dims[0] - edge_items)..dims[0] {
                        self.fmt_view(
                            (slice, &layout_slice_at(layout, i)),
                            indent + 1,
                            max_w,
                            summarize,
                            po,
                            f,
                        )?;
                        if i + 1 != dims[0] {
                            write!(f, ",")?;
                            Self::write_newline_indent(indent, f)?;
                        }
                    }
                } else {
                    for i in 0..dims[0] {
                        self.fmt_view(
                            (slice, &layout_slice_at(layout, i)),
                            indent + 1,
                            max_w,
                            summarize,
                            po,
                            f,
                        )?;
                        if i + 1 != dims[0] {
                            write!(f, ",")?;
                            Self::write_newline_indent(indent, f)?;
                        }
                    }
                }
            }
        }
        write!(f, "]")?;
        Ok(())
    }
}

struct FloatFormatter<S: WithDType> {
    int_mode: bool,
    sci_mode: bool,
    precision: usize,
    _phantom: std::marker::PhantomData<S>,
}

impl<S> FloatFormatter<S>
where
    S: WithDType + num_traits::Float + std::fmt::Display,
{
    fn new(values: &[S], po: &PrinterOptions) -> Self {
        let mut int_mode = true;
        let mut sci_mode = false;

        let finite: Vec<S> = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && !v.is_zero())
            .collect();
        if !finite.is_empty() {
            let mut nonzero_finite_min = S::max_value();
            let mut nonzero_finite_max = S::min_value();
            for &v in &finite {
                let v = v.abs();
                if v < nonzero_finite_min {
                    nonzero_finite_min = v;
                }
                if v > nonzero_finite_max {
                    nonzero_finite_max = v;
                }
            }
            for &value in &finite {
                if value.ceil() != value {
                    int_mode = false;
                    break;
                }
            }
            if let Some(v1) = S::from(1000.)
                && let Some(v2) = S::from(1e8)
                && let Some(v3) = S::from(1e-4)
            {
                sci_mode = nonzero_finite_max / nonzero_finite_min > v1
                    || nonzero_finite_max > v2
                    || nonzero_finite_min < v3;
            }
        }
        if let Some(v) = po.sci_mode {
            sci_mode = v;
        }
        Self {
            int_mode,
            sci_mode,
            precision: po.precision,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<S> TensorFormatter for FloatFormatter<S>
where
    S: WithDType + num_traits::Float + std::fmt::Display + std::fmt::LowerExp,
{
    type Elem = S;

    fn fmt<W: std::fmt::Write>(&self, v: Self::Elem, max_w: usize, f: &mut W) -> std::fmt::Result {
        if self.sci_mode {
            write!(f, "{v:width$.prec$e}", width = max_w, prec = self.precision)
        } else if self.int_mode {
            if v.is_finite() {
                write!(f, "{v:width$.0}.", width = max_w - 1)
            } else {
                write!(f, "{v:max_w$.0}")
            }
        } else {
            write!(f, "{v:width$.prec$}", width = max_w, prec = self.precision)
        }
    }
}

struct IntFormatter<S: WithDType> {
    _phantom: std::marker::PhantomData<S>,
}

impl<S: WithDType> IntFormatter<S> {
    fn new() -> Self {
        Self {
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<S> TensorFormatter for IntFormatter<S>
where
    S: WithDType + std::fmt::Display,
{
    type Elem = S;

    fn fmt<W: std::fmt::Write>(&self, v: Self::Elem, max_w: usize, f: &mut W) -> std::fmt::Result {
        write!(f, "{v:max_w$}")
    }
}

fn fmt_debug_typed<T: WithDType>(
    slice: &[T],
    layout: &Layout,
    dtype: DType,
    location: DeviceLocation,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    let device_str = device_suffix(location);
    write!(f, "Tensor[")?;
    match layout.dims() {
        [] => write!(f, "{}", slice[layout.start_offset()])?,
        [s] if *s < 10 => {
            let stride = layout.stride()[0];
            let base = layout.start_offset();
            for i in 0..*s {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", slice[base + i * stride])?;
            }
        }
        dims => {
            write!(f, "dims ")?;
            for (i, d) in dims.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{d}")?;
            }
        }
    }
    write!(f, "; {}{}]", dtype.as_str(), device_str)
}

pub(crate) fn format_debug(
    storage: Option<&CpuStorage>,
    layout: &Layout,
    dtype: DType,
    location: DeviceLocation,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    if dtype == DType::F4 {
        return write!(f, "Tensor[{:?}; dtype={}]", layout.shape(), dtype.as_str());
    }
    let Some(storage) = storage else {
        let device_str = device_suffix(location);
        write!(f, "Tensor[dims ")?;
        for (i, d) in layout.dims().iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{d}")?;
        }
        return write!(f, "; {}{}]", dtype.as_str(), device_str);
    };
    match storage {
        CpuStorage::U8(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::U32(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::I16(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::I32(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::I64(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::BF16(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::F16(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::F32(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::F64(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::F8E4M3(s) => fmt_debug_typed(s, layout, dtype, location, f),
        CpuStorage::F4(_) => write!(f, "Tensor[{:?}; dtype={}]", layout.shape(), dtype.as_str()),
    }
}

fn fmt_display_int<S: WithDType>(
    slice: &[S],
    layout: &Layout,
    summarize: bool,
    po: &PrinterOptions,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    let tf: IntFormatter<S> = IntFormatter::new();
    let sample = if summarize {
        let mut out = Vec::new();
        collect_summarized(slice, layout, po.edge_items, &mut out);
        out
    } else {
        collect_all(slice, layout)
    };
    let max_w = tf.max_width(&sample);
    tf.fmt_view((slice, layout), 1, max_w, summarize, po, f)?;
    writeln!(f)
}

fn fmt_display_float<S: WithDType + num_traits::Float + std::fmt::Display + std::fmt::LowerExp>(
    slice: &[S],
    layout: &Layout,
    summarize: bool,
    po: &PrinterOptions,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    let sample = if summarize {
        let mut out = Vec::new();
        collect_summarized(slice, layout, po.edge_items, &mut out);
        out
    } else {
        collect_all(slice, layout)
    };
    let tf = FloatFormatter::<S>::new(&sample, po);
    let max_w = tf.max_width(&sample);
    tf.fmt_view((slice, layout), 1, max_w, summarize, po, f)?;
    writeln!(f)
}

pub(crate) fn format_display(
    storage: Option<&CpuStorage>,
    layout: &Layout,
    dtype: DType,
    location: DeviceLocation,
    f: &mut std::fmt::Formatter,
) -> std::fmt::Result {
    let po = locked_options();
    let summarize = dtype != DType::F4 && layout.shape().elem_count() > po.threshold;
    if dtype == DType::F4 {
        writeln!(f, "[packed {} elements]", dtype.as_str())?;
    } else if let Some(storage) = storage {
        match storage {
            CpuStorage::U8(s) => fmt_display_int(s, layout, summarize, &po, f)?,
            CpuStorage::U32(s) => fmt_display_int(s, layout, summarize, &po, f)?,
            CpuStorage::I16(s) => fmt_display_int(s, layout, summarize, &po, f)?,
            CpuStorage::I32(s) => fmt_display_int(s, layout, summarize, &po, f)?,
            CpuStorage::I64(s) => fmt_display_int(s, layout, summarize, &po, f)?,
            CpuStorage::BF16(s) => fmt_display_float(s, layout, summarize, &po, f)?,
            CpuStorage::F16(s) => fmt_display_float(s, layout, summarize, &po, f)?,
            CpuStorage::F32(s) => fmt_display_float(s, layout, summarize, &po, f)?,
            CpuStorage::F64(s) => fmt_display_float(s, layout, summarize, &po, f)?,
            CpuStorage::F8E4M3(s) => fmt_display_float(s, layout, summarize, &po, f)?,
            CpuStorage::F4(_) => writeln!(f, "[packed {} elements]", dtype.as_str())?,
        }
    }
    let device_str = device_suffix(location);
    write!(
        f,
        "Tensor[{:?}, {}{}]",
        layout.dims(),
        dtype.as_str(),
        device_str
    )
}
