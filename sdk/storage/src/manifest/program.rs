//! Linear programs over nonnegative variables, minimized by the two-phase simplex method.
//!
//! The method is the textbook two-phase simplex algorithm (Dantzig; Chvátal, *Linear Programming*,
//! ch. 2–3) on a dense tableau with numerical safeguards from computational LP (Harris 1973; Maros,
//! *Computational Techniques of the Simplex Method*):
//!
//! - **Row equilibration.** Before slacks and artificials are attached, each row's constraint
//!   coefficients and bound are divided by the row's infinity norm so every initial row matches
//!   the unit scale of its slack and artificial column.
//! - **Relative tolerances & Harris two-pass ratio test.** Reduced costs and pivot candidates are
//!   tested against tolerances scaled by the relevant dot-product or column infinity norm so
//!   floating-point cancellation residuals (~`1e-14` of column magnitude) are never mistaken for
//!   structural pivots. On degenerate ties (`rhs == 0`), the Harris two-pass ratio test selects
//!   the largest numerically valid pivot instead of blindly pivoting on tiny coefficients.
//! - **Anti-cycling.** Whenever consecutive degenerate pivots reach the row count without strictly
//!   lowering the objective, pricing and tie-breaking switch to Bland's rule (least-index entering
//!   and leaving columns) until the objective strictly decreases again, guaranteeing finite
//!   termination on cycling programs such as Beale's while avoiding ill-conditioned pivots in
//!   normal execution.

use super::{Error, Result};

/// Relative threshold below which normalized coefficients, reduced costs, and residuals count as
/// zero.
pub(super) const TOLERANCE: f64 = 1e-9;

/// How a row's sum relates to its bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Relation {
    Equal,
    AtMost,
}

/// One row of a program: its terms (column, coefficient), relation and bound.
type Row = (Vec<(usize, f64)>, Relation, f64);

/// A linear program: rows over `columns` nonnegative variables.
pub(super) struct Program {
    columns: usize,
    rows: Vec<Row>,
}

impl Program {
    pub(super) fn new() -> Self {
        Self {
            columns: 0,
            rows: Vec::new(),
        }
    }

    /// A new variable, which is at least zero.
    pub(super) fn variable(&mut self) -> usize {
        self.columns += 1;
        self.columns - 1
    }

    /// The row `Σ coefficient · variable (relation) bound`.
    pub(super) fn row(&mut self, terms: Vec<(usize, f64)>, relation: Relation, bound: f64) {
        self.rows.push((terms, relation, bound));
    }

    /// The values of the variables at a vertex minimizing `Σ coefficient · variable` over the
    /// rows. Fails when no values meet the rows or the objective has no minimum.
    pub(super) fn minimize(&self, objective: &[(usize, f64)]) -> Result<Vec<f64>> {
        let mut tableau = Tableau::of(self);
        let artificials = tableau.artificial_columns();

        // Phase one: drive the artificials to zero.
        let mut cost = vec![0.0; tableau.width];
        for column in artificials.clone() {
            cost[column] = 1.0;
        }
        tableau.optimize(&cost, tableau.width)?;
        let artificial_scale = (artificials.len().max(1)) as f64;
        if tableau.value(&cost) > TOLERANCE * artificial_scale {
            return Err(Error::Manifest(
                "the copies' rates admit no division of the blocks".into(),
            ));
        }
        tableau.expel(artificials.clone());

        // Phase two: the objective, the artificials kept out of the basis.
        let mut cost = vec![0.0; tableau.width];
        for &(column, coefficient) in objective {
            cost[column] += coefficient;
        }
        tableau.optimize(&cost, artificials.start)?;
        let mut values = vec![0.0; self.columns];
        for (row, &basic) in tableau.basis.iter().enumerate() {
            if basic < self.columns {
                values[basic] = tableau.cells[row][tableau.width].max(0.0);
            }
        }
        Ok(values)
    }
}

/// A dense simplex tableau: one row per constraint, columns of the variables, then the slacks,
/// then the artificials, then the right-hand side; and the basic column of each row.
struct Tableau {
    cells: Vec<Vec<f64>>,
    basis: Vec<usize>,
    /// Columns before the right-hand side.
    width: usize,
    /// The first artificial column.
    artificial: usize,
}

impl Tableau {
    fn of(program: &Program) -> Self {
        let slacks = program
            .rows
            .iter()
            .filter(|(_, relation, _)| *relation == Relation::AtMost)
            .count();
        // A row starts with its slack basic when the slack's coefficient is +1 after the row is
        // made to have a nonnegative bound; every other row starts with an artificial.
        let needs_artificial =
            |(_, relation, bound): &Row| *relation == Relation::Equal || *bound < 0.0;
        let artificials = program
            .rows
            .iter()
            .filter(|row| needs_artificial(row))
            .count();
        let artificial = program.columns + slacks;
        let width = artificial + artificials;
        let mut cells = Vec::with_capacity(program.rows.len());
        let mut basis = Vec::with_capacity(program.rows.len());
        let (mut slack, mut next_artificial) = (program.columns, artificial);
        for row in &program.rows {
            let (terms, relation, bound) = row;
            let mut cells_row = vec![0.0; width + 1];
            for &(column, coefficient) in terms {
                cells_row[column] += coefficient;
            }
            cells_row[width] = *bound;

            // Equilibrate the constraint row to infinity-norm 1 before adding unit slack and
            // artificial columns so rows of differing physical scales share one conditioning scale.
            let mut row_norm = bound.abs();
            for &value in &cells_row[..program.columns] {
                row_norm = row_norm.max(value.abs());
            }
            if row_norm > 0.0 && row_norm != 1.0 {
                for value in &mut cells_row[..program.columns] {
                    *value /= row_norm;
                }
                cells_row[width] /= row_norm;
            }

            let slack_column = (*relation == Relation::AtMost).then(|| {
                slack += 1;
                slack - 1
            });
            if let Some(column) = slack_column {
                cells_row[column] = 1.0;
            }
            if *bound < 0.0 {
                for cell in &mut cells_row {
                    *cell = -*cell;
                }
            }
            if needs_artificial(row) {
                cells_row[next_artificial] = 1.0;
                basis.push(next_artificial);
                next_artificial += 1;
            } else {
                basis.push(slack_column.unwrap_or(width));
            }
            cells.push(cells_row);
        }
        Self {
            cells,
            basis,
            width,
            artificial,
        }
    }

    fn artificial_columns(&self) -> std::ops::Range<usize> {
        self.artificial..self.width
    }

    /// The objective `cost` at the current basis.
    fn value(&self, cost: &[f64]) -> f64 {
        self.basis
            .iter()
            .enumerate()
            .map(|(row, &basic)| cost[basic] * self.cells[row][self.width])
            .sum()
    }

    /// Pivot until no column below `limit` lowers `cost`.
    ///
    /// Uses steepest (most-negative) reduced-cost pricing paired with the Harris two-pass ratio
    /// test to prefer well-conditioned pivots on degenerate rows, switching automatically to
    /// Bland's rule whenever consecutive degenerate pivots reach the row count.
    fn optimize(&mut self, cost: &[f64], limit: usize) -> Result<()> {
        let rows = self.cells.len();
        let mut in_basis = vec![false; self.width];
        for &basic in &self.basis {
            in_basis[basic] = true;
        }
        let mut bland = false;
        let mut stalled: usize = 0;
        let mut prev_value = self.value(cost);

        loop {
            let mut entering: Option<usize> = None;
            let mut best_reduced = 0.0_f64;
            for column in 0..limit {
                if in_basis[column] {
                    continue;
                }
                let mut dot = 0.0_f64;
                let mut dot_abs = cost[column].abs();
                for (row, &basic) in self.basis.iter().enumerate() {
                    let cb = cost[basic];
                    if cb != 0.0 {
                        let term = cb * self.cells[row][column];
                        dot += term;
                        dot_abs += term.abs();
                    }
                }
                let reduced = cost[column] - dot;
                let red_tol = TOLERANCE * dot_abs.max(1.0);
                if reduced < -red_tol {
                    if bland {
                        entering = Some(column);
                        break;
                    }
                    if reduced < best_reduced {
                        best_reduced = reduced;
                        entering = Some(column);
                    }
                }
            }
            let Some(entering) = entering else {
                return Ok(());
            };

            // Scale pivot eligibility by the entering column's infinity norm so floating-point
            // cancellation noise of exact zero is never chosen as a pivot.
            let col_max = self
                .cells
                .iter()
                .map(|row| row[entering].abs())
                .fold(0.0_f64, f64::max);
            let pivot_tol = TOLERANCE * col_max.max(1.0);

            let leaving = if bland {
                let mut chosen: Option<(usize, f64)> = None;
                for row in 0..rows {
                    let coefficient = self.cells[row][entering];
                    if coefficient <= pivot_tol {
                        continue;
                    }
                    let rhs = self.cells[row][self.width].max(0.0);
                    let ratio = rhs / coefficient;
                    let ratio_tol = TOLERANCE * ratio.max(1.0);
                    let better = match chosen {
                        None => true,
                        Some((current, least)) => {
                            ratio < least - ratio_tol
                                || (ratio <= least + ratio_tol
                                    && self.basis[row] < self.basis[current])
                        }
                    };
                    if better {
                        chosen = Some((row, ratio));
                    }
                }
                chosen.map(|(row, _)| row)
            } else {
                // Harris two-pass ratio test: pass 1 bounds the maximum step within primal
                // feasibility tolerance `TOLERANCE`; pass 2 selects the largest pivot coefficient
                // among rows reaching that bound.
                let mut max_step: Option<f64> = None;
                for row in 0..rows {
                    let coefficient = self.cells[row][entering];
                    if coefficient <= pivot_tol {
                        continue;
                    }
                    let rhs = self.cells[row][self.width].max(0.0);
                    let step = (rhs + TOLERANCE) / coefficient;
                    max_step = Some(match max_step {
                        None => step,
                        Some(current) => current.min(step),
                    });
                }
                max_step.and_then(|bound| {
                    let mut best: Option<(usize, f64)> = None;
                    for row in 0..rows {
                        let coefficient = self.cells[row][entering];
                        if coefficient <= pivot_tol {
                            continue;
                        }
                        let rhs = self.cells[row][self.width].max(0.0);
                        if rhs / coefficient <= bound
                            && best.is_none_or(|(_, best_coef)| coefficient > best_coef)
                        {
                            best = Some((row, coefficient));
                        }
                    }
                    best.map(|(row, _)| row)
                })
            };

            let Some(row) = leaving else {
                return Err(Error::Manifest(
                    "the copies' makespan has no minimum".into(),
                ));
            };
            in_basis[self.basis[row]] = false;
            self.pivot(row, entering);
            in_basis[entering] = true;

            let cur_value = self.value(cost);
            if prev_value - cur_value > TOLERANCE * prev_value.abs().max(1.0) {
                stalled = 0;
                bland = false;
                prev_value = cur_value;
            } else {
                stalled += 1;
                if stalled >= rows.max(1) {
                    bland = true;
                }
            }
        }
    }

    /// Make `column` basic in `row`.
    fn pivot(&mut self, row: usize, column: usize) {
        let divisor = self.cells[row][column];
        for cell in &mut self.cells[row] {
            *cell /= divisor;
        }
        self.cells[row][column] = 1.0;
        let rhs = &mut self.cells[row][self.width];
        if *rhs < 0.0 && *rhs >= -TOLERANCE {
            *rhs = 0.0;
        }
        let pivot_row = self.cells[row].clone();
        for (other, cells) in self.cells.iter_mut().enumerate() {
            if other == row {
                continue;
            }
            let factor = cells[column];
            if factor == 0.0 {
                continue;
            }
            for (cell, pivot) in cells.iter_mut().zip(&pivot_row) {
                *cell -= factor * pivot;
            }
            cells[column] = 0.0;
            let rhs = &mut cells[self.width];
            if *rhs < 0.0 && *rhs >= -TOLERANCE {
                *rhs = 0.0;
            }
        }
        self.basis[row] = column;
    }

    /// Pivot every artificial still basic (at zero, after a feasible phase one) out for the
    /// best-conditioned column of the program; a row with no such column is redundant, and its
    /// artificial stays at zero, never entering again.
    fn expel(&mut self, artificials: std::ops::Range<usize>) {
        for row in 0..self.cells.len() {
            if !artificials.contains(&self.basis[row]) {
                continue;
            }
            let row_max = self.cells[row][..artificials.start]
                .iter()
                .map(|value| value.abs())
                .fold(0.0_f64, f64::max);
            let min_pivot = TOLERANCE * row_max.max(1.0);
            if let Some((column, _)) = self.cells[row][..artificials.start]
                .iter()
                .enumerate()
                .filter(|(_, value)| value.abs() > min_pivot)
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            {
                self.pivot(row, column);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Beale's program, on which the simplex method cycles forever under the rule of the most
    /// negative reduced cost (Beale 1955; Chvátal, *Linear Programming*, §3): the anti-cycling
    /// Bland fallback reaches its optimum, −5/4 at x4 = x6 = 1.
    #[test]
    fn beales_cycling_program_reaches_its_optimum() {
        let mut program = Program::new();
        let [x4, x5, x6, x7] = std::array::from_fn(|_| program.variable());
        program.row(
            vec![(x4, 0.25), (x5, -8.0), (x6, -1.0), (x7, 9.0)],
            Relation::AtMost,
            0.0,
        );
        program.row(
            vec![(x4, 0.5), (x5, -12.0), (x6, -0.5), (x7, 3.0)],
            Relation::AtMost,
            0.0,
        );
        program.row(vec![(x6, 1.0)], Relation::AtMost, 1.0);
        let objective = [(x4, -0.75), (x5, 20.0), (x6, -0.5), (x7, 6.0)];
        let values = program.minimize(&objective).unwrap();
        let value: f64 = objective
            .iter()
            .map(|&(column, coefficient)| coefficient * values[column])
            .sum();
        assert!((value + 1.25).abs() < 1e-9, "{value}: {values:?}");
        assert!((values[x4] - 1.0).abs() < 1e-9 && (values[x6] - 1.0).abs() < 1e-9);
    }

    /// Redundant and degenerate equations (one row the sum of two others, every bound of the
    /// other rows zero) leave an artificial basic at zero after phase one; phase two still finds
    /// the optimum. A program whose rows contradict each other has none.
    #[test]
    fn redundant_rows_are_solved_and_contradictory_rows_refused() {
        let mut program = Program::new();
        let [a, b, c] = std::array::from_fn(|_| program.variable());
        program.row(vec![(a, 1.0), (b, 1.0)], Relation::Equal, 2.0);
        program.row(vec![(c, 1.0)], Relation::Equal, 1.0);
        program.row(vec![(a, 1.0), (b, 1.0), (c, 1.0)], Relation::Equal, 3.0);
        program.row(vec![(a, 1.0), (c, -1.0)], Relation::AtMost, 0.0);
        let values = program.minimize(&[(b, 1.0)]).unwrap();
        assert!((values[a] - 1.0).abs() < 1e-9, "{values:?}");
        assert!((values[b] - 1.0).abs() < 1e-9 && (values[c] - 1.0).abs() < 1e-9);

        let mut program = Program::new();
        let a = program.variable();
        program.row(vec![(a, 1.0)], Relation::Equal, 2.0);
        program.row(vec![(a, 1.0)], Relation::AtMost, 1.0);
        assert!(program.minimize(&[(a, 1.0)]).is_err());
    }

    /// Regression: degenerate `rhs = 0` constraints mixing widely differing row scales (`1e-5`
    /// vs `1e4`) must stay feasible and reach the exact minimum instead of pivoting on
    /// floating-point cancellation noise in a zero-RHS row.
    #[test]
    fn degenerate_badly_scaled_program_avoids_noise_pivots_and_finds_optimum() {
        let mut program = Program::new();
        let t = program.variable();
        let x0 = program.variable();
        let x1 = program.variable();
        let y0 = program.variable();
        let y1 = program.variable();

        // Two demands: x0 + x1 = 1.0, y0 + y1 = 1e-5.
        program.row(vec![(x0, 1.0), (x1, 1.0)], Relation::Equal, 1.0);
        program.row(vec![(y0, 1.0), (y1, 1.0)], Relation::Equal, 1e-5);
        // Widely scaled degenerate resource rows (all RHS = 0.0).
        program.row(
            vec![(x0, 762.0), (y0, 1.0), (t, -1e4)],
            Relation::AtMost,
            0.0,
        );
        program.row(vec![(x1, 1.0), (y1, 1.0), (t, -1.0)], Relation::AtMost, 0.0);
        program.row(
            vec![(x0, 1e-4), (x1, 1e-4), (y0, 1e-4), (y1, 1e-4), (t, -1.0)],
            Relation::AtMost,
            0.0,
        );

        let values = program
            .minimize(&[(t, 1.0)])
            .expect("feasible badly-scaled degenerate LP must solve");
        // Optimal: y0 = 1e-5, y1 = 0 on link 0, and x0/x1 split so
        // (762*x0 + 1e-5) / 1e4 = x1 = 1 - x0  =>  t = (762 + 1e-5) / (1e4 + 762).
        let expected_t = (762.0 + 1e-5) / (1e4 + 762.0);
        assert!(
            (values[t] - expected_t).abs() < 1e-7,
            "t={} expected={expected_t} values={values:?}",
            values[t]
        );
        assert!(((values[x0] + values[x1]) - 1.0).abs() < 1e-9);
        assert!(((values[y0] + values[y1]) - 1e-5).abs() < 1e-9);
    }
}
