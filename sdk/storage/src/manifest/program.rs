//! Linear programs over nonnegative variables, minimized by the two-phase simplex method.
//!
//! The method is the textbook one (Dantzig; Chvátal, *Linear Programming*, ch. 2–3) on a dense
//! tableau: every `≤` row takes a slack column, every row whose slack cannot start the basis
//! (an equation, or a row whose bound is negative) an artificial column; phase one minimizes
//! the artificials' sum, which is zero exactly when the program is feasible, and phase two
//! minimizes the objective from the feasible basis phase one leaves. Bland's rule (the entering
//! column of least index among those that improve, the leaving row of least basic index among
//! the ratio test's ties) keeps degenerate pivots from cycling, so both phases end. The optimum
//! is a vertex of the feasible region, exact but for the rounding of `f64` arithmetic, which
//! [`TOLERANCE`] absorbs; callers scale their numbers to order one.

use super::{Error, Result};

/// Coefficients and values below this count as zero.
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
        if tableau.value(&cost) > TOLERANCE * tableau.scale {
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
    /// The largest magnitude of the program's numbers, at least one.
    scale: f64,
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
        let mut scale = 1.0_f64;
        for row in &program.rows {
            let (terms, relation, bound) = row;
            let mut cells_row = vec![0.0; width + 1];
            for &(column, coefficient) in terms {
                cells_row[column] += coefficient;
                scale = scale.max(coefficient.abs());
            }
            cells_row[width] = *bound;
            scale = scale.max(bound.abs());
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
            scale,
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

    /// Pivot until no column below `limit` lowers `cost` (Bland's rule).
    fn optimize(&mut self, cost: &[f64], limit: usize) -> Result<()> {
        loop {
            // Reduced costs: cost less what the basis's columns pay for each column.
            let entering = (0..limit).find(|&column| {
                if self.basis.contains(&column) {
                    return false;
                }
                let reduced = cost[column]
                    - self
                        .basis
                        .iter()
                        .enumerate()
                        .map(|(row, &basic)| cost[basic] * self.cells[row][column])
                        .sum::<f64>();
                reduced < -TOLERANCE
            });
            let Some(entering) = entering else {
                return Ok(());
            };
            let mut leaving: Option<(usize, f64)> = None;
            for row in 0..self.cells.len() {
                let coefficient = self.cells[row][entering];
                if coefficient <= TOLERANCE {
                    continue;
                }
                let ratio = self.cells[row][self.width] / coefficient;
                let better = match leaving {
                    None => true,
                    Some((current, least)) => {
                        ratio < least - TOLERANCE
                            || (ratio <= least + TOLERANCE && self.basis[row] < self.basis[current])
                    }
                };
                if better {
                    leaving = Some((row, ratio));
                }
            }
            let Some((row, _)) = leaving else {
                return Err(Error::Manifest(
                    "the copies' makespan has no minimum".into(),
                ));
            };
            self.pivot(row, entering);
        }
    }

    /// Make `column` basic in `row`.
    fn pivot(&mut self, row: usize, column: usize) {
        let divisor = self.cells[row][column];
        for cell in &mut self.cells[row] {
            *cell /= divisor;
        }
        let pivot_row = self.cells[row].clone();
        for (other, cells) in self.cells.iter_mut().enumerate() {
            if other == row {
                continue;
            }
            let factor = cells[column];
            if factor.abs() <= f64::EPSILON {
                continue;
            }
            for (cell, pivot) in cells.iter_mut().zip(&pivot_row) {
                *cell -= factor * pivot;
            }
            cells[column] = 0.0;
        }
        self.basis[row] = column;
    }

    /// Pivot every artificial still basic (at zero, after a feasible phase one) out for a
    /// column of the program; a row with no such column is redundant, and its artificial stays
    /// at zero, never entering again.
    fn expel(&mut self, artificials: std::ops::Range<usize>) {
        for row in 0..self.cells.len() {
            if !artificials.contains(&self.basis[row]) {
                continue;
            }
            if let Some(column) =
                (0..artificials.start).find(|&column| self.cells[row][column].abs() > TOLERANCE)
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
    /// negative reduced cost (Beale 1955; Chvátal, *Linear Programming*, §3): Bland's rule
    /// reaches its optimum, −5/4 at x4 = x6 = 1.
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
}
