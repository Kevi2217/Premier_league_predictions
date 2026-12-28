/// Solve `matrix * x = rhs` for a symmetric positive definite matrix by Cholesky factorisation.
///
/// `matrix` is stored by rows and only its upper triangle is read. It is overwritten by the factor
/// U, where `matrix = U' U`, and `rhs` by the solution. Returns false if the matrix is not
/// positive definite. Zeros are skipped, so a leading diagonal block costs little.
pub fn solve_positive_definite(matrix: &mut [f64], rhs: &mut [f64]) -> bool {
    let size = rhs.len();
    assert_eq!(matrix.len(), size * size);
    for k in 0..size {
        let (done, below) = matrix.split_at_mut((k + 1) * size);
        let pivot_row = &mut done[k * size..];
        let pivot = pivot_row[k];
        if !(pivot > 0.0 && pivot.is_finite()) {
            return false;
        }
        let root = pivot.sqrt();
        for value in &mut pivot_row[k..] {
            *value /= root;
        }
        for (offset, row) in below.chunks_exact_mut(size).enumerate() {
            let i = k + 1 + offset;
            subtract_multiple(&mut row[i..], pivot_row[i], &pivot_row[i..]);
        }
        // Forward substitution for U' y = rhs, one column at a time.
        rhs[k] /= root;
        let solved = rhs[k];
        subtract_multiple(&mut rhs[k + 1..], solved, &pivot_row[k + 1..]);
    }
    for k in (0..size).rev() {
        let row = &matrix[k * size..(k + 1) * size];
        let known: f64 = row[k + 1..]
            .iter()
            .zip(&rhs[k + 1..])
            .map(|(u, x)| u * x)
            .sum();
        rhs[k] = (rhs[k] - known) / row[k];
    }
    true
}

fn subtract_multiple(target: &mut [f64], factor: f64, source: &[f64]) {
    if factor != 0.0 {
        for (t, s) in target.iter_mut().zip(source) {
            *t -= factor * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_by_hand() {
        // The lower triangle holds NaN to show that it is not read. The solution is (1, -1, 2).
        let gap = f64::NAN;
        let mut matrix = [4.0, 2.0, 0.0, gap, 5.0, 2.0, gap, gap, 3.0];
        let mut rhs = [2.0, 1.0, 4.0];
        assert!(solve_positive_definite(&mut matrix, &mut rhs));
        for (x, expected) in rhs.iter().zip([1.0, -1.0, 2.0]) {
            assert!((x - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn refuses_a_matrix_that_is_not_positive_definite() {
        for mut matrix in [[1.0, 2.0, 2.0, 1.0], [0.0; 4], [f64::NAN; 4]] {
            assert!(!solve_positive_definite(&mut matrix, &mut [1.0, 1.0]));
        }
    }
}
