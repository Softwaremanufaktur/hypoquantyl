//! A plain 2D matrix of f64, stored column by column like MATLAB.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    /// Values column by column
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let mut m = Mat::zeros(rows, cols);
        for c in 0..cols {
            for r in 0..rows {
                m.data[c * rows + r] = f(r, c);
            }
        }
        m
    }

    /// Matrix whose columns are the given vectors [all the same length].
    pub fn from_cols(cols: &[Vec<f64>]) -> Self {
        let rows = cols.first().map_or(0, |c| c.len());
        assert!(
            cols.iter().all(|c| c.len() == rows),
            "columns differ in length"
        );
        Mat {
            rows,
            cols: cols.len(),
            data: cols.concat(),
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[c * self.rows + r]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[c * self.rows + r] = v;
    }

    pub fn col(&self, c: usize) -> &[f64] {
        &self.data[c * self.rows..(c + 1) * self.rows]
    }

    pub fn col_mut(&mut self, c: usize) -> &mut [f64] {
        let r = self.rows;
        &mut self.data[c * r..(c + 1) * r]
    }

    /// `flipud`: reverse the order of the rows.
    pub fn flipud(&self) -> Mat {
        Mat::from_fn(self.rows, self.cols, |r, c| self.get(self.rows - 1 - r, c))
    }

    pub fn map2(&self, o: &Mat, f: impl Fn(f64, f64) -> f64) -> Mat {
        assert_eq!((self.rows, self.cols), (o.rows, o.cols));
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(&a, &b)| f(a, b))
                .collect(),
        }
    }
}

/// `a \ b` for a tall matrix of full column rank: least squares through
/// Householder QR, as MATLAB does for rectangular systems.
pub fn lstsq(a: &Mat, b: &Mat) -> anyhow::Result<Mat> {
    let (m, n) = (a.rows, a.cols);
    if m < n || b.rows != m {
        anyhow::bail!(
            "least squares needs a tall matrix [{m}x{n}] and {m} rows on the right [got {}]",
            b.rows
        );
    }
    let mut r = a.clone();
    let mut q = b.clone();
    let scale = r.data.iter().fold(0.0f64, |s, v| s.max(v.abs()));
    for k in 0..n {
        // Householder vector for column k below the diagonal
        let norm = (k..m).map(|i| r.get(i, k).powi(2)).sum::<f64>().sqrt();
        if norm <= 1e-13 * scale.max(f64::MIN_POSITIVE) * (m as f64) {
            anyhow::bail!("least squares: matrix is rank deficient");
        }
        let alpha = if r.get(k, k) > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = (k..m).map(|i| r.get(i, k)).collect();
        v[0] -= alpha;
        let vv: f64 = v.iter().map(|x| x * x).sum();
        let reflect = |x: &mut Mat, c: usize| {
            let d: f64 = v
                .iter()
                .enumerate()
                .map(|(i, vi)| vi * x.get(k + i, c))
                .sum();
            let f = 2.0 * d / vv;
            for (i, vi) in v.iter().enumerate() {
                let y = x.get(k + i, c) - f * vi;
                x.set(k + i, c, y);
            }
        };
        for c in k..n {
            reflect(&mut r, c);
        }
        for c in 0..q.cols {
            reflect(&mut q, c);
        }
    }
    // Back substitution with the upper triangle
    let mut x = Mat::zeros(n, b.cols);
    for c in 0..b.cols {
        for i in (0..n).rev() {
            let s: f64 = ((i + 1)..n).map(|j| r.get(i, j) * x.get(j, c)).sum();
            x.set(i, c, (q.get(i, c) - s) / r.get(i, i));
        }
    }
    Ok(x)
}

#[cfg(test)]
mod lstsq_tests {
    use super::*;

    #[test]
    fn solves_an_overdetermined_system() {
        let a = Mat::from_fn(4, 2, |r, c| if c == 0 { 1.0 } else { r as f64 });
        let y = [2.1, 4.9, 8.1, 10.9];
        let b = Mat::from_fn(4, 1, |r, _| y[r]);
        let x = lstsq(&a, &b).unwrap();
        // numpy.linalg.lstsq gives intercept 2.06, slope 2.96
        assert!((x.get(0, 0) - 2.06).abs() < 1e-12, "{}", x.get(0, 0));
        assert!((x.get(1, 0) - 2.96).abs() < 1e-12, "{}", x.get(1, 0));
    }
}
