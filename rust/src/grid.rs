//! Grid and vector operations used by the velocity and REGR steps, written to
//! match the MATLAB functions they replace.

use crate::matlab::linspace;
use crate::matrix::Mat;

/// `fspecial('disk', rad)`: averaging filter shaped like a disk, with pixels
/// on the edge weighted by how much of them lies inside.
pub fn fspecial_disk(rad: f64) -> Mat {
    let crad = (rad - 0.5).ceil() as isize;
    let n = (2 * crad + 1) as usize;
    let r2 = rad * rad;
    let mut s = Mat::zeros(n, n);
    for (i, y) in (-crad..=crad).enumerate() {
        for (j, x) in (-crad..=crad).enumerate() {
            let maxxy = (x.abs().max(y.abs())) as f64;
            let minxy = (x.abs().min(y.abs())) as f64;
            let m1 = if r2 < (maxxy + 0.5).powi(2) + (minxy - 0.5).powi(2) {
                minxy - 0.5
            } else {
                (r2 - (maxxy + 0.5).powi(2)).sqrt()
            };
            let m2 = if r2 > (maxxy - 0.5).powi(2) + (minxy + 0.5).powi(2) {
                minxy + 0.5
            } else {
                (r2 - (maxxy - 0.5).powi(2)).sqrt()
            };
            let on_edge = (r2 < (maxxy + 0.5).powi(2) + (minxy + 0.5).powi(2)
                && r2 > (maxxy - 0.5).powi(2) + (minxy - 0.5).powi(2))
                || (minxy == 0.0 && maxxy - 0.5 < rad && maxxy + 0.5 >= rad);
            let mut v = 0.0;
            if on_edge {
                let (a1, a2) = ((m1 / rad).asin(), (m2 / rad).asin());
                v = r2 * (0.5 * (a2 - a1) + 0.25 * ((2.0 * a2).sin() - (2.0 * a1).sin()))
                    - (maxxy - 0.5) * (m2 - m1)
                    + (m1 - minxy + 0.5);
            }
            if (maxxy + 0.5).powi(2) + (minxy + 0.5).powi(2) < r2 {
                v += 1.0;
            }
            s.set(i, j, v);
        }
    }
    let c = crad as usize;
    s.set(
        c,
        c,
        (std::f64::consts::PI * r2).min(std::f64::consts::PI / 2.0),
    );
    let cr = crad as f64;
    if crad > 0 && rad > cr - 0.5 && r2 < (cr - 0.5).powi(2) + 0.25 {
        let m1 = (r2 - (cr - 0.5).powi(2)).sqrt();
        let m1n = m1 / rad;
        let sg0 =
            2.0 * (r2 * (0.5 * m1n.asin() + 0.25 * (2.0 * m1n.asin()).sin()) - m1 * (cr - 0.5));
        let e = 2 * c;
        s.set(e, c, sg0);
        s.set(c, e, sg0);
        s.set(c, 0, sg0);
        s.set(0, c, sg0);
        s.set(e - 1, c, s.get(e - 1, c) - sg0);
        s.set(c, e - 1, s.get(c, e - 1) - sg0);
        s.set(c, 1, s.get(c, 1) - sg0);
        s.set(1, c, s.get(1, c) - sg0);
    }
    s.set(c, c, s.get(c, c).min(1.0));
    let tot: f64 = s.data.iter().sum();
    s.data.iter_mut().for_each(|v| *v /= tot);
    s
}

/// `imfilter(m, k, 'replicate')`: filter [correlation] with edge values
/// repeated outwards.
pub fn imfilter_replicate(m: &Mat, k: &Mat) -> Mat {
    let (cr, cc) = ((k.rows / 2) as isize, (k.cols / 2) as isize);
    Mat::from_fn(m.rows, m.cols, |r, c| {
        let mut s = 0.0;
        for kc in 0..k.cols {
            let cc2 = (c as isize + kc as isize - cc).clamp(0, m.cols as isize - 1) as usize;
            for kr in 0..k.rows {
                let rr = (r as isize + kr as isize - cr).clamp(0, m.rows as isize - 1) as usize;
                s += k.get(kr, kc) * m.get(rr, cc2);
            }
        }
        s
    })
}

/// `interpolateGrid(m, 'fsmth', rad)` without resizing: disk smoothing.
pub fn smooth_disk(m: &Mat, rad: f64) -> Mat {
    if rad > 0.0 {
        imfilter_replicate(m, &fspecial_disk(rad))
    } else {
        m.clone()
    }
}

/// `isoutlier(v, 'mean', 'ThresholdFactor', thr)`: values more than thr
/// standard deviations from the mean.
pub fn isoutlier_mean(v: &[f64], thr: f64) -> Vec<bool> {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    v.iter().map(|x| (x - mean).abs() > thr * sd).collect()
}

/// Piecewise cubic through (x, y), as MATLAB's `spline` [not-a-knot ends]:
/// a line for 2 points, a parabola for 3.
pub struct Spline {
    x: Vec<f64>,
    /// Per piece: value, slope, second and third coefficient at the left end
    c: Vec<[f64; 4]>,
}

impl Spline {
    pub fn new(x: &[f64], y: &[f64]) -> Option<Spline> {
        let n = x.len();
        if n < 2 || y.len() != n {
            return None;
        }
        let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let dd: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();
        let s: Vec<f64> = match n {
            2 => vec![dd[0], dd[0]],
            3 => {
                // Parabola through the 3 points
                let c2 = (dd[1] - dd[0]) / (x[2] - x[0]);
                vec![dd[0] - c2 * dx[0], dd[0] + c2 * dx[0], dd[1] + c2 * dx[1]]
            }
            _ => {
                // Slopes from the tridiagonal system of MATLAB's spline.m
                let x31 = x[2] - x[0];
                let xn = x[n - 1] - x[n - 3];
                let (mut a, mut b, mut c, mut r) =
                    (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                b[0] = dx[1];
                c[0] = x31;
                r[0] = ((dx[0] + 2.0 * x31) * dx[1] * dd[0] + dx[0] * dx[0] * dd[1]) / x31;
                for i in 1..n - 1 {
                    a[i] = dx[i];
                    b[i] = 2.0 * (dx[i] + dx[i - 1]);
                    c[i] = dx[i - 1];
                    r[i] = 3.0 * (dx[i] * dd[i - 1] + dx[i - 1] * dd[i]);
                }
                a[n - 1] = xn;
                b[n - 1] = dx[n - 3];
                r[n - 1] = (dx[n - 2] * dx[n - 2] * dd[n - 3]
                    + (2.0 * xn + dx[n - 2]) * dx[n - 3] * dd[n - 2])
                    / xn;
                thomas(&a, &b, &c, &r)
            }
        };
        let c = (0..n - 1)
            .map(|i| {
                let c4 = (s[i] + s[i + 1] - 2.0 * dd[i]) / (dx[i] * dx[i]);
                let c3 = (dd[i] - s[i]) / dx[i] - dx[i] * c4;
                [y[i], s[i], c3, c4]
            })
            .collect();
        Some(Spline { x: x.to_vec(), c })
    }

    /// Value at xq; outside the points, the end pieces are extended.
    pub fn eval(&self, xq: f64) -> f64 {
        let n = self.x.len();
        let k = self.x[..n - 1]
            .partition_point(|&v| v <= xq)
            .saturating_sub(1)
            .min(n - 2);
        let t = xq - self.x[k];
        let [a, b, c, d] = self.c[k];
        a + t * (b + t * (c + t * d))
    }
}

/// Tridiagonal solve: a = below, b = diagonal, c = above the diagonal.
fn thomas(a: &[f64], b: &[f64], c: &[f64], r: &[f64]) -> Vec<f64> {
    let n = b.len();
    let (mut cp, mut rp) = (vec![0.0; n], vec![0.0; n]);
    cp[0] = c[0] / b[0];
    rp[0] = r[0] / b[0];
    for i in 1..n {
        let m = b[i] - a[i] * cp[i - 1];
        cp[i] = if i < n - 1 { c[i] / m } else { 0.0 };
        rp[i] = (r[i] - a[i] * rp[i - 1]) / m;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = rp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = rp[i] - cp[i] * x[i + 1];
    }
    x
}

/// `fillmissing(m, 'spline')`: in each column, replace NaNs with a spline
/// through the other values of that column.
pub fn fillmissing_spline(m: &mut Mat) {
    for c in 0..m.cols {
        let col = m.col_mut(c);
        if !col.iter().any(|v| v.is_nan()) {
            continue;
        }
        let (xs, ys): (Vec<f64>, Vec<f64>) = col
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, &v)| ((i + 1) as f64, v))
            .unzip();
        if let Some(s) = Spline::new(&xs, &ys) {
            for (i, v) in col.iter_mut().enumerate() {
                if v.is_nan() {
                    *v = s.eval((i + 1) as f64);
                }
            }
        }
    }
}

/// `gradient(v)` of a vector: central differences inside, one-sided at the
/// ends.
pub fn gradient(v: &[f64]) -> Vec<f64> {
    let n = v.len();
    match n {
        0 => Vec::new(),
        1 => vec![0.0],
        _ => (0..n)
            .map(|i| match i {
                0 => v[1] - v[0],
                _ if i == n - 1 => v[n - 1] - v[n - 2],
                _ => (v[i + 1] - v[i - 1]) / 2.0,
            })
            .collect(),
    }
}

/// `interpolateVector(v, n)`: v linearly resampled to n points.
pub fn interpolate_vector(v: &[f64], n: usize) -> Vec<f64> {
    let m = v.len();
    if m == 0 {
        return vec![f64::NAN; n];
    }
    if m == 1 {
        return vec![v[0]; n];
    }
    linspace(1.0, m as f64, n)
        .into_iter()
        .map(|q| {
            let k = ((q.floor() as usize).max(1) - 1).min(m - 2);
            let t = q - (k + 1) as f64;
            v[k] + (v[k + 1] - v[k]) * t
        })
        .collect()
}

/// Cubic convolution weights [Keys, a = -0.5], as MATLAB's 'cubic'.
fn keys_weights(t: f64) -> [f64; 4] {
    [
        ((2.0 - t) * t - 1.0) * t / 2.0,
        ((3.0 * t - 5.0) * t * t + 2.0) / 2.0,
        ((4.0 - 3.0 * t) * t + 1.0) * t / 2.0,
        (t - 1.0) * t * t / 2.0,
    ]
}

/// Resample evenly spaced values to n evenly spaced values over the same
/// range with cubic convolution; past the ends, values are extended as
/// f(0) = 3 f(1) - 3 f(2) + f(3).
pub fn cubic_resample(v: &[f64], n: usize) -> Vec<f64> {
    let m = v.len();
    if m == n {
        return v.to_vec();
    }
    if m < 3 {
        // Too few points for cubic: linear
        return interpolate_vector(v, n);
    }
    let at = |i: isize| -> f64 {
        if i < 0 {
            3.0 * v[0] - 3.0 * v[1] + v[2]
        } else if i as usize >= m {
            3.0 * v[m - 1] - 3.0 * v[m - 2] + v[m - 3]
        } else {
            v[i as usize]
        }
    };
    linspace(0.0, (m - 1) as f64, n)
        .into_iter()
        .map(|s| {
            let k = (s.floor() as isize).clamp(0, m as isize - 2);
            let w = keys_weights(s - k as f64);
            w[0] * at(k - 1) + w[1] * at(k) + w[2] * at(k + 1) + w[3] * at(k + 2)
        })
        .collect()
}

/// `interpolateGrid(m, 'xtrp', cols, 'ytrp', rows)`: grid resized with cubic
/// convolution in each direction.
pub fn resize_cubic(m: &Mat, rows: usize, cols: usize) -> Mat {
    let tall: Vec<Vec<f64>> = (0..m.cols)
        .map(|c| cubic_resample(m.col(c), rows))
        .collect();
    let mut out = Mat::zeros(rows, cols);
    for r in 0..rows {
        let row: Vec<f64> = tall.iter().map(|c| c[r]).collect();
        for (c, v) in cubic_resample(&row, cols).into_iter().enumerate() {
            out.set(r, c, v);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::approx_constant)] // 0.3183 is a MATLAB output, not 1/pi
    fn disk_radius_1_matches_matlab() {
        // fspecial('disk', 1) in MATLAB, to 4 decimals
        let k = fspecial_disk(1.0);
        let want = [
            0.0251, 0.1453, 0.0251, 0.1453, 0.3183, 0.1453, 0.0251, 0.1453, 0.0251,
        ];
        for (a, b) in k.data.iter().zip(want) {
            assert!((a - b).abs() < 5e-5, "{:?}", k.data);
        }
    }

    #[test]
    fn disk_radius_3_shape() {
        let k = fspecial_disk(3.0);
        assert_eq!((k.rows, k.cols), (7, 7));
        assert!((k.data.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Full pixels weigh 1 / (pi r^2); corners are outside
        assert!((k.get(3, 3) - 1.0 / (std::f64::consts::PI * 9.0)).abs() < 1e-4);
        assert_eq!(k.get(0, 0), 0.0);
        // Edge pixels: the part of the pixel inside the circle, by numerical
        // integration, divided by the disk area
        let inside = |x0: f64, y0: f64| {
            let n = 2000;
            let mut a = 0.0;
            for i in 0..n {
                let x = x0 - 0.5 + (i as f64 + 0.5) / n as f64;
                let top = (9.0 - x * x).max(0.0).sqrt().clamp(y0 - 0.5, y0 + 0.5);
                a += (top - (y0 - 0.5)) / n as f64;
            }
            a / (std::f64::consts::PI * 9.0)
        };
        for (r, c, x, y) in [
            (0, 3, 0.0, 3.0),
            (0, 2, 1.0, 3.0),
            (0, 1, 2.0, 3.0),
            (1, 1, 2.0, 2.0),
        ] {
            assert!(
                (k.get(r, c) - inside(x, y)).abs() < 2e-4,
                "({r},{c}): {} vs {}",
                k.get(r, c),
                inside(x, y)
            );
        }
    }

    #[test]
    fn spline_reproduces_a_cubic() {
        let x: Vec<f64> = (1..=7).map(|i| i as f64 * 1.3).collect();
        let f = |t: f64| 2.0 - t + 0.5 * t * t - 0.1 * t * t * t;
        let y: Vec<f64> = x.iter().map(|&t| f(t)).collect();
        let s = Spline::new(&x, &y).unwrap();
        for q in [0.5, 2.0, 4.4, 8.9, 10.0] {
            assert!((s.eval(q) - f(q)).abs() < 1e-9, "at {q}");
        }
        let s3 = Spline::new(&x[..3], &y[..3]).unwrap();
        let p = |t: f64| t * t;
        let s3b = Spline::new(&[1.0, 2.0, 4.0], &[1.0, 4.0, 16.0]).unwrap();
        assert!((s3b.eval(3.0) - p(3.0)).abs() < 1e-12 && s3.eval(x[1]) == y[1]);
    }

    #[test]
    fn fillmissing_fills_interior_and_ends() {
        let mut m = Mat::from_cols(&[vec![f64::NAN, 2.0, 3.0, f64::NAN, 5.0, 6.0]]);
        fillmissing_spline(&mut m);
        assert!(
            (m.get(0, 0) - 1.0).abs() < 1e-12 && (m.get(3, 0) - 4.0).abs() < 1e-12,
            "{m:?}"
        );
    }

    #[test]
    fn outliers() {
        let mut v = vec![0.0; 20];
        v[3] = 10.0;
        let o = isoutlier_mean(&v, 2.5);
        assert!(o[3] && o.iter().filter(|&&b| b).count() == 1);
    }

    #[test]
    fn cubic_resample_keeps_lines_and_ends() {
        let v: Vec<f64> = (0..10).map(|i| 3.0 + 2.0 * i as f64).collect();
        let r = cubic_resample(&v, 37);
        assert!((r[0] - 3.0).abs() < 1e-12 && (r[36] - 21.0).abs() < 1e-12);
        for (i, x) in r.iter().enumerate() {
            let want = 3.0 + 18.0 * i as f64 / 36.0;
            assert!((x - want).abs() < 1e-12);
        }
    }

    #[test]
    fn smoothing_keeps_constants() {
        let m = Mat::from_fn(5, 4, |_, _| 7.0);
        let s = smooth_disk(&m, 3.0);
        assert!(s.data.iter().all(|v| (v - 7.0).abs() < 1e-12));
    }

    #[test]
    fn vector_interpolation() {
        assert_eq!(interpolate_vector(&[0.0, 10.0], 3), vec![0.0, 5.0, 10.0]);
        assert_eq!(gradient(&[1.0, 2.0, 4.0]), vec![1.0, 1.5, 2.0]);
    }
}
