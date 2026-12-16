//! A midline as a curve with tangents and normals.
//!
//! Replaces what tracking uses of `fiberBundle1d` [with `smoothCurve` and
//! `fiberBundle`]: building the curve from points without smoothing,
//! `eval(p, 'normalized')`, `evalCurve(p, 'normalized')`, `calculatelength`
//! and `getApexLength`.

use crate::matlab::{bracket, gradient_rows, linspace};
use crate::optim::fminbnd;
use anyhow::{bail, Result};

/// Position, tangent and normal of the curve at one place. The tangent and
/// normal are interpolated between points and so are not exactly unit length,
/// as in MATLAB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub t: [f64; 2],
    pub n: [f64; 2],
    pub p: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct Curve {
    /// Arc length at each point, scaled to run from 0 to 1
    a: Vec<f64>,
    /// Unit tangent at each point
    t: Vec<[f64; 2]>,
    /// Points, after removing repeats
    p: Vec<[f64; 2]>,
}

impl Curve {
    /// Curve through the given points [x , y], as `fiberBundle1d(points)`.
    pub fn new(points: &[[f64; 2]]) -> Result<Self> {
        let p = unique_keep_end(points);
        if p.len() < 2 {
            bail!("a midline needs at least 2 distinct points");
        }
        if p[0] == p[p.len() - 1] {
            bail!("closed curves are not supported for midlines");
        }

        // Arc length from the lengths of the [central difference] tangents
        let g = gradient_rows(&p);
        let mut s = Vec::with_capacity(p.len());
        let mut t = Vec::with_capacity(p.len());
        let mut acc = 0.0;
        for v in &g {
            let len = (v[0] * v[0] + v[1] * v[1]).sqrt();
            acc += len;
            s.push(acc);
            t.push([v[0] / len, v[1] / len]);
        }
        let s0 = s[0];
        let send = s[s.len() - 1] - s0;
        let a: Vec<f64> = s.iter().map(|v| (v - s0) / send).collect();
        if a.windows(2).any(|w| !(w[1] > w[0])) {
            bail!("midline arc length is not increasing [repeated or folded points]");
        }
        Ok(Curve { a, t, p })
    }

    pub fn points(&self) -> &[[f64; 2]] {
        &self.p
    }

    /// `eval(x, 'normalized')`: frame at fraction x of the arc length, or
    /// `None` outside [0 , 1].
    #[inline]
    pub fn frame(&self, x: f64) -> Option<Frame> {
        let k = bracket(&self.a, x)?;
        let w = (x - self.a[k]) / (self.a[k + 1] - self.a[k]);
        let lerp = |u: [f64; 2], v: [f64; 2]| [u[0] + (v[0] - u[0]) * w, u[1] + (v[1] - u[1]) * w];
        let t = lerp(self.t[k], self.t[k + 1]);
        let n0 = [-self.t[k][1], self.t[k][0]];
        let n1 = [-self.t[k + 1][1], self.t[k + 1][0]];
        Some(Frame {
            t,
            n: lerp(n0, n1),
            p: lerp(self.p[k], self.p[k + 1]),
        })
    }

    /// `evalCurve(x, 'normalized')`: position at fraction x of the arc length.
    #[inline]
    pub fn point(&self, x: f64) -> Option<[f64; 2]> {
        let k = bracket(&self.a, x)?;
        let w = (x - self.a[k]) / (self.a[k + 1] - self.a[k]);
        let (u, v) = (self.p[k], self.p[k + 1]);
        Some([u[0] + (v[0] - u[0]) * w, u[1] + (v[1] - u[1]) * w])
    }

    /// `calculatelength(a, b, n)`: length of the polyline through n evenly
    /// spaced positions from fraction a to b. NaN if either end is outside
    /// the curve.
    pub fn length(&self, a: f64, b: f64, n: usize) -> f64 {
        let mut prev: Option<[f64; 2]> = None;
        let mut total = 0.0;
        for x in linspace(a, b, n) {
            let Some(q) = self.point(x) else {
                return f64::NAN;
            };
            if let Some(p) = prev {
                total += ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt();
            }
            prev = Some(q);
        }
        total
    }

    /// `getApexLength(l)`: fraction q at which the length from q to the end
    /// [the apex] is l, found with `fminbnd` on [0 , 1] using 10000 steps.
    pub fn apex_length(&self, l: f64) -> f64 {
        fminbnd(
            |q| (self.length(q, 1.0, 10000) - l).abs(),
            0.0,
            1.0,
            &Default::default(),
        )
        .x
    }
}

/// `smoothCurve.uniqueANDclosed` for an open curve: drop repeated points
/// [keeping the first of each], then put the end point back if it was lost.
fn unique_keep_end(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let Some((&end, rest)) = points.split_last() else {
        return Vec::new();
    };
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(points.len());
    for &q in rest {
        if !out.contains(&q) {
            out.push(q);
        }
    }
    if out.last() != Some(&end) {
        out.push(end);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: usize, len: f64) -> Curve {
        let pts: Vec<[f64; 2]> = (0..n)
            .map(|i| [10.0, 5.0 + len * i as f64 / (n - 1) as f64])
            .collect();
        Curve::new(&pts).unwrap()
    }

    #[test]
    fn straight_line_frames() {
        let c = line(101, 100.0);
        let f = c.frame(0.25).unwrap();
        assert!((f.p[0] - 10.0).abs() < 1e-12 && (f.p[1] - 30.0).abs() < 1e-9);
        assert!((f.t[0]).abs() < 1e-12 && (f.t[1] - 1.0).abs() < 1e-12);
        assert!((f.n[0] + 1.0).abs() < 1e-12 && f.n[1].abs() < 1e-12);
        assert!(c.frame(1.01).is_none());
    }

    #[test]
    fn length_and_apex() {
        let c = line(101, 100.0);
        assert!((c.length(0.0, 1.0, 1000) - 100.0).abs() < 1e-9);
        assert!((c.length(0.5, 1.0, 1000) - 50.0).abs() < 1e-9);
        let q = c.apex_length(30.0);
        assert!((q - 0.7).abs() < 1e-3, "q = {q}");
    }

    #[test]
    fn repeats_are_removed() {
        let pts = [[0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 2.0]];
        let c = Curve::new(&pts).unwrap();
        assert_eq!(c.points().len(), 3);
    }
}
