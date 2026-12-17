//! Midline of a hypocotyl contour, as `nateMidline` traces it with the
//! `midline_finder` classes [`hypoContour`, `circleBundle`, `hasMidline`].
//!
//! The contour is split into its left side, top, right side and bottom at the
//! four corners. A half circle of radius `rho` then walks up from the middle
//! of the bottom: at each step it picks the point on the half circle that is
//! equally far from the left and the right side, and moves there. The walk
//! ends when it leaves the contour. The path is resampled to `mpts` evenly
//! spaced points.

use crate::curve::Curve;
use crate::matlab::{bracket, gradient_rows, linspace};
use crate::matrix::Mat;
use crate::optim::{fminbnd, FminbndOptions};
use anyhow::{bail, Context, Result};
use std::f64::consts::PI;

/// Settings of `nateMidline` [mparams = [rho , edg , res], mpts].
#[derive(Clone, Copy, Debug)]
pub struct MidlineParams {
    /// Radius of the walking half circle [default 5]
    pub rho: f64,
    /// Sub-intervals searched on each side, minus one [default 3]
    pub edg: usize,
    /// fminbnd tolerance of the step search [default 0.1]
    pub res: f64,
    /// Points of the returned midline [default 50]
    pub mpts: usize,
}

impl Default for MidlineParams {
    fn default() -> Self {
        MidlineParams {
            rho: 5.0,
            edg: 3,
            res: 0.1,
            mpts: 50,
        }
    }
}

/// `nateMidline(trc, seg_lengths, rho, edg, res, mpts)`: midline of a closed
/// contour whose corners sit at 1 + cumsum(seg_lengths) [left side, top,
/// right side, bottom].
pub fn nate_midline(
    trc: &[[f64; 2]],
    seg_lengths: &[usize],
    mp: &MidlineParams,
) -> Result<Vec<[f64; 2]>> {
    if seg_lengths.len() != 4 {
        bail!("seg_lengths must have 4 entries");
    }
    // Corner indices [0-based]
    let mut idx = vec![0usize];
    for &l in seg_lengths {
        idx.push(idx[idx.len() - 1] + l);
    }
    if idx[4] >= trc.len() {
        bail!(
            "contour has {} points but seg_lengths needs {}",
            trc.len(),
            idx[4] + 1
        );
    }

    // Middle of the bottom section, moved to the origin, y pointing up
    let bot = &trc[idx[3]..=idx[4]];
    let n = bot.len() as f64;
    let bpt = [
        bot.iter().map(|p| p[0]).sum::<f64>() / n,
        bot.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let tr = |p: &[f64; 2]| [p[0] - bpt[0], -(p[1] - bpt[1])];
    let c: Vec<[f64; 2]> = trc.iter().map(tr).collect();
    let crns: Vec<[f64; 2]> = idx[..4].iter().map(|&i| tr(&trc[i])).collect();

    let hc = HypoContour::new(&c, &crns)?;
    let path = hc.trace_midline(mp.rho, mp.edg, mp.res);

    let m = Curve::new(&path).context("midline path")?;
    let mut out = Vec::with_capacity(mp.mpts);
    for x in linspace(0.0, 1.0, mp.mpts) {
        let p = m.point(x).context("midline evaluation")?;
        out.push([p[0] + bpt[0], -p[1] + bpt[1]]);
    }
    Ok(out)
}

/// Closed curve with positions interpolated by normalized arc length,
/// wrapping around [`fiberBundle1d` of a closed curve, 'normalized'].
struct ClosedCurve {
    a: Vec<f64>,
    p: Vec<[f64; 2]>,
}

impl ClosedCurve {
    fn new(points: &[[f64; 2]]) -> Result<Self> {
        // smoothCurve.uniqueANDclosed
        let Some((&end, rest)) = points.split_last() else {
            bail!("empty contour");
        };
        let mut p: Vec<[f64; 2]> = Vec::with_capacity(points.len());
        for q in rest {
            if !p.contains(q) {
                p.push(*q);
            }
        }
        if p.last() != Some(&end) {
            p.push(end);
        }
        if p.len() < 3 {
            bail!("contour has too few distinct points");
        }
        let g = gradient_rows(&p);
        let mut s = Vec::with_capacity(p.len());
        let mut acc = 0.0;
        for v in &g {
            acc += (v[0] * v[0] + v[1] * v[1]).sqrt();
            s.push(acc);
        }
        let s0 = s[0];
        let send = s[s.len() - 1] - s0;
        let a: Vec<f64> = s.iter().map(|v| (v - s0) / send).collect();
        if a.windows(2).any(|w| !(w[1] > w[0])) {
            bail!("contour arc length is not increasing");
        }
        Ok(ClosedCurve { a, p })
    }

    /// `evalCurve(x, 'normalized')` with `arcLengthWrap`.
    #[inline]
    fn point(&self, x: f64) -> [f64; 2] {
        let mut xi = x % 1.0; // MATLAB rem
        if xi < 0.0 {
            xi += 1.0;
        }
        let Some(k) = bracket(&self.a, xi) else {
            return [f64::NAN; 2];
        };
        let w = (xi - self.a[k]) / (self.a[k + 1] - self.a[k]);
        let (u, v) = (self.p[k], self.p[k + 1]);
        [u[0] + (v[0] - u[0]) * w, u[1] + (v[1] - u[1]) * w]
    }
}

/// `arcLength(S, 'arcLen')`: resample a polyline to round(length) points
/// evenly spaced along it.
fn resample_by_length(s: &[[f64; 2]]) -> Result<Vec<[f64; 2]>> {
    let mut l = vec![0.0];
    for w in s.windows(2) {
        let d = ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt();
        l.push(l[l.len() - 1] + d);
    }
    if l.windows(2).any(|w| !(w[1] > w[0])) {
        bail!("contour has repeated consecutive points");
    }
    let total = l[l.len() - 1];
    let n = total.round() as usize;
    let mut out = Vec::with_capacity(n);
    for x in linspace(0.0, total, n) {
        let Some(k) = bracket(&l, x) else {
            out.push([f64::NAN; 2]);
            continue;
        };
        let w = (x - l[k]) / (l[k + 1] - l[k]);
        let (u, v) = (s[k], s[k + 1]);
        out.push([u[0] + (v[0] - u[0]) * w, u[1] + (v[1] - u[1]) * w]);
    }
    Ok(out)
}

/// MATLAB `min` over values with NaN skipped: (value, index of the first
/// minimum), or (NaN, 0) if all are NaN.
fn nan_min(v: &[f64]) -> (f64, usize) {
    let mut best = (f64::NAN, 0usize);
    for (i, &x) in v.iter().enumerate() {
        if !x.is_nan() && (best.0.is_nan() || x < best.0) {
            best = (x, i);
        }
    }
    best
}

/// fminbnd that returns NaN for inconsistent bounds, as MATLAB does.
fn fminbnd_or_nan(f: impl FnMut(f64) -> f64, a: f64, b: f64, o: &FminbndOptions) -> (f64, f64) {
    if !(a <= b) {
        return (f64::NAN, f64::NAN);
    }
    let r = fminbnd(f, a, b, o);
    (r.x, r.fval)
}

struct HypoContour {
    c: ClosedCurve,
    /// [leftSide , top , rightSide , bottom] as [start , end]
    domains: [[f64; 2]; 4],
    /// Polygon used by `inContour`
    quick_ref: Vec<[f64; 2]>,
}

const LEFT: usize = 0;
const RIGHT: usize = 2;

impl HypoContour {
    /// `hypoContour(trc, anchors)`
    fn new(trc: &[[f64; 2]], anchors: &[[f64; 2]]) -> Result<Self> {
        let c = ClosedCurve::new(&resample_by_length(trc)?)?;
        let mut hc = HypoContour {
            c,
            domains: [[0.0; 2]; 4],
            quick_ref: Vec::new(),
        };
        let mut b = [0.0f64; 5];
        for (e, a) in anchors.iter().enumerate().take(4) {
            b[e] = hc.nearest_base_point(*a, [0.0, 1.0], 50).0;
        }
        for e in 1..4 {
            while b[e] < b[e - 1] {
                b[e] += 1.0;
            }
        }
        b[4] = b[0] + 1.0;
        for e in 0..4 {
            hc.domains[e] = [b[e], b[e + 1]];
        }
        // pcaEval([50 50 50 50])
        for d in hc.domains {
            for x in linspace(d[0], d[1], 50) {
                hc.quick_ref.push(hc.c.point(x));
            }
        }
        Ok(hc)
    }

    /// `nearestBasePoint(p, ...)`: fraction of the closest contour point to p
    /// within `range`, searched with fminbnd on `n - 1` sub-intervals.
    fn nearest_base_point(&self, p: [f64; 2], range: [f64; 2], n: usize) -> (f64, f64) {
        let l = linspace(range[0], range[1], n);
        let o = FminbndOptions::default();
        let mut si = Vec::with_capacity(n);
        let mut dis = Vec::with_capacity(n);
        for w in l.windows(2) {
            let (x, d) = fminbnd_or_nan(
                |x| {
                    let q = self.c.point(x);
                    ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt()
                },
                w[0],
                w[1],
                &o,
            );
            si.push(x);
            dis.push(d);
        }
        let (d, k) = nan_min(&dis);
        (si.get(k).copied().unwrap_or(f64::NAN), d)
    }

    /// Search within a side near a previous solution [`initData`].
    fn side_point(&self, p: [f64; 2], side: usize, border: [f64; 3]) -> f64 {
        let d = self.domains[side];
        let mut r = if d[0] <= d[1] { d } else { [d[1], d[0]] };
        r[0] = r[0].max(border[0] - border[1]);
        r[1] = r[1].min(border[0] + border[1]);
        self.nearest_base_point(p, r, border[2] as usize).0
    }

    /// `inpolygon` with the edge counting as inside.
    fn in_contour(&self, p: [f64; 2]) -> bool {
        in_polygon(p, &self.quick_ref)
    }

    /// `hypoContour.traceMidline(rho, edg, res)` [`hasMidline.traceMidline`
    /// with a `circleBundle([0 , pi], rho)`]: the walked path.
    fn trace_midline(&self, rho: f64, edg: usize, res: f64) -> Vec<[f64; 2]> {
        const LEN_MAX: usize = 250 * 5;
        const EDGE: f64 = 0.1;
        let opts = FminbndOptions {
            tol_x: res,
            ..Default::default()
        };
        let mut left = [self.domains[LEFT][0], EDGE, (edg + 1) as f64];
        let mut right = [self.domains[RIGHT][1], EDGE, (edg + 1) as f64];

        // Frame of the half circle: position, normal [θ = 0], tangent [θ = π/2]
        let mut fp = [0.0, 0.0];
        let mut fnrm = [1.0, 0.0];
        let mut ftng = [0.0, 1.0];

        let mut path = vec![[0.0, 0.0]];
        let mut cycle = 1usize;
        loop {
            let circ = |x: f64| {
                let (s, c) = (PI * x).sin_cos();
                [
                    fp[0] + rho * (c * fnrm[0] + s * ftng[0]),
                    fp[1] + rho * (c * fnrm[1] + s * ftng[1]),
                ]
            };
            let gap = |x: f64, lb: [f64; 3], rb: [f64; 3]| {
                let q = circ(x);
                let lp = self.c.point(self.side_point(q, LEFT, lb));
                let rp = self.c.point(self.side_point(q, RIGHT, rb));
                let dl = ((lp[0] - q[0]).powi(2) + (lp[1] - q[1]).powi(2)).sqrt();
                let dr = ((rp[0] - q[0]).powi(2) + (rp[1] - q[1]).powi(2)).sqrt();
                (dl - dr).abs()
            };
            let (lb, rb) = (left, right);
            let (si, _) = fminbnd_or_nan(|x| gap(x, lb, rb), 0.0, 1.0, &opts);

            let q = circ(si);
            let cur_left = self.side_point(q, LEFT, left);
            let cur_right = self.side_point(q, RIGHT, right);
            let mut stop = cycle > LEN_MAX;

            let last = path[path.len() - 1];
            let mut next = q;
            if !self.in_contour(next) {
                // Step out from the last point to the contour's edge
                let mut delta = [next[0] - last[0], next[1] - last[1]];
                let nd = (delta[0] * delta[0] + delta[1] * delta[1]).sqrt();
                delta = [delta[0] / nd, delta[1] / nd];
                let mut alpha = 0.0;
                next = last;
                while self.in_contour(next) {
                    alpha += 0.1;
                    next = [last[0] + alpha * delta[0], last[1] + alpha * delta[1]];
                }
                stop = true;
            }
            left[0] = cur_left;
            right[0] = cur_right;

            let mut t = [next[0] - last[0], next[1] - last[1]];
            let nt = (t[0] * t[0] + t[1] * t[1]).sqrt();
            t = [t[0] / nt, t[1] / nt];
            ftng = t;
            fnrm = [t[1], -t[0]];
            fp = next;

            path.push(next);
            cycle += 1;
            if stop {
                break;
            }
        }
        path
    }
}

/// MATLAB `inpolygon(x, y, xv, yv)` for one point: true inside or on the
/// edge of the closed polygon.
pub fn in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 || p[0].is_nan() || p[1].is_nan() {
        return false;
    }
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        // On the edge
        let cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
        let scale = (b[0] - a[0]).abs() + (b[1] - a[1]).abs();
        if cross.abs() <= 1e-12 * scale.max(1.0)
            && p[0] >= a[0].min(b[0])
            && p[0] <= a[0].max(b[0])
            && p[1] >= a[1].min(b[1])
            && p[1] <= a[1].max(b[1])
        {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polygon_inside_outside_edge() {
        let sq = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        assert!(in_polygon([1.0, 1.0], &sq));
        assert!(in_polygon([2.0, 1.0], &sq));
        assert!(in_polygon([0.0, 0.0], &sq));
        assert!(!in_polygon([2.1, 1.0], &sq));
        assert!(!in_polygon([-0.1, -0.1], &sq));
    }

    #[test]
    fn resample_keeps_ends() {
        let r = resample_by_length(&[[0.0, 0.0], [10.0, 0.0]]).unwrap();
        assert_eq!(r.len(), 10);
        assert_eq!(r[0], [0.0, 0.0]);
        assert_eq!(r[9], [10.0, 0.0]);
    }
}

/// `pcaMidline(crv, pcv, pmv, slens, mpts, ncv, nmv)`: midline predicted
/// from the contour by a linear map between the PC scores of training
/// contours and of their midlines.
#[derive(Clone, Debug)]
pub struct PcaMidline {
    /// Contour PCA [eigenvectors with ncv columns, means of x then y]
    pub contour: crate::contour::Pca,
    /// Midline PCA [nmv columns]
    pub midline: crate::contour::Pca,
    /// `cscrs \ mscrs` [ncv x nmv]
    pub map: Mat,
    /// Points of the predicted midline [half the midline PCA's width]
    pub msz: usize,
    pub seg_lengths: Vec<usize>,
    pub mpts: usize,
}

impl PcaMidline {
    /// From both PCAs and their training scores [the first ncv and nmv
    /// columns are used].
    pub fn new(
        contour: crate::contour::Pca,
        cscores: &Mat,
        midline: crate::contour::Pca,
        mscores: &Mat,
        ncv: usize,
        nmv: usize,
        seg_lengths: Vec<usize>,
        mpts: usize,
    ) -> Result<PcaMidline> {
        let first = |m: &Mat, k: usize| -> Result<Mat> {
            if m.cols < k {
                bail!("PCA has {} components, {k} needed", m.cols);
            }
            Ok(Mat {
                rows: m.rows,
                cols: k,
                data: m.data[..m.rows * k].to_vec(),
            })
        };
        let map = crate::matrix::lstsq(&first(cscores, ncv)?, &first(mscores, nmv)?)?;
        let msz = (midline.mean.len() as f64 / 2.0).round() as usize;
        Ok(PcaMidline {
            contour: crate::contour::Pca {
                eig: first(&contour.eig, ncv)?,
                mean: contour.mean,
            },
            midline: crate::contour::Pca {
                eig: first(&midline.eig, nmv)?,
                mean: midline.mean,
            },
            map,
            msz,
            seg_lengths,
            mpts,
        })
    }

    pub fn trace(&self, crv: &[[f64; 2]]) -> Result<Vec<[f64; 2]>> {
        let n = crv.len();
        if 2 * n != self.contour.mean.len() {
            bail!(
                "contour has {n} points but the midline model expects {}",
                self.contour.mean.len() / 2
            );
        }
        // crv(:)': all x, then all y
        let v: Vec<f64> = crv
            .iter()
            .map(|p| p[0])
            .chain(crv.iter().map(|p| p[1]))
            .collect();
        let cscr = self.contour.scores(&v, self.contour.eig.cols);
        let mpre: Vec<f64> = (0..self.map.cols)
            .map(|j| {
                cscr.iter()
                    .enumerate()
                    .map(|(i, s)| s * self.map.get(i, j))
                    .sum()
            })
            .collect();
        let mprj = self.midline.simulate(&mpre);
        let msz = self.msz;
        if mprj.len() < 2 * msz || msz < 2 {
            bail!("midline model has {} values", mprj.len());
        }
        let mut m: Vec<[f64; 2]> = (0..msz).map(|i| [mprj[i], mprj[msz + i]]).collect();
        // Ends on the middle of the bottom [4] and top [2] segments
        let mid = |seg: usize| -> Result<[f64; 2]> {
            let l: Vec<usize> = std::iter::once(1)
                .chain(self.seg_lengths.iter().scan(1, |a, &s| {
                    *a += s;
                    Some(*a)
                }))
                .collect();
            if l.len() < 5 {
                bail!("midline needs 4 segment lengths");
            }
            let (a, b) = (l[seg - 1], l[seg] - 1); // 1-based, inclusive
            let k = b + 1 - a;
            let i = a + ((k as f64) / 2.0).round() as usize - 1; // 1-based
            crv.get(i - 1)
                .copied()
                .context("contour shorter than its segments")
        };
        m[0] = mid(4)?;
        m[msz - 1] = mid(2)?;
        crate::lower::interpolate_outline(&m, self.mpts)
    }
}

/// The midline method a model set uses [HQ.mat's `mline`].
#[derive(Clone, Debug)]
pub enum Midline {
    Nate {
        seg_lengths: Vec<usize>,
        params: MidlineParams,
    },
    Pca(PcaMidline),
}

impl Midline {
    pub fn trace(&self, c: &[[f64; 2]]) -> Result<Vec<[f64; 2]>> {
        match self {
            Midline::Nate {
                seg_lengths,
                params,
            } => nate_midline(c, seg_lengths, params),
            Midline::Pca(p) => p.trace(c),
        }
    }

    pub fn seg_lengths(&self) -> &[usize] {
        match self {
            Midline::Nate { seg_lengths, .. } => seg_lengths,
            Midline::Pca(p) => &p.seg_lengths,
        }
    }
}
