//! Velocity and REGR from tracked points.
//!
//! Replaces `trackingProcessor.m` [with `fitFLF.m`, `flf.m`, `nonlconFlf.m`],
//! `averageTracking.m` and the unit conversions of
//! `getConversionFunctions.m`.
//!
//! For each frame pair, the tracked points give how far each point moved
//! along the midline [velocity] at each distance from the apex. Over a sliding
//! window of frames, a growth curve [`flf`] is fitted to those velocities. Its
//! values along the midline give the velocity profile, and its slope gives the
//! relative elemental growth rate [REGR].

use crate::curve::Curve;
use crate::grid::{
    fillmissing_spline, gradient, interpolate_vector, isoutlier_mean, resize_cubic, smooth_disk,
};
use crate::matlab::linspace;
use crate::matrix::Mat;
use crate::optim::{patternsearch_par, PatternOptions};
use crate::tracking::{initial_pcts, Tracked};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Settings, with names and defaults as in `hypoquantyl_parameters_script.m`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct KinematicsParams {
    /// Disk radius for smoothing arc length and REGR maps [`tsmth`]
    pub smth: f64,
    /// Points along the midline in the velocity and REGR maps
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub ltrp: usize,
    /// Outlier threshold [standard deviations] for tracked displacements
    pub othr: f64,
    /// Frames per fitting window
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub vrng: usize,
    /// Points used for the starting maximum velocity
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub fmax: usize,
    /// Starting k and n of the growth curve
    pub ki: f64,
    pub ni: f64,
    /// Constrain the fitted velocity at the apex to at most 0.1
    pub nlc: bool,
    /// Bounds of [vmax , k , x0 , n]
    pub lb: [f64; 4],
    pub ub: [f64; 4],
}

impl Default for KinematicsParams {
    fn default() -> Self {
        KinematicsParams {
            smth: 3.0,
            ltrp: 1000,
            othr: 2.5,
            vrng: 10,
            fmax: 20,
            ki: 0.02,
            ni: 0.3,
            nlc: true,
            lb: [0.0, 0.0, -500.0, 0.0],
            ub: [6.0, 0.05, 200.0, 0.5],
        }
    }
}

/// `trackingProcessor`'s output for one seedling [`T.Output`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeedlingKinematics {
    /// Fractions along the midline: source and tracked [points x pairs]
    pub psrc: Mat,
    pub ptrg: Mat,
    /// Distance from the apex: source and tracked [points x pairs]
    pub lsrc: Mat,
    pub ltrg: Mat,
    /// Fitted growth curve [vmax , k , x0 , n] of each window
    pub fits: Vec<[f64; 4]>,
    /// Velocity and REGR along the midline [ltrp x windows]
    pub velocity: Mat,
    pub regr: Mat,
}

/// The growth curve `flf`: v = vmax (1 + exp(-k (x - x0)))^(-1/n). As in
/// MATLAB, infinite values become 10000, and any NaN makes every value 10000.
pub fn flf(x: &[f64], p: &[f64; 4]) -> Vec<f64> {
    let mut v: Vec<f64> = x
        .iter()
        .map(|&xi| p[0] * (1.0 + (-p[1] * (xi - p[2])).exp()).powf(-(1.0 / p[3])))
        .collect();
    if v.iter().any(|a| a.is_nan()) {
        v.iter_mut().for_each(|a| *a = 10000.0);
    } else {
        v.iter_mut()
            .filter(|a| a.is_infinite())
            .for_each(|a| *a = 10000.0);
    }
    v
}

/// Fit error of `fitFLF`: minus the log-likelihood of the residuals under a
/// standard normal distribution, sum(r^2) / 2 + n log(sqrt(2 pi)), and
/// infinite when a residual is so large that its density is 0 [exp(-r^2/2)
/// underflows]. Computed without the constant, which only shifts the value:
/// a third of the cost of the exp and log for each residual.
fn misfit(x: &[f64], y: &[f64], p: &[f64; 4]) -> f64 {
    let mut s = 0.0;
    for (a, b) in flf(x, p).iter().zip(y) {
        let r2 = (a - b) * (a - b);
        if !(r2 < 1490.0) {
            return f64::INFINITY;
        }
        s += r2;
    }
    0.5 * s
}

/// Fit the growth curve to velocities v at distances x [`fitFLF`].
///
/// MATLAB minimizes the misfit with `patternsearch`, handling the apex
/// constraint with its augmented Lagrangian method. Here a short pattern
/// search on parameters scaled to their bounds [rejecting points that break
/// the constraint] finds the right region, then Levenberg-Marquardt with the
/// curve's exact derivatives finishes the fit. The misfit is a sum of squares
/// plus a constant, so both aim at the same constrained least-squares fit;
/// the paths there differ.
pub fn fit_flf(x: &[f64], v: &[f64], p0: &[f64; 4], kp: &KinematicsParams) -> [f64; 4] {
    let (lb, ub) = (kp.lb, kp.ub);
    let span: Vec<f64> = (0..4).map(|i| ub[i] - lb[i]).collect();
    let feasible = |p: &[f64; 4]| !kp.nlc || flf(&[0.0], p)[0] - 0.1 <= 0.0;
    let to_p = |z: &[f64]| -> [f64; 4] { std::array::from_fn(|i| lb[i] + z[i] * span[i]) };
    let cost = |z: &[f64]| -> f64 {
        let p = to_p(z);
        if !feasible(&p) {
            return f64::INFINITY;
        }
        misfit(x, v, &p)
    };

    // 1) Coarse pattern search
    let z0: Vec<f64> = (0..4)
        .map(|i| ((p0[i] - lb[i]) / span[i]).clamp(0.0, 1.0))
        .collect();
    let o = PatternOptions {
        max_iter: 2_000,
        max_fun_evals: Some(4_000),
        tol_fun: 1e-12,
        tol_x: 1e-12,
        tol_mesh: 1e-5,
        initial_mesh: 0.25,
        ..Default::default()
    };
    // The fits of one seedling follow each other, so grade the poll points
    // of each step in parallel
    let r = patternsearch_par(cost, &z0, &[0.0; 4], &[1.0; 4], &o);
    // Start inside the bounds, as patternsearch does
    let start = if r.fval < cost(&z0) {
        to_p(&r.x)
    } else {
        to_p(&z0)
    };

    // 2) Levenberg-Marquardt on the residuals, inside the bounds and the
    //    apex constraint
    levenberg_marquardt(x, v, start, &lb, &ub, &feasible)
}

/// Sum of squared residuals of the growth curve [NaN-safe: infinite].
fn sse(x: &[f64], y: &[f64], p: &[f64; 4]) -> f64 {
    let s: f64 = flf(x, p).iter().zip(y).map(|(a, b)| (a - b).powi(2)).sum();
    if s.is_nan() {
        f64::INFINITY
    } else {
        s
    }
}

fn levenberg_marquardt(
    x: &[f64],
    y: &[f64],
    mut p: [f64; 4],
    lb: &[f64; 4],
    ub: &[f64; 4],
    feasible: &dyn Fn(&[f64; 4]) -> bool,
) -> [f64; 4] {
    let mut cur = sse(x, y, &p);
    let mut lambda = 1e-3;
    for _ in 0..500 {
        // Normal equations from the exact derivatives
        let (mut jtj, mut jtr) = ([[0.0f64; 4]; 4], [0.0f64; 4]);
        for (&xi, &yi) in x.iter().zip(y) {
            let e = (-p[1] * (xi - p[2])).exp();
            let b = 1.0 + e;
            let g = b.powf(-1.0 / p[3]);
            let v = p[0] * g;
            let dg = p[0] * (-1.0 / p[3]) * b.powf(-1.0 / p[3] - 1.0) * e;
            let j = [g, dg * -(xi - p[2]), dg * p[1], v * b.ln() / (p[3] * p[3])];
            if j.iter().any(|a| !a.is_finite()) || !v.is_finite() {
                continue;
            }
            let res = v - yi;
            for a in 0..4 {
                jtr[a] += j[a] * res;
                for c in 0..4 {
                    jtj[a][c] += j[a] * j[c];
                }
            }
        }
        let mut improved = false;
        while lambda < 1e12 {
            let mut m = jtj;
            for (a, row) in m.iter_mut().enumerate() {
                row[a] += lambda * jtj[a][a].max(1e-300);
            }
            let Some(d) = solve4(m, jtr.map(|g| -g)) else {
                lambda *= 10.0;
                continue;
            };
            let q: [f64; 4] = std::array::from_fn(|i| (p[i] + d[i]).clamp(lb[i], ub[i]));
            let c = sse(x, y, &q);
            if c < cur && feasible(&q) {
                let rel = (cur - c) / cur.max(1e-300);
                p = q;
                cur = c;
                lambda = (lambda / 10.0).max(1e-15);
                improved = rel > 1e-15;
                break;
            }
            lambda *= 10.0;
        }
        if !improved {
            break;
        }
    }
    p
}

/// Solve a 4 x 4 system by Gaussian elimination with partial pivoting.
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let piv = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if !(a[piv][c].abs() > 0.0) {
            return None;
        }
        a.swap(c, piv);
        b.swap(c, piv);
        for r in c + 1..4 {
            let f = a[r][c] / a[c][c];
            for k in c..4 {
                a[r][k] -= f * a[c][k];
            }
            b[r] -= f * b[c];
        }
    }
    let mut out = [0.0; 4];
    for r in (0..4).rev() {
        let s: f64 = (r + 1..4).map(|k| a[r][k] * out[k]).sum();
        out[r] = (b[r] - s) / a[r][r];
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// `trackingProcessor` for one seedling: `tracked[pair][point]` from
/// tracking and the midline curve of every frame [pairs + 1 curves].
pub fn process_seedling(
    tracked: &[Vec<Tracked>],
    curves: &[Curve],
    kp: &KinematicsParams,
) -> Result<SeedlingKinematics> {
    let nfrms = tracked.len();
    if curves.len() != nfrms + 1 {
        bail!("{} midlines for {} frame pairs", curves.len(), nfrms);
    }
    if nfrms < kp.vrng {
        bail!(
            "velocity fitting needs at least vrng = {} frame pairs, this seedling has {}",
            kp.vrng,
            nfrms
        );
    }
    let npcts = tracked[0].len();
    let ipcts = initial_pcts(npcts);

    // Distance from each point to the apex, on the source and target frames.
    // Rows are flipped so the apex comes first.
    let psrc = Mat::from_fn(npcts, nfrms, |r, _| ipcts[r]);
    let lsrc = Mat::from_fn(npcts, nfrms, |r, c| {
        curves[c].length(psrc.get(r, c), 1.0, 1000)
    });
    let mut lsrc = smooth_disk(&lsrc.flipud(), kp.smth);

    // Ends of the midline stay at the ends
    let ptrg = Mat::from_fn(npcts, nfrms, |r, c| {
        if r == 0 {
            0.0
        } else if r == npcts - 1 {
            1.0
        } else {
            tracked[c][r].pct
        }
    });
    let ltrg = Mat::from_fn(npcts, nfrms, |r, c| {
        curves[c + 1].length(ptrg.get(r, c), 1.0, 1000)
    });
    let mut ltrg = smooth_disk(&ltrg.flipud(), kp.smth);

    // Points that moved unusually far are replaced from their neighbours. As
    // in MATLAB, the outlier mask [unflipped order] is applied to the flipped
    // arc lengths.
    let pdif = ptrg.map2(&psrc, |a, b| a - b);
    let out = isoutlier_mean(&pdif.data, kp.othr);
    for m in [&mut lsrc, &mut ltrg] {
        for (v, &o) in m.data.iter_mut().zip(&out) {
            if o {
                *v = f64::NAN;
            }
        }
        fillmissing_spline(m);
    }
    let ldif = ltrg.map2(&lsrc, |a, b| a - b);

    // Fit the growth curve over each window of vrng frames
    let nfits = nfrms - kp.vrng + 1;
    let mut fits: Vec<[f64; 4]> = Vec::with_capacity(nfits);
    let (mut vcols, mut rcols) = (Vec::with_capacity(nfits), Vec::with_capacity(nfits));
    for k in 0..nfits {
        let win = k..k + kp.vrng;
        let xpos: Vec<f64> = win.clone().flat_map(|f| ltrg.col(f).to_vec()).collect();
        let vpos: Vec<f64> = win.flat_map(|f| ldif.col(f).to_vec()).collect();
        let tail = &vpos[vpos.len().saturating_sub(kp.fmax)..];
        let mut p0 = [
            tail.iter().sum::<f64>() / tail.len() as f64,
            kp.ki,
            xpos.iter().sum::<f64>() / xpos.len() as f64,
            kp.ni,
        ];
        if let Some(prev) = fits.last() {
            // k and n carry over from the previous window
            p0[1] = prev[1];
            p0[3] = prev[3];
        }
        let p = fit_flf(&xpos, &vpos, &p0, kp);
        let xmax = xpos.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let vel = flf(&linspace(0.0, xmax, kp.ltrp), &p);
        rcols.push(gradient(&vel));
        vcols.push(vel);
        fits.push(p);
    }

    Ok(SeedlingKinematics {
        psrc,
        ptrg,
        lsrc,
        ltrg,
        fits,
        velocity: Mat::from_cols(&vcols),
        regr: Mat::from_cols(&rcols),
    })
}

/// `averageTracking`'s statistics over seedlings [`T.Stats`], in pixels and
/// frames.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Stats {
    /// Mean and standard error of the mean of velocity and REGR [ltrp x windows]
    pub uvel: Mat,
    pub uregr: Mat,
    pub evel: Mat,
    pub eregr: Mat,
    /// Per seedling: which map rows lie within the threshold length
    pub lens: Vec<Vec<bool>>,
    /// Per seedling velocity and REGR maps
    pub ivel: Vec<Mat>,
    pub iregr: Vec<Mat>,
    /// Threshold length from the apex used for all seedlings
    pub lthr: f64,
}

/// `averageTracking`: velocity profiles cut at a common distance from the
/// apex [`lthr`, by default the shortest midline], resampled, then averaged.
pub fn average(
    seedlings: &[&SeedlingKinematics],
    kp: &KinematicsParams,
    lthr: Option<f64>,
) -> Result<Stats> {
    if seedlings.is_empty() {
        bail!("no seedlings to average");
    }
    let ltrp = kp.ltrp;
    // HypoQuantyl.m: the shortest full midline over all frames and seedlings
    let lthr = lthr.unwrap_or_else(|| {
        seedlings
            .iter()
            .map(|s| {
                (0..s.lsrc.cols)
                    .map(|c| s.lsrc.get(s.lsrc.rows - 1, c))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(f64::INFINITY, f64::min)
    });

    let nfits = seedlings[0].velocity.cols;
    let (mut ivel, mut iregr, mut lens) = (Vec::new(), Vec::new(), Vec::new());
    for s in seedlings {
        if s.velocity.cols != nfits {
            bail!("seedlings have different numbers of frames");
        }
        let li = resize_cubic(&s.ltrg, ltrp, nfits);
        let mut cols = Vec::with_capacity(nfits);
        let mut mask = Vec::with_capacity(ltrp * nfits);
        for b in 0..nfits {
            let keep: Vec<bool> = li.col(b).iter().map(|&l| l <= lthr).collect();
            let vv: Vec<f64> = s
                .velocity
                .col(b)
                .iter()
                .zip(&keep)
                .filter(|(_, &k)| k)
                .map(|(&v, _)| v)
                .collect();
            if vv.is_empty() {
                bail!("no part of the midline lies within {lthr:.1} pixels of the apex");
            }
            cols.push(interpolate_vector(&vv, ltrp));
            mask.extend(keep);
        }
        let vel = Mat::from_cols(&cols);
        let reg = Mat::from_cols(&(0..nfits).map(|b| gradient(vel.col(b))).collect::<Vec<_>>());
        ivel.push(smooth_disk(&vel, kp.smth));
        iregr.push(smooth_disk(&reg, kp.smth));
        lens.push(mask);
    }

    let n = seedlings.len() as f64;
    let mean = |ms: &[Mat]| {
        Mat::from_fn(ltrp, nfits, |r, c| {
            ms.iter().map(|m| m.get(r, c)).sum::<f64>() / n
        })
    };
    let sem = |ms: &[Mat], u: &Mat| {
        Mat::from_fn(ltrp, nfits, |r, c| {
            if ms.len() < 2 {
                return 0.0;
            }
            let ss: f64 = ms.iter().map(|m| (m.get(r, c) - u.get(r, c)).powi(2)).sum();
            (ss / (n - 1.0)).sqrt() / n.sqrt()
        })
    };
    let (uvel, uregr) = (mean(&ivel), mean(&iregr));
    let (evel, eregr) = (sem(&ivel, &uvel), sem(&iregr, &uregr));
    Ok(Stats {
        uvel,
        uregr,
        evel,
        eregr,
        lens,
        ivel,
        iregr,
        lthr,
    })
}

/// Units of `getConversionFunctions`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Units {
    pub pix_per_mm: f64,
    pub frm_per_hr: f64,
}

impl Default for Units {
    fn default() -> Self {
        Units {
            pix_per_mm: 184.5,
            frm_per_hr: 0.08333,
        }
    }
}

/// MATLAB's `round(v, digits)`: half away from zero.
fn round_to(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f
}

impl Units {
    /// `vf2h`: velocity from pixels per frame to mm per hour
    pub fn vf2h(&self, v: f64) -> f64 {
        round_to(v / self.pix_per_mm, 8) * (1.0 / self.frm_per_hr)
    }

    /// `rf2h`: REGR from per frame to % per hour
    pub fn rf2h(&self, r: f64) -> f64 {
        (r * (1.0 / self.frm_per_hr)) * 100.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flf_shape_and_quirks() {
        let p = [2.0, 0.05, 100.0, 0.3];
        let v = flf(&[100.0, 1e6], &p);
        assert!((v[0] - 2.0 * 2f64.powf(-1.0 / 0.3)).abs() < 1e-12);
        assert!((v[1] - 2.0).abs() < 1e-12);
        // n = 0 gives exponent -inf: 0 for x > x0, and NaN makes all 10000
        assert_eq!(
            flf(&[0.0, 1.0], &[f64::NAN, 0.0, 0.0, 1.0]),
            vec![10000.0, 10000.0]
        );
    }

    #[test]
    fn fit_recovers_known_curve() {
        let truth = [1.6, 0.03, 120.0, 0.25];
        let x: Vec<f64> = (0..400).map(|i| i as f64).collect();
        let v = flf(&x, &truth);
        let kp = KinematicsParams::default();
        let p = fit_flf(&x, &v, &[1.0, 0.02, 150.0, 0.3], &kp);
        let fit = flf(&x, &p);
        let err = fit
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-3, "params {p:?}, max error {err}");
    }

    #[test]
    fn fit_respects_apex_constraint() {
        // Data that would want a large velocity at the apex
        let x: Vec<f64> = (0..200).map(|i| i as f64).collect();
        let v = vec![1.0; 200];
        let p = fit_flf(
            &x,
            &v,
            &[0.5, 0.02, 50.0, 0.3],
            &KinematicsParams::default(),
        );
        assert!(flf(&[0.0], &p)[0] <= 0.1 + 1e-12, "{p:?}");
    }

    #[test]
    fn units() {
        let u = Units::default();
        assert!((u.vf2h(184.5) - 12.0004800192).abs() < 1e-6);
        assert!((u.rf2h(0.01) - 12.00048001920077).abs() < 1e-9);
    }
}
