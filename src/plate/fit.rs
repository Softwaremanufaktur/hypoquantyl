//! Fitted curves, per seedling and per group.
//!
//! - **Growth curve** [HypoQuantyl's `flf`]: velocity away from the apex at
//!   distance x from it, v(x) = vmax (1 + exp(-k (x - x0)))^(-1/n): 0 near
//!   the apex, rising through the growth zone to vmax below it. Its slope is
//!   the REGR. HypoQuantyl holds the velocity at the apex small; here that
//!   limit is `apex_fraction` x vmax [1: none]. On plates the velocity is
//!   measured from about 0.7 mm below the detected tip only, so by default
//!   there is no limit: the curve follows what is measured.
//! - **Bending curve**: tip angle over time, a sigmoid from the starting
//!   angle to the final one, angle(t) = a0 + amp / (1 + exp(-(t - t_half) /
//!   width)). The steepest bending rate is amp / (4 width), and bending
//!   from 10 % to 90 % of amp takes 4.39 width.
//!
//! Fit: least squares within bounds. A pattern search from a few starting
//! points finds the region, Levenberg-Marquardt finishes.

use crate::optim::{patternsearch, PatternOptions};
use serde::Serialize;

/// Growth curve at x: `p` = [vmax, k, x0, n].
pub fn growth_curve(x: f64, p: &[f64; 4]) -> f64 {
    p[0] * (1.0 + (-p[1] * (x - p[2])).exp()).powf(-1.0 / p[3])
}

/// Bending curve at t: `p` = [a0, amp, t_half, width].
pub fn bending_curve(t: f64, p: &[f64; 4]) -> f64 {
    p[0] + p[1] / (1.0 + (-(t - p[2]) / p[3]).exp())
}

/// Fitted parameters and how well they fit.
#[derive(Clone, Debug, Serialize)]
pub struct Fit {
    pub params: [f64; 4],
    /// Coefficient of determination [1: perfect]
    pub r2: f64,
    /// Root mean square of the residuals
    pub rmse: f64,
    /// Points fitted
    pub n: usize,
}

type Model = fn(f64, &[f64; 4]) -> f64;

fn sse(model: Model, x: &[f64], y: &[f64], p: &[f64; 4]) -> f64 {
    let s: f64 = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| (model(a, p) - b).powi(2))
        .sum();
    if s.is_finite() {
        s
    } else {
        f64::INFINITY
    }
}

/// Least-squares fit of `model` to the finite points, within [lb, ub] and
/// `ok`, from the best of `starts`. None with fewer than 6 points.
fn fit(
    model: Model,
    x: &[f64],
    y: &[f64],
    starts: &[[f64; 4]],
    lb: [f64; 4],
    ub: [f64; 4],
    ok: &dyn Fn(&[f64; 4]) -> bool,
) -> Option<Fit> {
    let (x, y): (Vec<f64>, Vec<f64>) = x
        .iter()
        .zip(y)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| (*a, *b))
        .unzip();
    if x.len() < 6 {
        return None;
    }
    let span: [f64; 4] = std::array::from_fn(|i| ub[i] - lb[i]);
    let to_p = |z: &[f64]| -> [f64; 4] { std::array::from_fn(|i| lb[i] + z[i] * span[i]) };
    let cost = |z: &[f64]| {
        let p = to_p(z);
        if ok(&p) {
            sse(model, &x, &y, &p)
        } else {
            f64::INFINITY
        }
    };
    let o = PatternOptions {
        max_iter: 2_000,
        max_fun_evals: Some(4_000),
        tol_fun: 1e-14,
        tol_x: 1e-12,
        tol_mesh: 1e-6,
        initial_mesh: 0.25,
        ..Default::default()
    };
    let mut best: Option<([f64; 4], f64)> = None;
    for s in starts {
        let z0: Vec<f64> = (0..4)
            .map(|i| ((s[i] - lb[i]) / span[i]).clamp(0.0, 1.0))
            .collect();
        let r = patternsearch(cost, &z0, &[0.0; 4], &[1.0; 4], &o);
        let p = levenberg_marquardt(model, &x, &y, to_p(&r.x), &lb, &ub, ok);
        let c = sse(model, &x, &y, &p);
        if ok(&p) && c.is_finite() && best.is_none_or(|b| c < b.1) {
            best = Some((p, c));
        }
    }
    let (p, c) = best?;
    let my = y.iter().sum::<f64>() / y.len() as f64;
    let tot: f64 = y.iter().map(|v| (v - my).powi(2)).sum();
    Some(Fit {
        params: p,
        r2: if tot > 0.0 { 1.0 - c / tot } else { f64::NAN },
        rmse: (c / y.len() as f64).sqrt(),
        n: y.len(),
    })
}

/// Levenberg-Marquardt with a numerical Jacobian, kept inside the bounds
/// and `ok`.
fn levenberg_marquardt(
    model: Model,
    x: &[f64],
    y: &[f64],
    mut p: [f64; 4],
    lb: &[f64; 4],
    ub: &[f64; 4],
    ok: &dyn Fn(&[f64; 4]) -> bool,
) -> [f64; 4] {
    let mut cur = sse(model, x, y, &p);
    if !cur.is_finite() {
        return p;
    }
    let mut lambda = 1e-3;
    for _ in 0..300 {
        let h: [f64; 4] = std::array::from_fn(|i| 1e-7 * (ub[i] - lb[i]).max(1e-12));
        let (mut jtj, mut jtr) = ([[0.0f64; 4]; 4], [0.0f64; 4]);
        for (&xi, &yi) in x.iter().zip(y) {
            let f0 = model(xi, &p);
            let j: [f64; 4] = std::array::from_fn(|a| {
                let mut q = p;
                q[a] += h[a];
                (model(xi, &q) - f0) / h[a]
            });
            if !f0.is_finite() || j.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let r = f0 - yi;
            for a in 0..4 {
                jtr[a] += j[a] * r;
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
            let c = sse(model, x, y, &q);
            if c < cur && ok(&q) {
                improved = (cur - c) / cur.max(1e-300) > 1e-14;
                p = q;
                cur = c;
                lambda = (lambda / 10.0).max(1e-15);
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

/// Solve a 4 x 4 system [Gaussian elimination with partial pivoting].
fn solve4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for c in 0..4 {
        let piv = (c..4).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[piv][c].abs() <= 0.0 || a[piv][c].is_nan() {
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

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Growth curve through velocities `v` [mm / h] at distances `x` [mm] from
/// the apex.
pub fn fit_growth(x: &[f64], v: &[f64], apex_fraction: f64) -> Option<Fit> {
    let pts: Vec<(f64, f64)> = x
        .iter()
        .zip(v)
        .filter(|(a, b)| a.is_finite() && b.is_finite())
        .map(|(a, b)| (*a, *b))
        .collect();
    if pts.len() < 6 {
        return None;
    }
    let xmax = pts.iter().map(|p| p.0).fold(0.0, f64::max);
    let mut tail: Vec<f64> = pts
        .iter()
        .filter(|p| p.0 >= 2.0 * xmax / 3.0)
        .map(|p| p.1)
        .collect();
    let plateau = median(&mut tail);
    let top = pts.iter().map(|p| p.1).fold(0.0, f64::max);
    if !(plateau > 0.0) || !(top > 0.0) {
        return None;
    }
    let half = pts
        .iter()
        .find(|p| p.1 >= 0.5 * plateau)
        .map_or(0.0, |p| p.0);
    let lb = [0.0, 0.05, -5.0, 0.01];
    let ub = [2.0 * top, 50.0, xmax, 1.0];
    let mut starts = Vec::new();
    for x0 in [half, 0.0, 1.0, 2.0] {
        for k in [1.0, 3.0, 10.0] {
            starts.push([plateau, k, x0.clamp(lb[2], ub[2]), 0.3]);
        }
    }
    let ok = |p: &[f64; 4]| growth_curve(0.0, p) <= apex_fraction * p[0] + 1e-12;
    fit(growth_curve, x, v, &starts, lb, ub, &ok)
}

/// Bending curve through tip angles `a` [degrees] at times `t` [hours].
pub fn fit_bending(t: &[f64], a: &[f64]) -> Option<Fit> {
    let pts: Vec<(f64, f64)> = t
        .iter()
        .zip(a)
        .filter(|(x, y)| x.is_finite() && y.is_finite())
        .map(|(x, y)| (*x, *y))
        .collect();
    if pts.len() < 6 {
        return None;
    }
    let (t0, t1) = (pts[0].0, pts[pts.len() - 1].0);
    let span = (t1 - t0).max(1e-6);
    let n3 = (pts.len() / 4).max(1);
    let mut first: Vec<f64> = pts[..n3].iter().map(|p| p.1).collect();
    let mut last: Vec<f64> = pts[pts.len() - n3..].iter().map(|p| p.1).collect();
    let (a0, a1) = (median(&mut first), median(&mut last));
    let amp = a1 - a0;
    let mid = pts
        .iter()
        .find(|p| (p.1 - a0) * amp.signum() >= 0.5 * amp.abs())
        .map_or(t0 + span / 2.0, |p| p.0);
    // The bending is assumed to happen while recording: t_half in the
    // recorded time [else start and amplitude are not defined by the data]
    let lb = [-90.0, -180.0, t0, span / 200.0];
    let ub = [90.0, 180.0, t1, span / 2.0];
    let mut starts = Vec::new();
    for th in [mid, t0 + span / 4.0, t0 + span / 2.0] {
        for w in [span / 20.0, span / 8.0, span / 3.0] {
            starts.push([a0.clamp(-90.0, 90.0), amp.clamp(-180.0, 180.0), th, w]);
        }
    }
    fit(bending_curve, t, a, &starts, lb, ub, &|_| true)
}

/// What a growth curve says, in the units of its fit [mm, mm / h].
#[derive(Clone, Debug, Serialize)]
pub struct GrowthSummary {
    pub vmax: f64,
    pub k: f64,
    pub x0: f64,
    pub n: f64,
    /// Largest REGR [% / h] of the curve within the measured distances,
    /// and its distance from the apex
    pub regr_peak: f64,
    pub regr_peak_at: f64,
    /// Distance from the apex where the velocity reaches 95 % of vmax [the
    /// end of the growth zone]
    pub zone_95: f64,
    pub r2: f64,
}

/// Summary of a growth curve fitted to velocities measured from `from_mm`
/// to `to_mm` below the apex.
pub fn growth_summary(f: &Fit, from_mm: f64, to_mm: f64) -> GrowthSummary {
    let p = &f.params;
    let dx = 0.005;
    let (mut peak, mut at, mut zone) = (f64::NEG_INFINITY, f64::NAN, f64::NAN);
    let n = (to_mm / dx).ceil() as usize + 1;
    for i in 0..n {
        let x = i as f64 * dx;
        if zone.is_nan() && growth_curve(x, p) >= 0.95 * p[0] {
            zone = x;
        }
        if x + 1e-9 < from_mm {
            continue;
        }
        let r = (growth_curve(x + dx / 2.0, p) - growth_curve(x - dx / 2.0, p)) / dx * 100.0;
        if r > peak {
            peak = r;
            at = x;
        }
    }
    GrowthSummary {
        vmax: p[0],
        k: p[1],
        x0: p[2],
        n: p[3],
        regr_peak: peak,
        regr_peak_at: at,
        zone_95: zone,
        r2: f.r2,
    }
}

/// What a bending curve says [degrees, hours].
#[derive(Clone, Debug, Serialize)]
pub struct BendingSummary {
    pub angle_start: f64,
    pub amplitude: f64,
    pub angle_end: f64,
    pub t_half: f64,
    pub width: f64,
    /// Steepest bending rate [degrees / h]
    pub max_rate: f64,
    /// Time from 10 % to 90 % of the bending [hours]
    pub t_10_90: f64,
    pub r2: f64,
}

pub fn bending_summary(f: &Fit) -> BendingSummary {
    let p = &f.params;
    BendingSummary {
        angle_start: p[0],
        amplitude: p[1],
        angle_end: p[0] + p[1],
        t_half: p[2],
        width: p[3],
        max_rate: p[1] / (4.0 * p[3]),
        t_10_90: 2.0 * 9f64.ln() * p[3],
        r2: f.r2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_growth_curve() {
        let truth = [0.025, 2.5, 1.0, 0.4];
        let x: Vec<f64> = (0..85).map(|i| 0.67 + i as f64 * 0.133).collect();
        let v: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &a)| growth_curve(a, &truth) + 0.0005 * ((i * 7 % 5) as f64 - 2.0) / 2.0)
            .collect();
        let f = fit_growth(&x, &v, 0.1).unwrap();
        let s = growth_summary(&f, 0.67, 12.0);
        assert!(f.r2 > 0.95, "{f:?}");
        assert!((s.vmax - 0.025).abs() < 0.001, "{s:?}");
        assert!(growth_curve(0.0, &f.params) <= 0.1 * s.vmax + 1e-9);
    }

    #[test]
    fn recovers_a_bending_curve() {
        let truth = [-2.0, 30.0, 5.0, 1.5];
        let t: Vec<f64> = (0..24).map(|i| i as f64).collect();
        let a: Vec<f64> = t
            .iter()
            .enumerate()
            .map(|(i, &x)| bending_curve(x, &truth) + ((i * 3 % 7) as f64 - 3.0) * 0.3)
            .collect();
        let f = fit_bending(&t, &a).unwrap();
        let s = bending_summary(&f);
        assert!((s.amplitude - 30.0).abs() < 2.0, "{s:?}");
        assert!((s.t_half - 5.0).abs() < 0.5, "{s:?}");
        assert!((s.max_rate - 5.0).abs() < 1.0, "{s:?}");
    }

    #[test]
    fn too_few_points() {
        assert!(fit_bending(&[0.0, 1.0], &[0.0, 1.0]).is_none());
    }
}
