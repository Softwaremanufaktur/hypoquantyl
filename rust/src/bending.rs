//! Bending of the hypocotyl, from the midline of each frame.
//!
//! - Tip angle: direction of the straight part just below the apical hook,
//!   from `skip_mm` to `skip_mm + length_mm` along the midline from the apex,
//!   in degrees from straight up. Signed: positive when the hypocotyl leans
//!   to the `positive` side of the image ["right" or "left"]. Also relative
//!   to each seedling's first frame with a midline [the bending since then].
//! - Curvature: how fast that direction turns along the midline [degrees
//!   per mm], at each distance from the apex. Positive when, going up
//!   towards the apex, the hypocotyl turns to the `positive` side, so the
//!   curvature summed over a stretch is the change of angle over it.
//!
//! Midlines run from the base to the apex [HypoQuantyl's order: the last
//! point is the apex], in pixels. Nothing here needs the images, so MATLAB
//! can call the same code through `hq bending` [`BendingJob`].

use crate::matrix::Mat;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Spacing of the points the midline is resampled at [mm].
const STEP_MM: f64 = 0.01;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct BendingParams {
    /// Compute the tip angle
    pub tip_angle: bool,
    /// Compute the curvature maps
    pub curvature: bool,
    /// Where the straight part below the hook starts and how long it is
    /// [mm along the midline from the apex]
    pub skip_mm: f64,
    pub length_mm: f64,
    /// Side of the image that counts as positive: "right" or "left"
    pub positive: String,
    /// Smoothing along the midline before the curvature [mm, Gaussian
    /// sigma; 0: none]
    pub smooth_mm: f64,
    /// Smoothing of the curvature maps over time [frames, moving average;
    /// 1: none]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub smooth_frames: usize,
    /// Points along the midline in the curvature maps
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub points: usize,
}

impl Default for BendingParams {
    fn default() -> Self {
        BendingParams {
            tip_angle: true,
            curvature: true,
            skip_mm: 0.5,
            length_mm: 0.5,
            positive: "right".into(),
            smooth_mm: 0.1,
            smooth_frames: 1,
            points: 200,
        }
    }
}

impl BendingParams {
    /// +1 when right is positive, -1 when left is.
    pub fn sign(&self) -> Result<f64> {
        match self.positive.to_ascii_lowercase().as_str() {
            "right" | "" => Ok(1.0),
            "left" => Ok(-1.0),
            o => bail!("bending.positive is '{o}': use \"right\" or \"left\""),
        }
    }

    pub fn check(&self) -> Result<()> {
        self.sign()?;
        if !(self.skip_mm >= 0.0) || !(self.length_mm > 0.0) {
            bail!("bending.skip_mm must be 0 or more and bending.length_mm more than 0");
        }
        if !(self.smooth_mm >= 0.0) {
            bail!("bending.smooth_mm must be 0 or more");
        }
        if self.points < 2 {
            bail!("bending.points must be at least 2");
        }
        Ok(())
    }

    pub fn any(&self) -> bool {
        self.tip_angle || self.curvature
    }
}

/// Points every `step` pixels along the midline, from the apex [its last
/// point] down to its first point.
fn from_apex(m: &[[f64; 2]], step: f64) -> Vec<[f64; 2]> {
    let p: Vec<[f64; 2]> = m.iter().rev().copied().collect();
    if p.len() < 2 {
        return p;
    }
    let mut out = vec![p[0]];
    let mut want = step; // arc length of the next point
    let mut done = 0.0; // arc length at the start of segment i
    for w in p.windows(2) {
        let d = ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt();
        while d > 0.0 && want <= done + d + 1e-9 {
            let t = ((want - done) / d).min(1.0);
            out.push([
                w[0][0] + t * (w[1][0] - w[0][0]),
                w[0][1] + t * (w[1][1] - w[0][1]),
            ]);
            want += step;
        }
        done += d;
    }
    out
}

/// Midline length [pixels].
pub fn arc_length(m: &[[f64; 2]]) -> f64 {
    m.windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .sum()
}

/// Angle [degrees] of a direction from straight up, + towards the positive
/// side [image y points down].
fn angle(dx: f64, dy: f64, sign: f64) -> f64 {
    (sign * dx).atan2(-dy).to_degrees()
}

/// Tip angle of one midline [degrees], or None when it is shorter than
/// `skip_mm + length_mm`.
pub fn tip_angle(m: &[[f64; 2]], p: &BendingParams, pix_per_mm: f64) -> Option<f64> {
    let sign = p.sign().ok()?;
    let step = STEP_MM * pix_per_mm;
    let q = from_apex(m, step);
    let (i0, i1) = (
        (p.skip_mm / STEP_MM).round() as usize,
        ((p.skip_mm + p.length_mm) / STEP_MM).round() as usize,
    );
    if q.len() <= i1 || i1 <= i0 {
        return None;
    }
    let seg = &q[i0..=i1];
    // Direction of the best line through the points [principal axis]
    let n = seg.len() as f64;
    let (mx, my) = (
        seg.iter().map(|v| v[0]).sum::<f64>() / n,
        seg.iter().map(|v| v[1]).sum::<f64>() / n,
    );
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for v in seg {
        let (dx, dy) = (v[0] - mx, v[1] - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let th = 0.5 * (2.0 * sxy).atan2(sxx - syy);
    let (mut ux, mut uy) = (th.cos(), th.sin());
    // Point it towards the apex [seg[0] is the end nearer the apex]
    let (tx, ty) = (
        seg[0][0] - seg[seg.len() - 1][0],
        seg[0][1] - seg[seg.len() - 1][1],
    );
    if ux * tx + uy * ty < 0.0 {
        ux = -ux;
        uy = -uy;
    }
    Some(angle(ux, uy, sign))
}

/// Gaussian smoothing with sigma in samples; the kernel is cut at the ends
/// and normalised there.
fn gauss(v: &[f64], sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 || v.len() < 2 {
        return v.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let w: Vec<f64> = (-r..=r)
        .map(|k| (-0.5 * (k as f64 / sigma).powi(2)).exp())
        .collect();
    let n = v.len() as isize;
    (0..n)
        .map(|i| {
            let (mut s, mut ws) = (0.0, 0.0);
            for k in -r..=r {
                let j = i + k;
                if (0..n).contains(&j) {
                    let wk = w[(k + r) as usize];
                    s += wk * v[j as usize];
                    ws += wk;
                }
            }
            s / ws
        })
        .collect()
}

/// Curvature [degrees per mm] every `STEP_MM` from the apex down, or None
/// for a midline too short to have one.
pub fn curvature_profile(m: &[[f64; 2]], p: &BendingParams, pix_per_mm: f64) -> Option<Vec<f64>> {
    let sign = p.sign().ok()?;
    let q = from_apex(m, STEP_MM * pix_per_mm);
    let n = q.len();
    if n < 3 {
        return None;
    }
    // Direction towards the apex at each point, unwrapped
    let mut phi = Vec::with_capacity(n);
    for k in 0..n {
        let (a, b) = (k.saturating_sub(1), (k + 1).min(n - 1));
        let a_ = angle(q[a][0] - q[b][0], q[a][1] - q[b][1], sign);
        let a_ = match phi.last() {
            Some(&prev) => {
                let mut x: f64 = a_;
                while x - prev > 180.0 {
                    x -= 360.0;
                }
                while x - prev < -180.0 {
                    x += 360.0;
                }
                x
            }
            None => a_,
        };
        phi.push(a_);
    }
    let phi = gauss(&phi, p.smooth_mm / STEP_MM);
    // s grows away from the apex; positive curvature turns to the positive
    // side going up, so it is minus the derivative along s
    Some(
        (0..n)
            .map(|k| {
                let (a, b) = (k.saturating_sub(1), (k + 1).min(n - 1));
                -(phi[b] - phi[a]) / ((b - a) as f64 * STEP_MM)
            })
            .collect(),
    )
}

/// Value of a profile [one value every `STEP_MM`] at `s` mm, linearly
/// interpolated; NaN beyond its end.
fn at(prof: &[f64], s: f64) -> f64 {
    let x = s / STEP_MM;
    let i = x.floor() as usize;
    if i + 1 < prof.len() {
        let t = x - i as f64;
        prof[i] * (1.0 - t) + prof[i + 1] * t
    } else if i + 1 == prof.len() && (x - i as f64) < 1e-6 {
        prof[i]
    } else {
        f64::NAN
    }
}

/// Moving average over `w` columns, centred, NaN ignored.
fn smooth_columns(m: &Mat, w: usize) -> Mat {
    if w <= 1 {
        return m.clone();
    }
    let (lo, hi) = ((w - 1) / 2, w / 2);
    Mat::from_fn(m.rows, m.cols, |r, c| {
        let (a, b) = (c.saturating_sub(lo), (c + hi).min(m.cols - 1));
        let v: Vec<f64> = (a..=b)
            .map(|j| m.get(r, j))
            .filter(|v| !v.is_nan())
            .collect();
        if v.is_empty() || m.get(r, c).is_nan() {
            f64::NAN
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    })
}

/// Mean, standard error and count of values, NaN ignored [no values: NaN;
/// one value: standard error 0].
fn mean_sem(v: impl Iterator<Item = f64>) -> (f64, f64, f64) {
    let v: Vec<f64> = v.filter(|x| !x.is_nan()).collect();
    let n = v.len() as f64;
    if v.is_empty() {
        return (f64::NAN, f64::NAN, 0.0);
    }
    let u = v.iter().sum::<f64>() / n;
    if v.len() < 2 {
        return (u, 0.0, n);
    }
    let ss: f64 = v.iter().map(|x| (x - u).powi(2)).sum();
    (u, (ss / (n - 1.0)).sqrt() / n.sqrt(), n)
}

/// One seedling: a value per frame, NaN where a frame has no midline or one
/// that is too short.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SeedlingBending {
    pub tip_angle: Vec<f64>,
    pub tip_angle_relative: Vec<f64>,
    /// Curvature [distance from the apex x frame]
    #[serde(skip)]
    pub curvature: Option<Mat>,
}

/// Mean, standard error and number of seedlings, a value per frame.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Series {
    pub mean: Vec<f64>,
    pub sem: Vec<f64>,
    pub n: Vec<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct Bending {
    pub params: BendingParams,
    pub seedlings: Vec<SeedlingBending>,
    /// Seedlings [index into `seedlings`] in the averages
    pub averaged: Vec<usize>,
    pub tip_angle: Option<Series>,
    pub tip_angle_relative: Option<Series>,
    /// Length of the curvature maps from the apex [mm]: the shortest
    /// midline of the averaged seedlings
    pub curvature_length_mm: f64,
    pub curvature: Option<Mat>,
    pub curvature_sem: Option<Mat>,
    pub curvature_n: Option<Mat>,
}

impl Bending {
    /// Distance from the apex of each curvature map row [mm].
    pub fn distance_mm(&self) -> Vec<f64> {
        let n = self.params.points;
        (0..n)
            .map(|i| self.curvature_length_mm * i as f64 / (n - 1).max(1) as f64)
            .collect()
    }
}

/// Bending of every seedling [`midlines[seedling][frame]`, empty when a
/// frame has none] and the average over those with `averaged[seedling]`.
pub fn analyse(
    midlines: &[Vec<Vec<[f64; 2]>>],
    averaged: &[bool],
    p: &BendingParams,
    pix_per_mm: f64,
) -> Result<Bending> {
    p.check()?;
    if averaged.len() != midlines.len() {
        bail!("one 'averaged' flag per seedling is needed");
    }
    let nfrm = midlines.iter().map(Vec::len).max().unwrap_or(0);
    let avg: Vec<usize> = (0..midlines.len()).filter(|&i| averaged[i]).collect();
    let mut out = Bending {
        params: p.clone(),
        averaged: avg.clone(),
        ..Bending::default()
    };

    // Common length of the curvature maps
    if p.curvature {
        out.curvature_length_mm = avg
            .iter()
            .flat_map(|&i| midlines[i].iter())
            .filter(|m| m.len() >= 2)
            .map(|m| arc_length(m) / pix_per_mm)
            .fold(f64::INFINITY, f64::min);
        if !out.curvature_length_mm.is_finite() {
            out.curvature_length_mm = 0.0;
        }
    }
    let dist = out.distance_mm();

    for mids in midlines {
        let mut s = SeedlingBending::default();
        if p.tip_angle {
            s.tip_angle = (0..nfrm)
                .map(|f| {
                    mids.get(f)
                        .and_then(|m| tip_angle(m, p, pix_per_mm))
                        .unwrap_or(f64::NAN)
                })
                .collect();
            let first = s.tip_angle.iter().copied().find(|v| !v.is_nan());
            s.tip_angle_relative = s
                .tip_angle
                .iter()
                .map(|&v| first.map_or(f64::NAN, |a| v - a))
                .collect();
        }
        if p.curvature && out.curvature_length_mm > 0.0 {
            let cols: Vec<Vec<f64>> = (0..nfrm)
                .map(|f| {
                    match mids
                        .get(f)
                        .and_then(|m| curvature_profile(m, p, pix_per_mm))
                    {
                        Some(prof) => dist.iter().map(|&d| at(&prof, d)).collect(),
                        None => vec![f64::NAN; dist.len()],
                    }
                })
                .collect();
            s.curvature = Some(smooth_columns(&Mat::from_cols(&cols), p.smooth_frames));
        }
        out.seedlings.push(s);
    }

    if avg.is_empty() || nfrm == 0 {
        return Ok(out);
    }
    if p.tip_angle {
        let series = |get: &dyn Fn(&SeedlingBending) -> &Vec<f64>| {
            let mut sr = Series::default();
            for f in 0..nfrm {
                let (u, e, n) = mean_sem(avg.iter().map(|&i| get(&out.seedlings[i])[f]));
                sr.mean.push(u);
                sr.sem.push(e);
                sr.n.push(n);
            }
            sr
        };
        out.tip_angle = Some(series(&|s| &s.tip_angle));
        out.tip_angle_relative = Some(series(&|s| &s.tip_angle_relative));
    }
    if p.curvature && out.curvature_length_mm > 0.0 {
        let maps: Vec<&Mat> = avg
            .iter()
            .filter_map(|&i| out.seedlings[i].curvature.as_ref())
            .collect();
        let rows = dist.len();
        let (mut u, mut e, mut n) = (
            Mat::zeros(rows, nfrm),
            Mat::zeros(rows, nfrm),
            Mat::zeros(rows, nfrm),
        );
        for c in 0..nfrm {
            for r in 0..rows {
                let (a, b, k) = mean_sem(maps.iter().map(|m| m.get(r, c)));
                u.set(r, c, a);
                e.set(r, c, b);
                n.set(r, c, k);
            }
        }
        out.curvature = Some(u);
        out.curvature_sem = Some(e);
        out.curvature_n = Some(n);
    }
    Ok(out)
}

/// `hq bending` input: the midlines of each seedling, frame by frame [an
/// empty list where a frame has none]. MATLAB's `jsonencode` writes it.
#[derive(Debug, Deserialize, Serialize)]
pub struct BendingJob {
    #[serde(default)]
    pub params: BendingParams,
    pub pix_per_mm: f64,
    pub seedlings: Vec<BendingSeedlingInput>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct BendingSeedlingInput {
    #[serde(default)]
    pub name: String,
    /// Leave this seedling out of the averages
    #[serde(default)]
    pub exclude: bool,
    /// Midline of each frame: a list of [x , y] points, base to apex
    pub midlines: Vec<Vec<[f64; 2]>>,
}

/// Matrix as a list of rows [what MATLAB's jsondecode turns into a matrix].
fn rows(m: &Mat) -> Vec<Vec<f64>> {
    (0..m.rows)
        .map(|r| (0..m.cols).map(|c| m.get(r, c)).collect())
        .collect()
}

/// `hq bending` output [NaN becomes null, which jsondecode reads as NaN in
/// a numeric array].
pub fn job_output(job: &BendingJob, b: &Bending) -> serde_json::Value {
    use serde_json::json;
    let seedlings: Vec<_> = job
        .seedlings
        .iter()
        .zip(&b.seedlings)
        .map(|(i, s)| {
            json!({
                "name": i.name,
                "tip_angle": s.tip_angle,
                "tip_angle_relative": s.tip_angle_relative,
                "curvature": s.curvature.as_ref().map(rows),
            })
        })
        .collect();
    json!({
        "version": 1,
        "about": "tip angles [degrees from straight up, + towards params.positive], a value per frame; curvature [degrees per mm, a row per distance from the apex (distance_mm), a column per frame]; averaged: seedlings in the averages [from 1]",
        "params": b.params,
        "distance_mm": b.distance_mm(),
        "averaged": b.averaged.iter().map(|i| i + 1).collect::<Vec<_>>(),
        "tip_angle": b.tip_angle,
        "tip_angle_relative": b.tip_angle_relative,
        "curvature": b.curvature.as_ref().map(rows),
        "curvature_sem": b.curvature_sem.as_ref().map(rows),
        "seedlings": seedlings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PPM: f64 = 184.5;

    /// Base-to-apex points of a straight line.
    fn line(base: [f64; 2], apex: [f64; 2], n: usize) -> Vec<[f64; 2]> {
        (0..n)
            .map(|i| {
                let t = i as f64 / (n - 1) as f64;
                [
                    base[0] + t * (apex[0] - base[0]),
                    base[1] + t * (apex[1] - base[1]),
                ]
            })
            .collect()
    }

    /// Arc of radius r [pixels] from straight up, turning right going up.
    fn arc(r: f64, turn_deg: f64, n: usize) -> Vec<[f64; 2]> {
        (0..n)
            .map(|i| {
                let th = turn_deg.to_radians() * i as f64 / (n - 1) as f64;
                [500.0 - r * th.cos(), 1000.0 - r * th.sin()]
            })
            .collect()
    }

    #[test]
    fn straight_and_leaning() {
        let p = BendingParams::default();
        let up = line([100.0, 900.0], [100.0, 300.0], 50);
        assert!(tip_angle(&up, &p, PPM).unwrap().abs() < 1e-9);
        // Apex to the right of the base: leans right
        let right = line([100.0, 900.0], [400.0, 300.0], 50);
        let a = tip_angle(&right, &p, PPM).unwrap();
        assert!(
            (a - (300.0f64).atan2(600.0).to_degrees()).abs() < 1e-9,
            "{a}"
        );
        let left = BendingParams {
            positive: "left".into(),
            ..p.clone()
        };
        assert!((tip_angle(&right, &left, PPM).unwrap() + a).abs() < 1e-9);
        // Too short for skip + length [1 mm]
        let short = line([100.0, 900.0], [100.0, 900.0 - 0.9 * PPM], 50);
        assert!(tip_angle(&short, &p, PPM).is_none());
        let k = curvature_profile(&up, &p, PPM).unwrap();
        assert!(k.iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn arc_curvature() {
        // Radius 2 mm: 1 / 2 rad per mm = 28.65 degrees per mm, positive
        let r = 2.0 * PPM;
        let m = arc(r, 90.0, 400);
        let p = BendingParams::default();
        let k = curvature_profile(&m, &p, PPM).unwrap();
        let want = (0.5f64).to_degrees();
        let mid = &k[50..k.len() - 50];
        assert!(
            mid.iter().all(|v| (v - want).abs() < 0.05),
            "{:?}",
            &mid[..3]
        );
        // Tip angle: tangent of the arc between 0.5 and 1 mm below the
        // apex [turned 90 degrees at the apex]
        let a = tip_angle(&m, &p, PPM).unwrap();
        let mid_s = 0.75; // mm below the apex
        let expect = 90.0 - (mid_s / 2.0f64).to_degrees();
        assert!((a - expect).abs() < 0.1, "{a} vs {expect}");
    }

    #[test]
    fn averages_and_relative() {
        let p = BendingParams::default();
        let up = line([100.0, 900.0], [100.0, 300.0], 50);
        let right = line([100.0, 900.0], [400.0, 300.0], 50);
        let mids = vec![
            vec![up.clone(), right.clone(), Vec::new()],
            vec![up.clone(), up.clone(), up.clone()],
        ];
        let b = analyse(&mids, &[true, true], &p, PPM).unwrap();
        let s0 = &b.seedlings[0];
        assert!(s0.tip_angle[2].is_nan());
        assert!((s0.tip_angle_relative[1] - s0.tip_angle[1]).abs() < 1e-9);
        let ta = b.tip_angle.as_ref().unwrap();
        assert_eq!(ta.n, vec![2.0, 2.0, 1.0]);
        assert!((ta.mean[1] - s0.tip_angle[1] / 2.0).abs() < 1e-9);
        assert_eq!(ta.sem[2], 0.0);
        let c = b.curvature.as_ref().unwrap();
        assert_eq!((c.rows, c.cols), (p.points, 3));
        assert!((b.curvature_length_mm - 600.0 / PPM).abs() < 1e-9);
        // Excluded seedlings stay out of the averages
        let b = analyse(&mids, &[false, true], &p, PPM).unwrap();
        assert!(b.tip_angle.unwrap().mean[1].abs() < 1e-9);
    }
}
