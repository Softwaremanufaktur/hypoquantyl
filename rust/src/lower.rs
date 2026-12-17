//! Lower hypocotyl segmentation: contour and midline from the binary mask,
//! as `segmentLowerHypocotyl` does it with `mask2clipped` [`extractContour`,
//! `ContourJB.NormalizeOutline` with 'alt', `smooth`, `raw2clipped` method 1
//! and `nateMidline`].

use crate::grid::fspecial_disk;
use crate::matlab::{bracket, linspace};
use crate::matrix::Mat;
use crate::midline::{Midline, MidlineParams};
use crate::morph::{bwboundaries, imdilate, imfilter_logical, strel_disk};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// Settings of the lower segmentation [dsz, smth, npts in the parameters
/// script, seg_lengths and the midline settings from HQ.mat].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LowerParams {
    /// Disk radius for mask smoothing [default 5]
    pub dsz: usize,
    /// Moving-average span for the contour [default 5]
    pub smth: usize,
    /// Points of the interpolated outline [default 151]
    pub npts: usize,
    /// Points per section: left side, top, right side, bottom
    pub seg_lengths: Vec<usize>,
    pub rho: f64,
    pub edg: usize,
    pub res: f64,
    pub mpts: usize,
}

impl Default for LowerParams {
    fn default() -> Self {
        LowerParams {
            dsz: 5,
            smth: 5,
            npts: 151,
            seg_lengths: vec![53, 52, 53, 51],
            rho: 5.0,
            edg: 3,
            res: 0.1,
            mpts: 50,
        }
    }
}

impl LowerParams {
    fn midline(&self) -> MidlineParams {
        MidlineParams {
            rho: self.rho,
            edg: self.edg,
            res: self.res,
            mpts: self.mpts,
        }
    }
}

/// Contour [closed, sum(seg_lengths) + 1 points] and midline of a lower mask.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LowerResult {
    pub contour: Vec<[f64; 2]>,
    pub midline: Vec<[f64; 2]>,
}

/// `mask2clipped(msk, dsz, npts, 'alt', 'Normalize', 1, smth, seg_lengths,
/// mline)`. If it fails, MATLAB retries with 15 and then 30 rows cut from
/// the bottom; the second attempt always fails there [its arguments are
/// passed in the wrong order], so only the first and third are tried here.
pub fn mask2clipped(msk: &Mat, lp: &LowerParams) -> Result<LowerResult> {
    let ml = Midline::Nate {
        seg_lengths: lp.seg_lengths.clone(),
        params: lp.midline(),
    };
    mask2clipped_with(msk, lp, &ml)
}

/// `mask2clipped` with the midline method of the models [HQ.mat's mline].
pub fn mask2clipped_with(msk: &Mat, lp: &LowerParams, ml: &Midline) -> Result<LowerResult> {
    match mask2clipped_once(msk, lp, ml) {
        Ok(r) => Ok(r),
        Err(first) => {
            const BLK: usize = 15;
            if msk.rows <= 2 * BLK {
                return Err(first);
            }
            let keep = msk.rows - 2 * BLK;
            let cut = Mat::from_fn(keep, msk.cols, |r, c| msk.get(r, c));
            mask2clipped_once(&cut, lp, ml).with_context(|| format!("{first:#}"))
        }
    }
}

fn mask2clipped_once(msk: &Mat, lp: &LowerParams, ml: &Midline) -> Result<LowerResult> {
    let c = extract_contour(msk, lp)?;
    let c = raw2clipped(&c, &lp.seg_lengths)?;
    let m = ml.trace(&c)?;
    Ok(LowerResult {
        contour: c,
        midline: m,
    })
}

/// `extractContour(bw, npts, 'alt', 'Normalize', dsz, smth)`: outline of the
/// largest object, interpolated to npts points, starting at the bottom-left
/// and smoothed.
pub fn extract_contour(msk: &Mat, lp: &LowerParams) -> Result<Vec<[f64; 2]>> {
    let bw = smooth_mask(msk, lp.dsz);
    let b = largest_boundary(&bw).context("lower mask is empty")?;
    // [row , col] to [x , y], repeats dropped
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(b.len());
    for p in &b {
        let q = [p[1], p[0]];
        if !pts.contains(&q) {
            pts.push(q);
        }
    }
    let intrp = interpolate_outline(&pts, lp.npts)?;
    let mut c = normalize_alt(&intrp);
    if lp.smth > 0 {
        let x: Vec<f64> = c.iter().map(|p| p[0]).collect();
        let y: Vec<f64> = c.iter().map(|p| p[1]).collect();
        let (xs, ys) = (smooth(&x, lp.smth), smooth(&y, lp.smth));
        for (i, p) in c.iter_mut().enumerate() {
            *p = [xs[i], ys[i]];
        }
    }
    Ok(c)
}

/// Mask smoothing of `extractContour`: disk filter, then dilation.
pub fn smooth_mask(msk: &Mat, dsz: usize) -> Mat {
    if dsz == 0 {
        return msk.clone();
    }
    let f = imfilter_logical(msk, &fspecial_disk(dsz as f64));
    imdilate(&f, &strel_disk(dsz))
}

/// The longest boundary `bwboundaries(bw, 'noholes')` finds [the first one
/// if several are equally long], as (row , col) pixels.
pub fn largest_boundary(bw: &Mat) -> Option<Vec<[f64; 2]>> {
    let mut best: Option<Vec<[f64; 2]>> = None;
    for b in bwboundaries(bw) {
        if best.as_ref().map_or(true, |x| b.len() > x.len()) {
            best = Some(b);
        }
    }
    best
}

/// `interpolateOutline(crds, n)`: n points evenly spaced along the polyline.
pub fn interpolate_outline(crds: &[[f64; 2]], n: usize) -> Result<Vec<[f64; 2]>> {
    if crds.len() < 2 {
        bail!("outline has fewer than 2 points");
    }
    let mut l = vec![0.0];
    for w in crds.windows(2) {
        let d = ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt();
        l.push(l[l.len() - 1] + d);
    }
    if l.windows(2).any(|w| !(w[1] > w[0])) {
        bail!("outline has repeated consecutive points");
    }
    let total = l[l.len() - 1];
    Ok(linspace(0.0, total, n)
        .into_iter()
        .map(|x| match bracket(&l, x) {
            Some(k) => {
                let w = (x - l[k]) / (l[k + 1] - l[k]);
                let (u, v) = (crds[k], crds[k + 1]);
                [u[0] + (v[0] - u[0]) * w, u[1] + (v[1] - u[1]) * w]
            }
            None => [f64::NAN; 2],
        })
        .collect())
}

/// `ContourJB.NormalizeOutline('alt')`: start at the last point within 2 px
/// of the lowest row [largest y].
fn normalize_alt(c: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let ymax = c.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let idx = c.iter().rposition(|p| p[1] >= ymax - 2.0).unwrap_or(0);
    let mut out = c[idx..].to_vec();
    out.extend_from_slice(&c[..idx]);
    out
}

/// `smooth(x, span)` [moving average; the window shrinks near the ends so it
/// stays centred].
pub fn smooth(x: &[f64], span: usize) -> Vec<f64> {
    let span = if span % 2 == 0 {
        span.saturating_sub(1)
    } else {
        span
    };
    let h = span.saturating_sub(1) / 2;
    let n = x.len();
    (0..n)
        .map(|i| {
            let k = h.min(i).min(n - 1 - i);
            x[i - k..=i + k].iter().sum::<f64>() / (2 * k + 1) as f64
        })
        .collect()
}

/// `raw2clipped(cntr, 1, 4, rlen)`: find the four corners from the top and
/// bottom rows and resample each section to its number of points.
pub fn raw2clipped(cntr: &[[f64; 2]], rlen: &[usize]) -> Result<Vec<[f64; 2]>> {
    if rlen.len() != 4 {
        bail!("seg_lengths must have 4 entries");
    }
    let ymax = cntr.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let ymin = cntr.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let bidx: Vec<usize> = (0..cntr.len())
        .filter(|&i| cntr[i][1] >= ymax - 1.0)
        .collect();
    let tidx: Vec<usize> = (0..cntr.len())
        .filter(|&i| cntr[i][1] <= ymin + 1.0)
        .collect();
    if bidx.is_empty() || tidx.is_empty() {
        bail!("contour has no top or bottom");
    }
    // First minimum / maximum, as MATLAB's min and max
    let argext = |idx: &[usize], better: fn(f64, f64) -> bool| {
        let mut k = idx[0];
        for &i in idx {
            if better(cntr[i][0], cntr[k][0]) {
                k = i;
            }
        }
        k
    };
    let lend = argext(&tidx, |a, b| a < b);
    let rstrt = argext(&tidx, |a, b| a > b);
    let rend = argext(&bidx, |a, b| a > b);
    let mut crns = vec![0usize, lend, rstrt, rend];
    crns.sort_unstable();

    let c = &cntr[..cntr.len() - 1];
    let starts = [crns[0], crns[1], crns[2], crns[3]];
    let ends = [crns[1], crns[2], crns[3], c.len()];
    let mut out = Vec::new();
    for s in 0..4 {
        // cntr(i : e) with e = next start - 1 [inclusive, 1-based]
        let (i, e) = (starts[s], ends[s]);
        if e <= i {
            bail!("contour corners are out of order");
        }
        out.extend(interpolate_outline(&c[i..e], rlen[s])?);
    }
    if out[0] != out[out.len() - 1] {
        out.push(out[0]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_matches_matlab_ends() {
        let s = smooth(&[1.0, 2.0, 4.0, 8.0, 16.0, 32.0], 5);
        assert_eq!(s[0], 1.0);
        assert_eq!(s[1], 7.0 / 3.0);
        assert_eq!(s[2], 31.0 / 5.0);
        assert_eq!(s[5], 32.0);
    }
}
