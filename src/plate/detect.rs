//! Finding the hypocotyls in one frame of a plate photo.
//!
//! 1. Remove the plate's vertical stripes [running median over many rows].
//! 2. At half size, a ridge filter [Sato] marks bright thin lines; pixels
//!    above `ridge_low_percentile` that touch one above `ridge_percentile`
//!    form the candidates. Candidates chained into one wide blob are split
//!    with the strict threshold.
//! 3. Each candidate: holes filled, thinned, the longest path through the
//!    skeleton, oriented base [lowest end] to apex, then moved onto the
//!    middle of the stem at full size and measured [width, contrast].
//! 4. Optional: the line is followed past the apex [faint bent tops].
//! 5. Candidates that look like plate stripes, edges, reflections or
//!    blurred ghosts are marked with the reason.

use super::filters::*;
use super::PlateParams;
use rayon::prelude::*;

/// One candidate hypocotyl in one frame.
#[derive(Clone, Debug)]
pub struct Detection {
    /// Midline, apex first, [row, col] full-size pixels
    pub path: Vec<[f64; 2]>,
    /// Points at the start of `path` added by following the line past the
    /// apex [0 when off]
    pub ext: usize,
    /// Width [pixels] and contrast at each point [NaN on the extension]
    pub width: Vec<f64>,
    pub contrast: Vec<f64>,
    /// Median contrast and width, length [pixels], straightness, spans
    pub c: f64,
    pub w: f64,
    pub length: f64,
    pub xres: f64,
    pub dx: f64,
    pub dy: f64,
    pub bg: f64,
    pub border: bool,
    /// Where the hypocotyl meets the root [index into `path`], when seen
    pub junction: Option<usize>,
    /// Why it was rejected ["" = kept]
    pub reject: String,
}

/// Arc length of a path.
pub fn arc_len(p: &[[f64; 2]]) -> f64 {
    p.windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .sum()
}

/// Gaussian smoothing of a path along its length ["nearest" ends].
pub fn smooth_path(p: &[[f64; 2]], sigma: f64) -> Vec<[f64; 2]> {
    let a: Vec<f64> = p.iter().map(|q| q[0]).collect();
    let b: Vec<f64> = p.iter().map(|q| q[1]).collect();
    let (a, b) = (gauss1d(&a, sigma, true), gauss1d(&b, sigma, true));
    a.into_iter().zip(b).map(|(r, c)| [r, c]).collect()
}

/// Unit tangents [numpy gradient: central inside, one-sided at the ends].
fn tangents(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = p.len();
    (0..n)
        .map(|i| {
            let (a, b, den) = if n < 2 {
                (0, 0, 1.0)
            } else if i == 0 {
                (0, 1, 1.0)
            } else if i == n - 1 {
                (n - 2, n - 1, 1.0)
            } else {
                (i - 1, i + 1, 2.0)
            };
            let d = [(p[b][0] - p[a][0]) / den, (p[b][1] - p[a][1]) / den];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt() + 1e-12;
            [d[0] / l, d[1] / l]
        })
        .collect()
}

/// Move the path onto the middle of the stem [not onto one bright edge]
/// and measure its width and contrast at each point.
pub fn refine(g: &Gray, pa: &[[f64; 2]]) -> (Vec<[f64; 2]>, Vec<f64>, Vec<f64>) {
    const HALF: i64 = 16;
    const LEVEL: f64 = 0.35;
    const ITERS: usize = 2;
    let t: Vec<f64> = (-HALF..=HALF).map(|v| v as f64).collect();
    let c = HALF as usize;
    let mut pa = pa.to_vec();
    let mut wd = vec![0.0; pa.len()];
    let mut ct = vec![0.0; pa.len()];
    for it in 0..=ITERS {
        let d = tangents(&pa);
        let mut off = vec![0.0; pa.len()];
        for (i, (p, dv)) in pa.iter().zip(&d).enumerate() {
            let nv = [-dv[1], dv[0]];
            let prof: Vec<f64> = t
                .iter()
                .map(|s| g.bilinear(p[0] + s * nv[0], p[1] + s * nv[1]))
                .collect();
            let prof = gauss1d(&prof, 2.0, false);
            let n = prof.len();
            let mut outer: Vec<f64> = prof[..5].iter().chain(&prof[n - 5..]).copied().collect();
            outer.sort_by(f64::total_cmp);
            let bg = 0.5 * (outer[4] + outer[5]);
            let mut m = c - 6;
            for k in c - 6..=c + 6 {
                if prof[k] > prof[m] {
                    m = k;
                }
            }
            let pk = prof[m];
            let above = |k: usize| prof[k] > bg + LEVEL * (pk - bg);
            let (mut a, mut b) = (m, m);
            while a > 0 && above(a - 1) {
                a -= 1;
            }
            while b < n - 1 && above(b + 1) {
                b += 1;
            }
            off[i] = 0.5 * (t[a] + t[b]);
            wd[i] = (b - a + 1) as f64;
            ct[i] = pk - bg;
        }
        if it == ITERS {
            break;
        }
        let off = gauss1d(&off, 2.0, true);
        let moved: Vec<[f64; 2]> = pa
            .iter()
            .zip(&d)
            .zip(&off)
            .map(|((p, dv), o)| [p[0] - o * dv[1], p[1] + o * dv[0]])
            .collect();
        pa = smooth_path(&moved, 4.0);
    }
    (pa, wd, ct)
}

/// Follow a bright or dark line beyond the last point of `pa` [base to
/// apex] with a matched line detector on `gz`: the mean along a short
/// segment ahead minus the mean of two parallel segments beside it.
/// Returns only the new points.
pub fn extend(pa: &[[f64; 2]], gz: &Gray, thr: f64) -> Vec<[f64; 2]> {
    const STEP: f64 = 2.0;
    const SEG: f64 = 16.0;
    const SIDE: f64 = 6.0;
    const MAXN: usize = 60;
    const BACK: usize = 10;
    const MISS: usize = 3;
    let n0 = pa.len();
    if n0 < 2 {
        return Vec::new();
    }
    let last = pa[n0 - 1];
    let prev = pa[n0.saturating_sub(1 + BACK)];
    let mut d = [last[0] - prev[0], last[1] - prev[1]];
    let l = (d[0] * d[0] + d[1] * d[1]).sqrt() + 1e-9;
    d = [d[0] / l, d[1] / l];
    let u: Vec<f64> = (0..8).map(|k| 0.5 + (SEG - 0.5) * k as f64 / 7.0).collect();
    let (h, w) = (gz.h as f64, gz.w as f64);
    let mut pts: Vec<[f64; 2]> = Vec::new();
    let mut p = last;
    let (mut bad, mut keep) = (0usize, 0usize);
    let sample = |q: [f64; 2]| -> f64 {
        // scipy map_coordinates order 1, constant 0 outside [never reached:
        // segments outside are skipped]
        gz.bilinear(q[0], q[1])
    };
    for _ in 0..MAXN {
        let mut best: Option<(f64, [f64; 2], [f64; 2])> = None;
        for ai in -8..=8 {
            let a = (ai as f64 * 5.0).to_radians();
            let (ca, sa) = (a.cos(), a.sin());
            let dd = [ca * d[0] - sa * d[1], sa * d[0] + ca * d[1]];
            let nv = [-dd[1], dd[0]];
            let q: Vec<[f64; 2]> = u
                .iter()
                .map(|s| [p[0] + s * dd[0], p[1] + s * dd[1]])
                .collect();
            if q.iter()
                .any(|v| v[0] < 2.0 || v[1] < 2.0 || v[0] > h - 3.0 || v[1] > w - 3.0)
            {
                continue;
            }
            let mean = |o: f64| {
                q.iter()
                    .map(|v| sample([v[0] + o * nv[0], v[1] + o * nv[1]]))
                    .sum::<f64>()
                    / q.len() as f64
            };
            let on = mean(0.0);
            let off = 0.5 * (mean(SIDE) + mean(-SIDE));
            let v = (on - off).abs() - 0.3 * a.abs();
            if best.as_ref().is_none_or(|b| v > b.0) {
                best = Some((v, [p[0] + STEP * dd[0], p[1] + STEP * dd[1]], dd));
            }
        }
        let Some((v, np, dd)) = best else { break };
        if v < thr {
            bad += 1;
            if bad > MISS {
                break;
            }
        } else {
            bad = 0;
            keep = pts.len() + 1;
        }
        pts.push(np);
        p = np;
        let nd = [0.6 * d[0] + 0.4 * dd[0], 0.6 * d[1] + 0.4 * dd[1]];
        let l = (nd[0] * nd[0] + nd[1] * nd[1]).sqrt() + 1e-12;
        d = [nd[0] / l, nd[1] / l];
    }
    pts.truncate(keep);
    if pts.is_empty() {
        return pts;
    }
    // Smooth together with the apex, then drop the apex again
    let mut all = vec![last];
    all.extend(pts);
    smooth_path(&all, 1.5)[1..].to_vec()
}

/// Every candidate of one frame, the rejected ones marked.
/// Split a piece that is no line with the first of `levels` [ridge
/// thresholds, ascending]: line-shaped parts are kept, the others are split
/// again with the next level.
fn split_stricter(reg: &Region, r: &Gray, levels: &[f32], out: &mut Vec<Region>) {
    let Some((&t, rest)) = levels.split_first() else {
        return;
    };
    let sub: Vec<bool> = (0..reg.h * reg.w)
        .map(|i| {
            let (y, x) = (i / reg.w, i % reg.w);
            reg.mask[i] && r.d[(reg.y0 + y) * r.w + reg.x0 + x] > t
        })
        .collect();
    let sub = remove_small(&sub, reg.w, reg.h, 150);
    let (sl, sn) = label(&sub, reg.w, reg.h, true);
    for mut s in regions(&sl, sn, reg.w) {
        s.y0 += reg.y0;
        s.x0 += reg.x0;
        if s.major >= 2.5 * s.minor {
            out.push(s);
        } else {
            split_stricter(&s, r, rest, out);
        }
    }
}

pub fn detect(g0: &Gray, p: &PlateParams) -> Vec<Detection> {
    let g = destripe(g0, 2001, 8);
    let mut hz = half(&g);
    hz.zscore();
    let r = sato_bright(&hz, &[1.5, 2.0, 2.5]);
    let hi = percentile(&r.d, p.ridge_percentile);
    let lo = percentile(&r.d, p.ridge_low_percentile);
    let (rw, rh) = (r.w, r.h);
    let bw = hysteresis(&r, lo, hi);
    let bw = remove_small(&bw, rw, rh, 150);
    let (lab, n) = label(&bw, rw, rh, true);
    let strict_raw: Vec<bool> = r.d.iter().map(|&v| v > hi).collect();
    let strict = remove_small(&strict_raw, rw, rh, 150);
    // Stricter ridge thresholds for pieces that still are no line
    let stricter: Vec<f32> = [1.0, 2.0, 2.5]
        .iter()
        .map(|d| p.ridge_percentile + d * (100.0 - p.ridge_percentile) / 3.0)
        .map(|q| percentile(&r.d, q))
        .collect();

    // Candidates [regions with their box offset in the half image]
    let mut regs: Vec<Region> = Vec::new();
    for reg in regions(&lab, n, rw) {
        if reg.major >= 2.5 * reg.minor && reg.major < 700.0 {
            regs.push(reg);
            continue;
        }
        // Chained blob: split with the strict threshold inside it
        let sub: Vec<bool> = (0..reg.h * reg.w)
            .map(|i| {
                let (y, x) = (i / reg.w, i % reg.w);
                reg.mask[i] && strict[(reg.y0 + y) * rw + reg.x0 + x]
            })
            .collect();
        let (sl, sn) = label(&sub, reg.w, reg.h, true);
        for mut s in regions(&sl, sn, reg.w) {
            s.y0 += reg.y0;
            s.x0 += reg.x0;
            if s.major >= 2.5 * s.minor {
                regs.push(s);
            } else {
                // Still not a line [a seedling glued to grain, e.g. in
                // brightened, noisy parts]: split again, stricter each time
                split_stricter(&s, &r, &stricter, &mut regs);
            }
        }
    }
    regs.retain(|r| r.major >= 40.0 && r.major >= 2.5 * r.minor);

    // Robust z of the destriped image for following the line past the apex
    let gz = if p.extend_apex {
        let mut z = g.clone();
        z.zscore();
        Some(gaussian(&z, 1.0, 0, 0))
    } else {
        None
    };
    let mut out: Vec<Detection> = regs
        .par_iter()
        .filter_map(|reg| {
            let filled = fill_holes(&reg.mask, reg.w, reg.h);
            let sk = skeletonize(&filled, reg.w, reg.h);
            let mut ph: Vec<[f64; 2]> = longest_path(&sk, reg.w, reg.h)
                .into_iter()
                .map(|q| [q[0] + reg.y0 as f64, q[1] + reg.x0 as f64])
                .collect();
            if ph.len() < 15 {
                return None;
            }
            if ph[0][0] < ph[ph.len() - 1][0] {
                ph.reverse(); // base [lowest end] first
            }
            let pa: Vec<[f64; 2]> = ph.iter().rev().map(|q| [q[0] * 2.0, q[1] * 2.0]).collect();
            let (mut pa, mut wd, mut ct) = refine(&g, &smooth_path(&pa, 3.0));
            let mut ext = 0;
            if let Some(gz) = &gz {
                let base_first: Vec<[f64; 2]> = pa.iter().rev().copied().collect();
                let ex = extend(&base_first, gz, p.extend_threshold);
                if !ex.is_empty() {
                    ext = ex.len();
                    let mut np: Vec<[f64; 2]> = ex.into_iter().rev().collect();
                    np.extend(pa);
                    pa = np;
                    let mut nw = vec![f64::NAN; ext];
                    nw.extend(wd);
                    wd = nw;
                    let mut nc = vec![f64::NAN; ext];
                    nc.extend(ct);
                    ct = nc;
                }
            }
            let mut d = measure(pa, ext, wd, ct);
            d.junction = junction(&d.path, &d.width, d.ext, p.pix_per_mm);
            Some(d)
        })
        .collect();

    // Background brightness [coarse median of the original image]
    let small = median_square(&subsample(g0, 16), 7);
    for d in &mut out {
        let v: Vec<f64> = d
            .path
            .iter()
            .map(|q| {
                let y = ((q[0] / 16.0) as usize).min(small.h - 1);
                let x = ((q[1] / 16.0) as usize).min(small.w - 1);
                small.at(y, x) as f64
            })
            .collect();
        d.bg = nanmedian(&v);
        let (hh, ww) = (g0.h as f64, g0.w as f64);
        let m = p.border * ww;
        let near = d
            .path
            .iter()
            .filter(|q| q[1] < m || q[1] > ww - m || q[0] < 0.3 * m || q[0] > hh - m)
            .count();
        d.border = near as f64 > 0.2 * d.path.len() as f64;
    }
    if out.is_empty() {
        return out;
    }
    let wm = nanmedian(&out.iter().map(|d| d.w).collect::<Vec<_>>());
    let cm = nanmedian(&out.iter().map(|d| d.c).collect::<Vec<_>>());
    let mut sd = small.d.clone();
    let bm = median_f32(&mut sd) as f64;
    let mut dev: Vec<f32> = small
        .d
        .iter()
        .map(|v| (*v as f64 - bm).abs() as f32)
        .collect();
    let bs = 1.4826 * median_f32(&mut dev) as f64;
    let min_len = p.min_length_mm * p.pix_per_mm;
    for d in &mut out {
        let mut why: Vec<&str> = Vec::new();
        if d.c < p.min_contrast * cm {
            why.push("contrast");
        }
        if d.bg > bm + 6.0 * bs {
            why.push("edge");
        }
        if d.xres < 1.2 && d.dx < 0.015 * d.dy {
            why.push("stripe");
        }
        if d.length < min_len {
            why.push("short");
        }
        if d.w > p.max_width * wm {
            why.push("blurry");
        }
        if d.border {
            why.push("border");
        }
        if d.dx > d.dy {
            why.push("horizontal");
        }
        d.reject = why.join(",");
    }
    // Stable order: top to bottom, left to right
    out.sort_by(|a, b| {
        a.path[0][0]
            .total_cmp(&b.path[0][0])
            .then(a.path[0][1].total_cmp(&b.path[0][1]))
    });
    out
}

/// Where the hypocotyl ends and the root begins [index into `path`, apex
/// first], from the width along the stem below its middle: the seed coat
/// [a short stretch much wider than the stem] or, without one, the point
/// below which the line is clearly thinner [the root]. None when neither is
/// clear [e.g. no root visible].
pub fn junction(path: &[[f64; 2]], width: &[f64], ext: usize, ppm: f64) -> Option<usize> {
    let p = &path[ext..];
    let w = &width[ext..];
    let n = p.len();
    if n < 10 {
        return None;
    }
    let mut s = vec![0.0];
    for q in p.windows(2) {
        s.push(
            s.last().unwrap() + ((q[1][0] - q[0][0]).powi(2) + (q[1][1] - q[0][1]).powi(2)).sqrt(),
        );
    }
    let len = s[n - 1];
    if len < 3.0 * ppm {
        return None;
    }
    let at = |f: f64| s.partition_point(|&v| v < f * len).min(n - 1);
    let (i20, i40, i60) = (at(0.2), at(0.4), at(0.6));
    // Stem width: the middle of the line [below the hook, above the root]
    let stem = nanmedian(&w[i20..i60.max(i20 + 1)]);
    if !(stem > 0.0) {
        return None;
    }
    let ws = gauss1d(w, 2.0, true);
    // Seed coat: the first stretch below the middle at least 1.6 x the stem
    // width; its widest point
    if let Some(a) = (i40..n).find(|&i| ws[i] > 1.6 * stem) {
        let mut b = a;
        while b + 1 < n && ws[b + 1] > 1.6 * stem {
            b += 1;
        }
        let k = (a..=b).max_by(|&x, &y| ws[x].total_cmp(&ws[y])).unwrap();
        return Some(ext + k);
    }
    // Root: the split below the middle that best divides the line into a
    // wider and a thinner part, the thinner at least 1 mm long and under
    // 0.75 x the stem width
    let min_root = ppm;
    let end = s.partition_point(|&v| v < len - min_root);
    if end <= i40 {
        return None;
    }
    let mut cs = vec![0.0];
    for v in &ws[i20..] {
        cs.push(cs.last().unwrap() + v);
    }
    let tot = cs[cs.len() - 1];
    let m = (n - i20) as f64;
    let mean = tot / m;
    let mut best = (0.0, None);
    for k in i40..end {
        let n1 = (k - i20) as f64;
        let n2 = m - n1;
        let m1 = cs[k - i20] / n1;
        let m2 = (tot - cs[k - i20]) / n2;
        let gain = n1 * (m1 - mean).powi(2) + n2 * (m2 - mean).powi(2);
        if m2 < m1 && gain > best.0 {
            best = (gain, Some(k));
        }
    }
    let k = best.1?;
    let below = nanmedian(&w[k..]);
    (below < 0.75 * stem).then_some(ext + k)
}

/// Features of a refined path.
fn measure(path: Vec<[f64; 2]>, ext: usize, width: Vec<f64>, contrast: Vec<f64>) -> Detection {
    let n = path.len();
    // Straightness: spread of col around a line fitted as col = a row + b
    let (sy, sx) = path
        .iter()
        .fold((0.0, 0.0), |s, q| (s.0 + q[0], s.1 + q[1]));
    let (my, mx) = (sy / n as f64, sx / n as f64);
    let (mut syy, mut syx) = (0.0, 0.0);
    for q in &path {
        syy += (q[0] - my).powi(2);
        syx += (q[0] - my) * (q[1] - mx);
    }
    let a = if syy > 0.0 { syx / syy } else { 0.0 };
    let res: Vec<f64> = path.iter().map(|q| q[1] - (mx + a * (q[0] - my))).collect();
    let rm = res.iter().sum::<f64>() / n as f64;
    let xres = (res.iter().map(|v| (v - rm).powi(2)).sum::<f64>() / n as f64).sqrt();
    let c = nanmedian(&contrast);
    let w = nanmedian(&width[width.len() / 10..]);
    Detection {
        length: arc_len(&path),
        dy: path[n - 1][0] - path[0][0],
        dx: (path[n - 1][1] - path[0][1]).abs(),
        path,
        ext,
        width,
        contrast,
        c,
        w,
        xres,
        bg: f64::NAN,
        border: false,
        junction: None,
        reject: String::new(),
    }
}

#[cfg(test)]
mod junction_tests {
    use super::*;

    /// A straight vertical line, apex first, a point per pixel
    fn line(n: usize) -> Vec<[f64; 2]> {
        (0..n).map(|i| [i as f64, 100.0]).collect()
    }

    #[test]
    fn finds_the_seed_coat() {
        // 12 mm at 30 px / mm, stem 8 px wide, seed coat 20 px wide at 300
        let p = line(360);
        let w: Vec<f64> = (0..360)
            .map(|i| {
                if (292..308).contains(&i) {
                    20.0
                } else if i > 308 {
                    5.0
                } else {
                    8.0
                }
            })
            .collect();
        let j = junction(&p, &w, 0, 30.0).unwrap();
        assert!((292..308).contains(&j), "junction {j}");
    }

    #[test]
    fn finds_where_the_root_gets_thinner() {
        let p = line(360);
        let w: Vec<f64> = (0..360).map(|i| if i < 280 { 8.0 } else { 5.0 }).collect();
        let j = junction(&p, &w, 0, 30.0).unwrap();
        assert!((275..=285).contains(&j), "junction {j}");
    }

    #[test]
    fn no_root_no_junction() {
        let p = line(360);
        let w = vec![8.0; 360];
        assert_eq!(junction(&p, &w, 0, 30.0), None);
    }
}
