//! Growth along the hypocotyl from the patterns on it [KymoRod-like].
//!
//! For each seedling and frame, the brightness along the midline [apex
//! first, a value per pixel, averaged over the middle 7 pixels across] is a
//! profile. Fine marks on the stem move away from the apex as the part
//! between them and the apex grows. Between frames `window` frames apart,
//! the shift of each stretch of the profile [normalised cross-correlation
//! of +-20 pixels, sub-pixel peak] is the distance it moved: divided by the
//! time, the velocity away from the apex at that distance. The shift is
//! searched from -14 pixels up to 1.5 x how much the seedling typically
//! grows between the two frames [at least 14, at most 80 pixels], so fast
//! growers are matched as well as slow ones. REGR is how fast
//! that velocity rises with distance [dv/ds, in % per hour]. A wrong apex
//! shifts the whole profile, so it changes the velocity everywhere by the
//! same amount but not the REGR.

use super::filters::{gauss1d, nanmedian, Gray};

/// Half-length of the matched stretch, largest shift, and spacing of the
/// distances [pixels]
const HALF: usize = 20;
const SEARCH: i64 = 14;
const STEP: usize = 4;
/// Largest shift searched for fast-growing seedlings [pixels]
const MAX_REACH: i64 = 80;
/// Beyond the growth zone the velocity may spread by this fraction of
/// itself [or the fixed limit, whichever is larger]
const STEADY: f64 = 0.15;
/// About how much a seedling should grow between the compared frames
/// [pixels]: fast growers are compared over fewer frames
const TARGET: f64 = 12.0;
/// A match counts when its correlation is above this
const MIN_CC: f64 = 0.5;

/// Brightness along a midline [apex first]: resampled every pixel, the
/// mean of 7 samples across.
pub fn profile(g: &Gray, path: &[[f64; 2]]) -> Vec<f64> {
    let p = resample(path, 1.0);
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
            let nv = [-d[1] / l, d[0] / l];
            (-3..=3)
                .map(|o| g.bilinear(p[i][0] + o as f64 * nv[0], p[i][1] + o as f64 * nv[1]))
                .sum::<f64>()
                / 7.0
        })
        .collect()
}

/// Points every `step` along a path, from its first point.
pub fn resample(p: &[[f64; 2]], step: f64) -> Vec<[f64; 2]> {
    if p.len() < 2 {
        return p.to_vec();
    }
    let mut s = vec![0.0];
    for w in p.windows(2) {
        s.push(
            s.last().unwrap() + ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt(),
        );
    }
    let total = *s.last().unwrap();
    let mut out = Vec::new();
    let mut j = 0;
    let mut t = 0.0;
    while t < total {
        while j + 2 < s.len() && s[j + 1] < t {
            j += 1;
        }
        let seg = s[j + 1] - s[j];
        let f = if seg > 0.0 {
            ((t - s[j]) / seg).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push([
            p[j][0] + f * (p[j + 1][0] - p[j][0]),
            p[j][1] + f * (p[j + 1][1] - p[j][1]),
        ]);
        t += step;
    }
    out
}

/// Profile minus its slow trend [only the fine marks are kept].
fn highpass(p: &[f64]) -> Vec<f64> {
    let s = gauss1d(p, 12.0, false);
    p.iter().zip(s).map(|(a, b)| a - b).collect()
}

fn standardise(v: &[f64]) -> Vec<f64> {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n).sqrt();
    v.iter().map(|x| (x - m) / (sd + 1e-9)).collect()
}

/// Shift of `b` against `a` around position `s`: b(s + d) matches a(s).
fn shift(a: &[f64], b: &[f64], s: usize, reach: i64) -> f64 {
    let (si, h) = (s as i64, HALF as i64);
    // Shifts from -SEARCH to +reach; all of them must fit in b [near its
    // end a cut-short search would find a smaller, wrong shift]
    let hi = reach;
    if si - h < 0 || si + h + hi >= b.len() as i64 || si + h >= a.len() as i64 {
        return f64::NAN;
    }
    let w = standardise(&a[s - HALF..=s + HALF]);
    let cc: Vec<f64> = (-SEARCH..=hi)
        .map(|d| {
            let st = si + d - h;
            if st < 0 {
                return -1.0;
            }
            let u = standardise(&b[st as usize..=(st + 2 * h) as usize]);
            w.iter().zip(&u).map(|(x, y)| x * y).sum::<f64>() / w.len() as f64
        })
        .collect();
    let mut i = 0;
    for k in 0..cc.len() {
        if cc[k] > cc[i] {
            i = k;
        }
    }
    if i == 0 || i == cc.len() - 1 || cc[i] <= MIN_CC {
        return f64::NAN;
    }
    let den = cc[i - 1] - 2.0 * cc[i] + cc[i + 1];
    let sub = if den < 0.0 {
        0.5 * (cc[i - 1] - cc[i + 1]) / den
    } else {
        0.0
    };
    i as f64 - SEARCH as f64 + sub
}

/// Velocity and REGR of one seedling.
#[derive(Clone, Debug, Default)]
pub struct SeedlingGrowth {
    /// Velocity [pixels per hour] for each window [row] and distance
    /// [column]; NaN: no match
    pub v: Vec<Vec<f64>>,
    /// Median over the windows: velocity [mm / h] and REGR [% / h] at each
    /// distance; None when too few matches
    pub velocity: Option<Vec<f64>>,
    pub regr: Option<Vec<f64>>,
    /// REGR [% / h] per window [rows] and distance; NaN rows where too few
    pub regr_t: Vec<Vec<f64>>,
    /// Why it is left out of the averages ["" = fine]
    pub flag: String,
    /// Frames between the two compared [shorter than the setting for fast
    /// growers]
    pub window: usize,
}

/// Distances from the apex [pixels] the velocity is measured at.
pub fn distances(max_px: f64) -> Vec<f64> {
    let mut s = Vec::new();
    let mut d = HALF;
    while (d as f64) < max_px {
        s.push(d as f64);
        d += STEP;
    }
    s
}

/// Velocity, smoothed, in mm / h, and REGR in % / h, from velocities in
/// pixels per hour; None when under 70 % of the values are there.
fn regr_of(v: &[f64], s: &[f64], ppm: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let n = v.len();
    let ok: Vec<usize> = (0..n).filter(|&i| v[i].is_finite()).collect();
    if n < 2 || (ok.len() as f64) < 0.7 * n as f64 {
        return None;
    }
    // Fill the gaps linearly [ends: nearest value]
    let vi: Vec<f64> = (0..n)
        .map(|i| {
            let k = ok.partition_point(|&j| j < i);
            if k < ok.len() && ok[k] == i {
                v[i]
            } else if k == 0 {
                v[ok[0]]
            } else if k == ok.len() {
                v[ok[ok.len() - 1]]
            } else {
                let (a, b) = (ok[k - 1], ok[k]);
                v[a] + (v[b] - v[a]) * (i - a) as f64 / (b - a) as f64
            }
        })
        .collect();
    let vs = gauss1d(&vi, 2.0, true);
    let g: Vec<f64> = (0..n)
        .map(|i| {
            let (a, b) = if i == 0 {
                (0, 1)
            } else if i == n - 1 {
                (n - 2, n - 1)
            } else {
                (i - 1, i + 1)
            };
            (vs[b] - vs[a]) / (s[b] - s[a]) * 100.0
        })
        .collect();
    Some((vs.iter().map(|x| x / ppm).collect(), g))
}

/// Growth of one seedling from its profiles [one per frame, None where it
/// was not found].
pub fn growth(
    profiles: &[Option<Vec<f64>>],
    s: &[f64],
    window: usize,
    hours_per_frame: f64,
    ppm: f64,
) -> SeedlingGrowth {
    let nf = profiles.len();
    // How much the stem grows between frames `w` apart [pixels; median and
    // upper quartile over the pairs of frames]
    let gains = |w: usize| {
        let mut x: Vec<f64> = (0..nf.saturating_sub(w))
            .filter_map(|t| match (&profiles[t], &profiles[t + w]) {
                (Some(a), Some(b)) => Some(b.len() as f64 - a.len() as f64),
                _ => None,
            })
            .collect();
        x.sort_by(|a, b| a.total_cmp(b));
        let q = |f: f64| {
            x.get((x.len() as f64 * f) as usize)
                .copied()
                .unwrap_or(0.0)
                .max(0.0)
        };
        (q(0.5), q(0.75))
    };
    // Fast growers stretch their marks too much over a long window to match
    // them: compare frames closer together, so they grow about TARGET pixels
    // [at most `window` frames apart]
    let per_frame = gains(window).0 / window as f64;
    let w = if per_frame > 0.0 {
        ((TARGET / per_frame).floor() as usize).clamp(1, window)
    } else {
        window
    };
    let dt_h = w as f64 * hours_per_frame;
    // Marks near the base move away from the apex by about as much as the
    // hypocotyl grows between the two frames: search that far [and more]
    let reach = ((1.5 * gains(w).1).ceil() as i64 + 6).clamp(SEARCH, MAX_REACH);
    let mut v = Vec::new();
    for t in 0..nf.saturating_sub(w) {
        let row = match (&profiles[t], &profiles[t + w]) {
            (Some(a), Some(b)) => {
                let (a, b) = (highpass(a), highpass(b));
                s.iter()
                    .map(|&d| shift(&a, &b, d as usize, reach) / dt_h)
                    .collect()
            }
            _ => vec![f64::NAN; s.len()],
        };
        v.push(row);
    }
    let mut g = SeedlingGrowth {
        window: w,
        ..Default::default()
    };
    let present: Vec<&Vec<f64>> = v
        .iter()
        .filter(|r| r.iter().any(|x| x.is_finite()))
        .collect();
    if present.len() < 5 {
        g.flag = "too few frames".into();
        g.v = v;
        return g;
    }
    // Distances this seedling has: those its stem reaches in nearly all
    // frames [shorter stems, e.g. cut at the root, have fewer]. Distances
    // only the late, longer stems reach would be measured only late, when
    // growth may have slowed: their median over time would be too low
    let mut lens: Vec<f64> = profiles.iter().flatten().map(|p| p.len() as f64).collect();
    lens.sort_by(f64::total_cmp);
    let reach_px = lens[lens.len() / 5] - (HALF as i64 + reach) as f64;
    let m = s.partition_point(|&d| d < reach_px);
    if m < 5 {
        g.flag = "too short".into();
        g.v = v;
        return g;
    }
    let total = present.len() * m;
    let valid = present
        .iter()
        .flat_map(|r| r[..m].iter())
        .filter(|x| x.is_finite())
        .count();
    let med: Vec<f64> = (0..m)
        .map(|j| nanmedian(&v.iter().map(|r| r[j]).collect::<Vec<_>>()))
        .collect();
    // Quality: matches found, and a steady, positive velocity beyond the
    // growth zone [second half of the distances]
    let tail = &med[m / 2..];
    let tail_ok: Vec<f64> = tail.iter().copied().filter(|x| x.is_finite()).collect();
    let tm = nanmedian(tail);
    let tsd = if tail_ok.is_empty() {
        f64::NAN
    } else {
        let mu = tail_ok.iter().sum::<f64>() / tail_ok.len() as f64;
        (tail_ok.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / tail_ok.len() as f64).sqrt()
    };
    // The prototype's thresholds were 0.1 and 0.35 pixels / h at 30 pixels / mm
    // [0.0033 and 0.0117 mm / h]; scaled here to pixels / h at this scale.
    // Fast growers may wobble more: the spread may also be up to STEADY x
    // their velocity
    let (min_v, max_sd) = (0.1 / 30.0 * ppm, (0.35 / 30.0 * ppm).max(STEADY * tm));
    let mut why = Vec::new();
    if (valid as f64) <= 0.85 * total as f64 {
        why.push("few matches");
    }
    if !(tm > min_v) {
        why.push("no growth");
    }
    if !(tsd < max_sd) {
        why.push("unsteady");
    }
    g.flag = why.join("; ");
    let pad = |x: Vec<f64>| {
        let mut x = x;
        x.resize(s.len(), f64::NAN);
        x
    };
    if let Some((vel, r)) = regr_of(&med, &s[..m], ppm) {
        g.velocity = Some(pad(vel));
        g.regr = Some(pad(r));
    } else if g.flag.is_empty() {
        g.flag = "few matches".into();
    }
    // REGR over time on the common windows [`window` frames]: the mean of
    // this seedling's shorter windows inside each
    let sub: Vec<Vec<f64>> = v
        .iter()
        .map(|row| regr_of(&row[..m], &s[..m], ppm).map_or(vec![f64::NAN; s.len()], |x| pad(x.1)))
        .collect();
    g.regr_t = (0..nf.saturating_sub(window))
        .map(|t0| {
            (0..s.len())
                .map(|j| {
                    let x: Vec<f64> = (t0..=t0 + window - w)
                        .filter_map(|t| sub.get(t).map(|r| r[j]))
                        .filter(|x| x.is_finite())
                        .collect();
                    if x.is_empty() {
                        f64::NAN
                    } else {
                        x.iter().sum::<f64>() / x.len() as f64
                    }
                })
                .collect()
        })
        .collect();
    g.v = v;
    g
}

/// Mean and standard error over rows [NaN ignored]; also the count.
pub fn mean_sem(rows: &[&[f64]]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = rows.first().map_or(0, |r| r.len());
    let mut mean = vec![f64::NAN; m];
    let mut sem = vec![f64::NAN; m];
    let mut cnt = vec![0.0; m];
    for j in 0..m {
        let x: Vec<f64> = rows
            .iter()
            .map(|r| r[j])
            .filter(|v| v.is_finite())
            .collect();
        let n = x.len() as f64;
        cnt[j] = n;
        if n > 0.0 {
            let mu = x.iter().sum::<f64>() / n;
            mean[j] = mu;
            sem[j] = if n > 1.0 {
                (x.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt()
            } else {
                0.0
            };
        }
    }
    (mean, sem, cnt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_a_known_shift() {
        // Random-ish marks, moved by 3.4 pixels further from the apex
        let f = |x: f64| (x * 0.9).sin() + 0.6 * (x * 0.37 + 1.0).sin() + 0.4 * (x * 1.7).cos();
        let a: Vec<f64> = (0..300).map(|i| f(i as f64)).collect();
        let b: Vec<f64> = (0..300).map(|i| f(i as f64 - 3.4)).collect();
        let d = shift(&highpass(&a), &highpass(&b), 100, SEARCH);
        assert!((d - 3.4).abs() < 0.2, "shift {d}");
    }

    #[test]
    fn finds_a_large_shift_with_more_reach() {
        // A fast grower: the marks moved 31.3 pixels
        let f = |x: f64| (x * 0.9).sin() + 0.6 * (x * 0.37 + 1.0).sin() + 0.4 * (x * 1.7).cos();
        let a: Vec<f64> = (0..300).map(|i| f(i as f64)).collect();
        let b: Vec<f64> = (0..300).map(|i| f(i as f64 - 31.3)).collect();
        let (a, b) = (highpass(&a), highpass(&b));
        // Out of the default reach: no match [NaN] or a wrong one
        let near = (shift(&a, &b, 100, SEARCH) - 31.3).abs() < 1.0;
        assert!(!near);
        let d = shift(&a, &b, 100, 50);
        assert!((d - 31.3).abs() < 0.3, "shift {d}");
    }

    #[test]
    fn regr_of_a_ramp() {
        // v rises 1 px/h over 100 px [0.01 / h = 1 % / h], then stays
        let s = distances(300.0);
        let v: Vec<f64> = s.iter().map(|&d| (d.min(120.0) - 20.0) * 0.01).collect();
        let (_, r) = regr_of(&v, &s, 30.0).unwrap();
        let mid = s.iter().position(|&d| d >= 70.0).unwrap();
        assert!((r[mid] - 1.0).abs() < 0.05, "regr {}", r[mid]);
        assert!(r[r.len() - 1].abs() < 0.05);
        let p = resample(&[[0.0, 0.0], [10.0, 0.0]], 1.0);
        assert_eq!(p.len(), 10);
    }
}
