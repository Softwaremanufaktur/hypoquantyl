//! Following each hypocotyl through the frames, and numbering them.
//!
//! Frame by frame, kept detections are matched to the tracks so far by the
//! Hungarian method; the cost of a pair is the median distance between the
//! two midlines [upper 70 %, both ways]. Pairs further apart than
//! `max_shift_px` start new tracks. Tracks found in fewer than
//! `min_frames` of the frames are dropped. The rest are numbered in rows
//! from the top, left to right in each row, so the same images and
//! settings always give the same numbers.

use super::detect::{arc_len, Detection};
use super::filters::nanmedian;

/// One seedling through the frames: its detection in each frame [None
/// where it was not found].
#[derive(Clone, Debug)]
pub struct Track {
    pub number: usize,
    pub frames: Vec<Option<Detection>>,
}

/// End every midline of a seedling where its hypocotyl meets the root.
/// The seed coat stays where it is on the agar, so the junction is the
/// median of where it was seen; each frame's midline is cut at its point
/// nearest to that [or at the frame's own junction when the line has moved
/// away from it]. Seedlings whose junction was seen in too few frames keep
/// their whole lines.
pub fn cut_at_junctions(tracks: &mut [Track], ppm: f64) {
    for t in tracks {
        let seen: Vec<[f64; 2]> = t
            .frames
            .iter()
            .flatten()
            .filter_map(|d| d.junction.map(|j| d.path[j]))
            .collect();
        if seen.len() < 3.max(t.found() / 4) {
            for d in t.frames.iter_mut().flatten() {
                d.junction = None;
            }
            continue;
        }
        let med = [
            nanmedian(&seen.iter().map(|q| q[0]).collect::<Vec<_>>()),
            nanmedian(&seen.iter().map(|q| q[1]).collect::<Vec<_>>()),
        ];
        for d in t.frames.iter_mut().flatten() {
            let n = d.path.len();
            let from = d.ext + (n - d.ext) / 3;
            let near = (from..n)
                .map(|i| (i, (d.path[i][0] - med[0]).hypot(d.path[i][1] - med[1])))
                .min_by(|a, b| a.1.total_cmp(&b.1));
            let k = match near {
                Some((i, dist)) if dist <= ppm => Some(i),
                _ => d.junction,
            };
            d.junction = k;
            if let Some(k) = k {
                if k + 1 >= d.ext + 10 && k + 1 < n {
                    d.path.truncate(k + 1);
                    d.width.truncate(k + 1);
                    d.contrast.truncate(k + 1);
                    d.length = arc_len(&d.path);
                }
            }
        }
    }
}

impl Track {
    pub fn found(&self) -> usize {
        self.frames.iter().filter(|f| f.is_some()).count()
    }

    fn last(&self) -> &Detection {
        self.frames.iter().rev().flatten().next().unwrap()
    }

    /// Median apex position over the frames [row, col].
    pub fn apex(&self) -> [f64; 2] {
        let r: Vec<f64> = self.frames.iter().flatten().map(|d| d.path[0][0]).collect();
        let c: Vec<f64> = self.frames.iter().flatten().map(|d| d.path[0][1]).collect();
        [super::filters::nanmedian(&r), super::filters::nanmedian(&c)]
    }
}

/// Median of the distances from the first 70 % of `q` to the nearest
/// point of `p` [points every pixel or so: a plain search is fast enough].
fn one_way(p: &[[f64; 2]], q: &[[f64; 2]]) -> f64 {
    let k = ((0.7 * q.len() as f64) as usize).max(5).min(q.len());
    let d: Vec<f64> = q[..k]
        .iter()
        .map(|a| {
            p.iter()
                .map(|b| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))
                .fold(f64::INFINITY, f64::min)
                .sqrt()
        })
        .collect();
    super::filters::nanmedian(&d)
}

pub fn path_distance(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    0.5 * (one_way(a, b) + one_way(b, a))
}

/// Minimum-cost assignment of rows to columns [Hungarian method, rows <=
/// columns after padding]; returns the column of each row.
pub fn hungarian(cost: &[Vec<f64>]) -> Vec<usize> {
    let n = cost.len();
    if n == 0 {
        return Vec::new();
    }
    let m = cost[0].len();
    let sz = n.max(m);
    // padded rows and columns cost the same, so they change nothing
    let c = |i: usize, j: usize| if i < n && j < m { cost[i][j] } else { 1e6 };
    // Potentials method [e-maxx], 1-based
    let inf = f64::INFINITY;
    let mut u = vec![0.0; sz + 1];
    let mut v = vec![0.0; sz + 1];
    let mut p = vec![0usize; sz + 1];
    let mut way = vec![0usize; sz + 1];
    for i in 1..=sz {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![inf; sz + 1];
        let mut used = vec![false; sz + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0;
            for j in 1..=sz {
                if !used[j] {
                    let cur = c(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=sz {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut out = vec![usize::MAX; n];
    for j in 1..=sz {
        if p[j] >= 1 && p[j] <= n {
            out[p[j] - 1] = j - 1;
        }
    }
    out
}

/// Link the kept detections of all frames into numbered tracks.
pub fn track(frames: Vec<Vec<Detection>>, max_shift: f64, min_frames: f64) -> Vec<Track> {
    let nf = frames.len();
    let mut tracks: Vec<Track> = Vec::new();
    for (f, dets) in frames.into_iter().enumerate() {
        let dets: Vec<Detection> = dets.into_iter().filter(|d| d.reject.is_empty()).collect();
        let mut used = vec![false; dets.len()];
        if !tracks.is_empty() && !dets.is_empty() {
            let cost: Vec<Vec<f64>> = tracks
                .iter()
                .map(|t| {
                    let a = &t.last().path;
                    dets.iter()
                        .map(|d| {
                            if (a[0][1] - d.path[0][1]).abs() > 150.0
                                || (a[0][0] - d.path[0][0]).abs() > 200.0
                            {
                                1e3
                            } else {
                                path_distance(a, &d.path)
                            }
                        })
                        .collect()
                })
                .collect();
            let asg = hungarian(&cost);
            for (i, &j) in asg.iter().enumerate() {
                if j < dets.len() && cost[i][j] < max_shift {
                    tracks[i].frames[f] = Some(dets[j].clone());
                    used[j] = true;
                }
            }
        }
        for (j, d) in dets.into_iter().enumerate() {
            if !used[j] {
                let mut fr = vec![None; nf];
                fr[f] = Some(d);
                tracks.push(Track {
                    number: 0,
                    frames: fr,
                });
            }
        }
    }
    let need = (min_frames * nf as f64).ceil().max(1.0) as usize;
    tracks.retain(|t| t.found() >= need);
    number(&mut tracks);
    tracks
}

/// Number the tracks in rows from the top, left to right in each row. A
/// new row starts where the apex height jumps by more than half the median
/// midline length.
fn number(tracks: &mut Vec<Track>) {
    if tracks.is_empty() {
        return;
    }
    let lens: Vec<f64> = tracks
        .iter()
        .flat_map(|t| t.frames.iter().flatten().map(|d| d.length))
        .collect();
    let gap = 0.5 * super::filters::nanmedian(&lens);
    let mut keyed: Vec<([f64; 2], Track)> = tracks.drain(..).map(|t| (t.apex(), t)).collect();
    keyed.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    let mut row = 0usize;
    let mut rows = Vec::with_capacity(keyed.len());
    for i in 0..keyed.len() {
        if i > 0 && keyed[i].0[0] - keyed[i - 1].0[0] > gap {
            row += 1;
        }
        rows.push(row);
    }
    let mut all: Vec<(usize, f64, Track)> = keyed
        .into_iter()
        .zip(rows)
        .map(|((a, t), r)| (r, a[1], t))
        .collect();
    all.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    for (k, (_, _, mut t)) in all.into_iter().enumerate() {
        t.number = k + 1;
        tracks.push(t);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hungarian_small() {
        let c = vec![
            vec![4.0, 1.0, 3.0],
            vec![2.0, 0.0, 5.0],
            vec![3.0, 2.0, 2.0],
        ];
        assert_eq!(hungarian(&c), vec![1, 0, 2]);
        // more columns than rows
        let c = vec![vec![5.0, 1.0, 9.0]];
        assert_eq!(hungarian(&c), vec![1]);
        // more rows than columns: one row unassigned
        let c = vec![vec![1.0], vec![0.5]];
        let a = hungarian(&c);
        assert_eq!(a[1], 0);
        assert!(a[0] >= 1);
    }
}
