//! Binary image operations from the Image Processing Toolbox, as the
//! segmentation uses them: `strel('disk', r)`, `imfilter` and `imdilate` on
//! masks, `bwboundaries`, `graythresh` and `imfill(..., 'holes')`.
//!
//! Masks are `Mat`s holding 0 and 1, column-major like MATLAB.

use crate::matrix::Mat;

/// `strel('disk', r)` neighborhood [default N = 4]. For r >= 3 MATLAB
/// approximates the disk by dilating 4 periodic lines together and adding
/// horizontal and vertical lines to reach the radius, which gives an
/// octagon. Returned as offsets (row, col) from the centre.
pub fn strel_disk(r: usize) -> Vec<(isize, isize)> {
    let r = r as isize;
    if r < 3 {
        let mut out = Vec::new();
        for c in -r..=r {
            for rr in -r..=r {
                if rr * rr + c * c <= r * r {
                    out.push((rr, c));
                }
            }
        }
        return out;
    }
    // Periodic lines [row , col offsets], as MakeDiskStrel for n = 4
    let v: [(isize, isize); 4] = [(1, 0), (1, 1), (0, 1), (-1, 1)];
    let n = 4.0f64;
    let theta = std::f64::consts::PI / (2.0 * n);
    let k = 2.0 * r as f64 / (1.0 / theta.tan() + 1.0 / theta.sin());
    let mut set: Vec<(isize, isize)> = vec![(0, 0)];
    let add_line = |set: &mut Vec<(isize, isize)>, step: (isize, isize), p: isize| {
        let mut next = Vec::new();
        for &(a, b) in set.iter() {
            for q in -p..=p {
                let o = (a + q * step.0, b + q * step.1);
                if !next.contains(&o) {
                    next.push(o);
                }
            }
        }
        *set = next;
    };
    for &s in &v {
        let norm = ((s.0 * s.0 + s.1 * s.1) as f64).sqrt();
        let rp = (k / norm).floor() as isize;
        add_line(&mut set, s, rp);
    }
    let max_r = set.iter().map(|o| o.0).max().unwrap_or(0);
    let len = 2 * (r - max_r - 1) + 1;
    if len >= 3 {
        let p = (len - 1) / 2;
        add_line(&mut set, (0, 1), p);
        add_line(&mut set, (1, 0), p);
    }
    set.sort_by_key(|o| (o.1, o.0));
    set
}

/// `imfilter(bw, k)` on a logical mask: correlation with zero padding, then
/// rounded back to logical [values >= 0.5 become true].
pub fn imfilter_logical(bw: &Mat, k: &Mat) -> Mat {
    let (cr, cc) = (((k.rows - 1) / 2) as isize, ((k.cols - 1) / 2) as isize);
    let (rows, cols) = (bw.rows as isize, bw.cols as isize);
    Mat::from_fn(bw.rows, bw.cols, |r, c| {
        let mut s = 0.0;
        for kc in 0..k.cols {
            let c2 = c as isize + kc as isize - cc;
            if c2 < 0 || c2 >= cols {
                continue;
            }
            for kr in 0..k.rows {
                let r2 = r as isize + kr as isize - cr;
                if r2 < 0 || r2 >= rows {
                    continue;
                }
                s += k.get(kr, kc) * bw.get(r2 as usize, c2 as usize);
            }
        }
        if s >= 0.5 {
            1.0
        } else {
            0.0
        }
    })
}

/// `imdilate(bw, se)` for a symmetric neighborhood given as offsets.
pub fn imdilate(bw: &Mat, se: &[(isize, isize)]) -> Mat {
    let mut out = Mat::zeros(bw.rows, bw.cols);
    let (rows, cols) = (bw.rows as isize, bw.cols as isize);
    for c in 0..bw.cols {
        for r in 0..bw.rows {
            if bw.get(r, c) == 0.0 {
                continue;
            }
            for &(dr, dc) in se {
                let (r2, c2) = (r as isize + dr, c as isize + dc);
                if r2 >= 0 && r2 < rows && c2 >= 0 && c2 < cols {
                    out.set(r2 as usize, c2 as usize, 1.0);
                }
            }
        }
    }
    out
}

/// Labels of 8-connected objects [0 = background], numbered in column-major
/// order of their first pixel, as `bwlabel`.
pub fn bwlabel8(bw: &Mat) -> (Vec<usize>, usize) {
    let (rows, cols) = (bw.rows, bw.cols);
    let mut lab = vec![0usize; rows * cols];
    let mut n = 0;
    let mut stack = Vec::new();
    for start in 0..rows * cols {
        if bw.data[start] == 0.0 || lab[start] != 0 {
            continue;
        }
        n += 1;
        lab[start] = n;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (r, c) = ((i % rows) as isize, (i / rows) as isize);
            for dc in -1..=1 {
                for dr in -1..=1 {
                    let (r2, c2) = (r + dr, c + dc);
                    if r2 < 0 || c2 < 0 || r2 >= rows as isize || c2 >= cols as isize {
                        continue;
                    }
                    let j = c2 as usize * rows + r2 as usize;
                    if bw.data[j] != 0.0 && lab[j] == 0 {
                        lab[j] = n;
                        stack.push(j);
                    }
                }
            }
        }
    }
    (lab, n)
}

/// Clockwise directions [on screen, rows going down] as (row, col), from east.
const DIRS: [(isize, isize); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

/// `bwboundaries(bw, 'noholes')` with 8-connectivity: the outer boundary of
/// every object as (row, col) pixels, 1-based, starting at the object's first
/// pixel in column-major order, going clockwise and ending where it started.
pub fn bwboundaries(bw: &Mat) -> Vec<Vec<[f64; 2]>> {
    let (lab, n) = bwlabel8(bw);
    let rows = bw.rows as isize;
    let cols = bw.cols as isize;
    let fg = |r: isize, c: isize, l: usize| {
        r >= 0 && c >= 0 && r < rows && c < cols && lab[(c * rows + r) as usize] == l
    };
    let mut out = Vec::with_capacity(n);
    for l in 1..=n {
        let s = lab.iter().position(|&v| v == l).unwrap();
        let start = ((s as isize) % rows, (s as isize) / rows);
        out.push(trace(start, |r, c| fg(r, c, l)));
    }
    out
}

/// Moore-neighbor tracing from a start pixel whose west neighbor is
/// background, stopping when the walk would repeat its first step.
fn trace(start: (isize, isize), fg: impl Fn(isize, isize) -> bool) -> Vec<[f64; 2]> {
    let px = |p: (isize, isize)| [(p.0 + 1) as f64, (p.1 + 1) as f64];
    let mut b = vec![px(start)];
    // Search starts just after the backtrack direction [west]
    let next = |cur: (isize, isize), from: usize| -> Option<(usize, (isize, isize))> {
        for k in 1..=8 {
            let d = (from + k) % 8;
            let q = (cur.0 + DIRS[d].0, cur.1 + DIRS[d].1);
            if fg(q.0, q.1) {
                return Some((d, q));
            }
        }
        None
    };
    let Some((d0, p1)) = next(start, 4) else {
        b.push(px(start));
        return b;
    };
    // After a step in direction d the background pixel checked just before
    // it lies at d + 6 [axis step] or d + 5 [diagonal step] from the new
    // pixel; the clockwise search continues after it
    let from_dir = |d: usize| if d % 2 == 0 { (d + 6) % 8 } else { (d + 5) % 8 };
    let mut cur = p1;
    let mut from = from_dir(d0);
    b.push(px(cur));
    loop {
        let Some((d, q)) = next(cur, from) else {
            break;
        };
        if cur == start && q == p1 {
            break;
        }
        cur = q;
        b.push(px(cur));
        from = from_dir(d);
    }
    b
}

/// `graythresh` [Otsu's method on a 256-bin histogram] for values in [0 , 1].
pub fn graythresh(v: &[f64]) -> f64 {
    let mut h = [0f64; 256];
    let mut n = 0.0;
    for &x in v {
        if x.is_nan() {
            continue;
        }
        let b = (x.clamp(0.0, 1.0) * 255.0).round() as usize;
        h[b] += 1.0;
        n += 1.0;
    }
    if n == 0.0 {
        return 0.0;
    }
    let p: Vec<f64> = h.iter().map(|c| c / n).collect();
    let mut omega = vec![0.0; 256];
    let mut mu = vec![0.0; 256];
    let (mut o, mut m) = (0.0, 0.0);
    for i in 0..256 {
        o += p[i];
        m += p[i] * (i + 1) as f64;
        omega[i] = o;
        mu[i] = m;
    }
    let mu_t = mu[255];
    let mut best = f64::NEG_INFINITY;
    let mut idx = Vec::new();
    for i in 0..256 {
        let den = omega[i] * (1.0 - omega[i]);
        let s = if den > 0.0 {
            (mu_t * omega[i] - mu[i]).powi(2) / den
        } else {
            f64::NAN
        };
        if s.is_nan() {
            continue;
        }
        if s > best {
            best = s;
            idx.clear();
            idx.push(i);
        } else if s == best {
            idx.push(i);
        }
    }
    if idx.is_empty() {
        return 0.0;
    }
    let mean = idx.iter().map(|&i| i as f64).sum::<f64>() / idx.len() as f64;
    mean / 255.0
}

/// `imfill(bw, 'holes')`: background regions not connected to the border
/// [4-connected background] become foreground.
pub fn imfill_holes(bw: &Mat) -> Mat {
    let (rows, cols) = (bw.rows, bw.cols);
    let mut outside = vec![false; rows * cols];
    let mut stack = Vec::new();
    for c in 0..cols {
        for r in 0..rows {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) && bw.get(r, c) == 0.0 {
                let i = c * rows + r;
                if !outside[i] {
                    outside[i] = true;
                    stack.push(i);
                }
            }
        }
    }
    while let Some(i) = stack.pop() {
        let (r, c) = (i % rows, i / rows);
        let mut push = |r2: usize, c2: usize| {
            let j = c2 * rows + r2;
            if bw.data[j] == 0.0 && !outside[j] {
                outside[j] = true;
                stack.push(j);
            }
        };
        if r > 0 {
            push(r - 1, c);
        }
        if r + 1 < rows {
            push(r + 1, c);
        }
        if c > 0 {
            push(r, c - 1);
        }
        if c + 1 < cols {
            push(r, c + 1);
        }
    }
    let mut out = bw.clone();
    for (i, v) in out.data.iter_mut().enumerate() {
        if !outside[i] {
            *v = 1.0;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disk5_is_matlab_octagon() {
        let se = strel_disk(5);
        let mut g = [[0u8; 9]; 9];
        for (r, c) in se {
            g[(r + 4) as usize][(c + 4) as usize] = 1;
        }
        let want = [
            [0, 0, 1, 1, 1, 1, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 0, 1, 1, 1, 1, 1, 0, 0],
        ];
        assert_eq!(g, want);
    }

    #[test]
    fn disk3_is_5x5_square() {
        // MATLAB's decomposition gives no diagonal lines for r = 3
        let se = strel_disk(3);
        assert_eq!(se.len(), 25);
        assert!(se.iter().all(|o| o.0.abs() <= 2 && o.1.abs() <= 2));
    }

    #[test]
    fn small_disk_is_euclidean() {
        assert_eq!(strel_disk(1).len(), 5);
        assert_eq!(strel_disk(2).len(), 13);
    }

    #[test]
    fn boundary_of_square_with_bump() {
        // Same shape as checked against Octave's bwboundaries
        let mut bw = Mat::zeros(8, 8);
        for r in 2..6 {
            for c in 1..5 {
                bw.set(r, c, 1.0);
            }
        }
        bw.set(1, 3, 1.0);
        let b = bwboundaries(&bw);
        let rows: Vec<f64> = b[0].iter().map(|p| p[0]).collect();
        let cols: Vec<f64> = b[0].iter().map(|p| p[1]).collect();
        assert_eq!(
            rows,
            vec![3., 3., 2., 3., 4., 5., 6., 6., 6., 6., 5., 4., 3.]
        );
        assert_eq!(
            cols,
            vec![2., 3., 4., 5., 5., 5., 5., 4., 3., 2., 2., 2., 2.]
        );
    }

    #[test]
    fn fill_holes() {
        let mut bw = Mat::zeros(5, 5);
        for i in 0..5 {
            bw.set(1, i, 1.0);
            bw.set(3, i, 1.0);
        }
        bw.set(2, 0, 1.0);
        bw.set(2, 4, 1.0);
        let f = imfill_holes(&bw);
        assert_eq!(f.get(2, 2), 1.0);
        assert_eq!(f.get(0, 2), 0.0);
    }

    #[test]
    fn otsu_two_levels() {
        let mut v = vec![0.2; 100];
        v.extend(vec![0.8; 100]);
        let t = graythresh(&v);
        assert!(t > 0.2 && t < 0.8, "{t}");
    }
}
