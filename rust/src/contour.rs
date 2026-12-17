//! Geometry of the upper hypocotyl segmentation, without the neural nets:
//! Z-vector frames, patch sampling around them [`sampleCorePatches`,
//! `tbSampler`], contour points from displacement vectors
//! [`computeTargets`], PCA smoothing of the contour [`wholeSmoothing`,
//! `localSmoothing`], the straightened strip along a midline that the score
//! uses [`getStraightenedMask`], the kernel density score
//! [`computeKSdensity`] and the flips back to the original direction.
//!
//! A Z-vector row is [mid x , mid y , tangent x , tangent y , normal x ,
//! normal y].

use crate::grid::fspecial_disk;
use crate::image::Image;
use crate::matlab::{gradient_rows, linspace};
use crate::matrix::Mat;
use crate::morph::{graythresh, imdilate, imfill_holes, imfilter_logical, strel_disk};
use anyhow::{bail, Result};

pub type ZRow = [f64; 6];

/// One patch shape of `setupParams`: scales [rows: base, then each zoom
/// level], domain points [x , y] and the patch size.
#[derive(Clone, Debug)]
pub struct Shape {
    pub scales: Vec<[f64; 2]>,
    pub dom: Vec<[f64; 2]>,
    pub size: [usize; 2],
}

/// `setupParams('myShps', shps, 'zoomLvl', zoom)` with its default scales
/// and domains. Shapes: 1 disk, 2 square, 3 vertical line, 4 horizontal line.
pub fn setup_shapes(shps: &[usize], zoom: &[f64]) -> Result<Vec<Shape>> {
    let mut out = Vec::new();
    for &s in shps {
        let (scl, dsize): ([f64; 2], [usize; 2]) = match s {
            1 => ([30.0, 30.0], [30, 30]),
            2 => ([30.0, 30.0], [30, 30]),
            3 => ([50.0, 1.0], [100, 3]),
            4 => ([1.0, 50.0], [3, 100]),
            _ => bail!("unknown patch shape {s} [1 to 4]"),
        };
        let mut scales = vec![scl];
        for &z in zoom {
            scales.push([scl[0] * z, scl[1] * z]);
        }
        out.push(Shape {
            scales,
            dom: domain(s, dsize),
            size: dsize,
        });
    }
    Ok(out)
}

/// `generateDomains`: points in column-major order of their ndgrid.
fn domain(shape: usize, d: [usize; 2]) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(d[0] * d[1]);
    match shape {
        1 => {
            let (r, t) = (
                linspace(0.0, 1.0, d[0]),
                linspace(-std::f64::consts::PI, std::f64::consts::PI, d[1]),
            );
            for &th in &t {
                for &rh in &r {
                    out.push([rh * th.cos(), rh * th.sin()]);
                }
            }
        }
        2 => {
            let (a, b) = (linspace(-1.0, 1.0, d[0]), linspace(-1.0, 1.0, d[1]));
            for &y in &b {
                for &x in &a {
                    out.push([x, y]);
                }
            }
        }
        3 => {
            // [v2 , v1] = ndgrid(linspace(-1, 1, 100), linspace(-0.1, 0.1, 3))
            let (v2, v1) = (linspace(-1.0, 1.0, d[0]), linspace(-0.1, 0.1, d[1]));
            for &x in &v1 {
                for &y in &v2 {
                    out.push([x, y]);
                }
            }
        }
        _ => {
            // [h2 , h1] = ndgrid(linspace(-0.1, 0.1, 3), linspace(-1, 1, 100))
            let (h2, h1) = (linspace(-0.1, 0.1, d[0]), linspace(-1.0, 1.0, d[1]));
            for &x in &h1 {
                for &y in &h2 {
                    out.push([x, y]);
                }
            }
        }
    }
    out
}

/// Unit tangent and normal of a Z-vector row.
#[inline]
fn unit_frame(z: &ZRow) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let tn = (z[2] * z[2] + z[3] * z[3]).sqrt();
    let nn = (z[4] * z[4] + z[5] * z[5]).sqrt();
    ([z[0], z[1]], [z[2] / tn, z[3] / tn], [z[4] / nn, z[5] / nn])
}

/// Image prepared for patch sampling as `tbSampler` does: padded on every
/// side by its number of rows with the mean of the foreground.
pub struct PaddedImage {
    img: Image,
    pad: f64,
}

impl PaddedImage {
    pub fn new(img: &Image) -> PaddedImage {
        // Foreground: Otsu threshold, then processMask with a disk of 3
        let t = graythresh(&img.data.iter().map(|v| v / 255.0).collect::<Vec<_>>()) * 255.0;
        let msk = Mat {
            rows: img.rows,
            cols: img.cols,
            data: img
                .data
                .iter()
                .map(|&v| if v > t { 1.0 } else { 0.0 })
                .collect(),
        };
        let m = imfilter_logical(&msk, &fspecial_disk(3.0));
        let m = imdilate(&m, &strel_disk(3));
        let inv = Mat {
            rows: m.rows,
            cols: m.cols,
            data: m.data.iter().map(|v| 1.0 - v).collect(),
        };
        let filled = imfill_holes(&inv);
        let (mut sum, mut n) = (0.0, 0usize);
        for (i, f) in filled.data.iter().enumerate() {
            if *f == 0.0 {
                sum += img.data[i];
                n += 1;
            }
        }
        let bk = if n > 0 { sum / n as f64 } else { f64::NAN };
        let p = img.rows;
        let img = Image::from_fn(img.rows + 2 * p, img.cols + 2 * p, |r, c| {
            // from_fn is 1-based
            let (r0, c0) = (r as isize - 1 - p as isize, c as isize - 1 - p as isize);
            if r0 >= 0 && c0 >= 0 && (r0 as usize) < img.rows && (c0 as usize) < img.cols {
                img.data[c0 as usize * img.rows + r0 as usize]
            } else {
                bk
            }
        });
        PaddedImage { img, pad: p as f64 }
    }
}

/// `sampleCorePatches(img, zvec, scls, doms, dszs)`: for each Z-vector row,
/// the image sampled on every shape at every scale, as one row.
pub fn sample_core_patches(pimg: &PaddedImage, z: &[ZRow], shapes: &[Shape]) -> Mat {
    // For every value of a row: its shape, scale and domain point, after the
    // reshape to [d1 , d2], rot90 and flatten of each sampled patch
    let mut plan: Vec<([f64; 2], [f64; 2])> = Vec::new();
    for s in shapes {
        let (d1, d2) = (s.size[0], s.size[1]);
        let rots = if d1 == d2 {
            1
        } else if d1 > d2 {
            2
        } else {
            0
        };
        let (o1, o2) = if rots == 1 { (d2, d1) } else { (d1, d2) };
        for sc in &s.scales {
            for j in 0..o2 {
                for i in 0..o1 {
                    let (r, c) = match rots {
                        1 => (j, d2 - 1 - i),
                        2 => (d1 - 1 - i, d2 - 1 - j),
                        _ => (i, j),
                    };
                    plan.push((*sc, s.dom[c * d1 + r]));
                }
            }
        }
    }
    let (n, width) = (z.len(), plan.len());
    let mut rows = vec![0.0; n * width];
    for (zr, row) in z.iter().zip(rows.chunks_mut(width.max(1))) {
        let (mid, tng, nrm) = unit_frame(zr);
        for (v, (sc, d)) in row.iter_mut().zip(&plan) {
            let x = mid[0] + sc[0] * d[0] * tng[0] + sc[1] * d[1] * nrm[0] + pimg.pad;
            let y = mid[1] + sc[0] * d[0] * tng[1] + sc[1] * d[1] * nrm[1] + pimg.pad;
            *v = pimg.img.interp(x, y);
        }
    }
    let mut out = Mat::zeros(n, width);
    for j in 0..width {
        for (e, o) in out.data[j * n..(j + 1) * n].iter_mut().enumerate() {
            *o = rows[e * width + j];
        }
    }
    out
}

/// PCA model: eigenvectors [D x k] and means [D].
#[derive(Clone, Debug)]
pub struct Pca {
    pub eig: Mat,
    pub mean: Vec<f64>,
}

impl Pca {
    /// `pcaProject(x, E(:, 1:k), m, 'sim2scr')`
    pub fn scores(&self, x: &[f64], k: usize) -> Vec<f64> {
        let k = k.min(self.eig.cols);
        (0..k)
            .map(|j| {
                self.eig
                    .col(j)
                    .iter()
                    .zip(x.iter().zip(&self.mean))
                    .map(|(e, (v, m))| e * (v - m))
                    .sum()
            })
            .collect()
    }

    /// `scores` of every row of `x` at once: row e of the result holds the
    /// k scores of row e.
    pub fn scores_rows(&self, x: &Mat, k: usize) -> Mat {
        let k = k.min(self.eig.cols);
        let (n, d) = (x.rows, x.cols);
        assert!(d == self.mean.len() && self.eig.rows == d, "PCA input size");
        let mut c = x.clone();
        for (j, m) in self.mean.iter().enumerate() {
            for v in &mut c.data[j * n..(j + 1) * n] {
                *v -= m;
            }
        }
        let mut out = Mat::zeros(n, k);
        // out [n x k] = c [n x d] * eig(:, 1:k) [d x k], column-major
        unsafe {
            matrixmultiply::dgemm(
                n,
                d,
                k,
                1.0,
                c.data.as_ptr(),
                1,
                n as isize,
                self.eig.data.as_ptr(),
                1,
                d as isize,
                0.0,
                out.data.as_mut_ptr(),
                1,
                n as isize,
            );
        }
        out
    }

    /// `pcaProject(s, E(:, 1:k), m, 'scr2sim')`
    pub fn simulate(&self, s: &[f64]) -> Vec<f64> {
        let mut out = self.mean.clone();
        for (j, &sj) in s.iter().enumerate() {
            for (o, e) in out.iter_mut().zip(self.eig.col(j)) {
                *o += sj * e;
            }
        }
        out
    }

    /// Project onto k PCs and back.
    pub fn smooth(&self, x: &[f64], k: usize) -> Vec<f64> {
        self.simulate(&self.scores(x, k))
    }
}

/// `computeTargets(d, z, 0)`: contour points [x , y , w] from displacement
/// vectors expressed in each Z-vector frame.
pub fn compute_targets(d: &[[f64; 3]], z: &[ZRow]) -> Vec<[f64; 3]> {
    d.iter()
        .zip(z)
        .map(|(d, zr)| {
            let (m, t, n) = unit_frame(zr);
            [
                t[0] * d[0] + n[0] * d[1] + m[0] * d[2],
                t[1] * d[0] + n[1] * d[1] + m[1] * d[2],
                d[2],
            ]
        })
        .collect()
}

/// `wholeSmoothing(c, [pdx , pdy], [npx , npy])`: smooth the x and the y
/// coordinates of the whole contour through their PCA models.
pub fn whole_smoothing(
    c: &[[f64; 3]],
    px: &Pca,
    py: &Pca,
    npx: usize,
    npy: usize,
) -> Vec<[f64; 3]> {
    let x: Vec<f64> = c.iter().map(|p| p[0]).collect();
    let y: Vec<f64> = c.iter().map(|p| p[1]).collect();
    let (xs, ys) = (px.smooth(&x, npx), py.smooth(&y, npy));
    xs.iter().zip(&ys).map(|(&a, &b)| [a, b, 1.0]).collect()
}

/// `split2Segments(trc, len, 1, 1, toCenter)`: every window of len
/// consecutive points, wrapping around, with window k starting at point
/// k - (toCenter - 1).
pub fn split2segments<const N: usize>(
    trc: &[[f64; N]],
    len: usize,
    to_center: usize,
) -> Vec<Vec<[f64; N]>> {
    let mut t = trc.to_vec();
    if t.len() > 1 && t[0] == t[t.len() - 1] {
        t.pop();
    }
    let n = t.len();
    let shift = to_center.saturating_sub(1) % n.max(1);
    (0..n)
        .map(|j| {
            let k = (j + n - shift) % n;
            (0..len).map(|i| t[(k + i) % n]).collect()
        })
        .collect()
}

/// `localSmoothing(c, nsplt, pdw, npw)`: smooth every window of nsplt points
/// through the PCA model and keep each window's middle point.
pub fn local_smoothing(c: &[[f64; 3]], nsplt: usize, pw: &Pca, npw: usize) -> Vec<[f64; 3]> {
    let xy: Vec<[f64; 2]> = c.iter().map(|p| [p[0], p[1]]).collect();
    let segs = split2segments(&xy, nsplt, 1);
    let n = c.len();
    let midx = (nsplt as f64 / 2.0).round() as usize; // 1-based
    let mut out = vec![[0.0, 0.0, 1.0]; n];
    for (k, w) in segs.iter().enumerate() {
        let mut v: Vec<f64> = w.iter().map(|p| p[0]).collect();
        v.extend(w.iter().map(|p| p[1]));
        let s = pw.smooth(&v, npw);
        // window k's middle element goes to point k + midx - 1 [circshift]
        let dst = (k + midx - 1) % n;
        out[dst] = [s[midx - 1], s[nsplt + midx - 1], 1.0];
    }
    out
}

/// `prepareTargets(c, len)`: the centre point of each window of len points.
pub fn prepare_targets(c: &[[f64; 3]], len: usize) -> Vec<[f64; 3]> {
    let tc = (len as f64 / 2.0).round() as usize;
    split2segments(c, len, tc)
        .into_iter()
        .map(|w| w[tc - 1])
        .collect()
}

/// `curve2framebundle(crv)`: Z-vector rows along a closed curve, with
/// tangents from central differences that wrap around.
pub fn curve2framebundle(c: &[[f64; 2]]) -> Vec<ZRow> {
    let n = c.len();
    let mut tmp = Vec::with_capacity(3 * n);
    for _ in 0..3 {
        tmp.extend_from_slice(c);
    }
    let g = gradient_rows(&tmp);
    (n..2 * n)
        .map(|i| {
            let l = (g[i][0] * g[i][0] + g[i][1] * g[i][1]).powf(-0.5);
            let t = [g[i][0] * l, g[i][1] * l];
            [tmp[i][0], tmp[i][1], t[0], t[1], t[1], -t[0]]
        })
        .collect()
}

/// `contour2corestructure(cntr, len)`: Z-vector rows from windows of len
/// points: midpoint and direction of each window's chord.
pub fn contour2corestructure(c: &[[f64; 2]], len: usize) -> Vec<ZRow> {
    let tc = (len as f64 / 2.0).round() as usize;
    split2segments(c, len, tc)
        .into_iter()
        .map(|w| {
            let (a, b) = (w[0], w[len - 1]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let m = [a[0] + 0.5 * d[0], a[1] + 0.5 * d[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).powf(-0.5);
            let t = [d[0] * l, d[1] * l];
            [m[0], m[1], t[0], t[1], t[1], -t[0]]
        })
        .collect()
}

/// `addNormalVector(M, T)`: unit tangent [made relative to M if it looks
/// absolute] and the normal `Rmat(90) * T`.
pub fn add_normal_vector(m: &[[f64; 2]], t: &[[f64; 2]]) -> Vec<ZRow> {
    let n = t.len() as f64;
    let mx = t.iter().map(|v| v[0].abs()).sum::<f64>() / n;
    let my = t.iter().map(|v| v[1].abs()).sum::<f64>() / n;
    let rel = mx > 1.0 && my > 1.0;
    let (c, s) = (90f64.to_radians().cos(), 90f64.to_radians().sin());
    m.iter()
        .zip(t)
        .map(|(m, t)| {
            let mut t = *t;
            if rel {
                t = [t[0] - m[0], t[1] - m[1]];
            }
            let l = (t[0] * t[0] + t[1] * t[1]).powf(-0.5);
            let t = [t[0] * l, t[1] * l];
            // Rmat(90) = [cos , sin ; -sin , cos]
            let nv = [c * t[0] + s * t[1], -s * t[0] + c * t[1]];
            [m[0], m[1], t[0], t[1], nv[0], nv[1]]
        })
        .collect()
}

/// `getStraightenedMask(mline, img, 0, scl)`: the image sampled on scl
/// points out to each side of every midline point, as a
/// [points x 2 scl] matrix [inner side reversed, then outer side].
pub fn straightened_patch(img: &Image, m: &[[f64; 2]], scl: usize) -> Mat {
    let g = gradient_rows(m);
    let n = m.len();
    let mut out = Mat::zeros(n, 2 * scl);
    for (j, (p, gv)) in m.iter().zip(&g).enumerate() {
        let l = (gv[0] * gv[0] + gv[1] * gv[1]).powf(-0.5);
        let t = [gv[0] * l, gv[1] * l];
        let nr = [-t[1] * scl as f64, t[0] * scl as f64];
        let outer = [p[0] + nr[0], p[1] + nr[1]];
        let inner = [p[0] - nr[0], p[1] - nr[1]];
        let samples = |b: [f64; 2]| -> Vec<f64> {
            // interpolateOutline([p ; b], scl)
            let d = ((b[0] - p[0]).powi(2) + (b[1] - p[1]).powi(2)).sqrt();
            linspace(0.0, d, scl)
                .into_iter()
                .map(|s| {
                    let w = if d > 0.0 { s / d } else { 0.0 };
                    img.interp(p[0] + (b[0] - p[0]) * w, p[1] + (b[1] - p[1]) * w)
                })
                .collect()
        };
        let si = samples(inner);
        let so = samples(outer);
        for i in 0..scl {
            out.set(j, i, si[scl - 1 - i]);
            out.set(j, scl + i, so[i]);
        }
    }
    out
}

/// `computeKSdensity(scrs, bwid)`: minus the log of a Gaussian kernel
/// density [`mvksdensity`] fitted to PCA scores scaled by their standard
/// deviation.
#[derive(Clone, Debug)]
pub struct KsDensity {
    /// Scaled training scores [n x d]
    pub z: Mat,
    /// Standard deviation of each score [N normalization]
    pub zs: Vec<f64>,
    /// Bandwidth per dimension
    pub bw: Vec<f64>,
}

impl KsDensity {
    pub fn new(z: Mat, zs: Vec<f64>, bw: &[f64]) -> Result<KsDensity> {
        if zs.len() != z.cols {
            bail!(
                "score scaling has {} values for {} scores",
                zs.len(),
                z.cols
            );
        }
        let bw = if bw.len() == 1 {
            vec![bw[0]; z.cols]
        } else if bw.len() == z.cols {
            bw.to_vec()
        } else {
            bail!("bandwidth has {} values for {} scores", bw.len(), z.cols)
        };
        Ok(KsDensity { z, zs, bw })
    }

    pub fn score(&self, x: &[f64]) -> f64 {
        let d = self.z.cols;
        let n = self.z.rows;
        let q: Vec<f64> = (0..d).map(|j| x[j] / self.zs[j]).collect();
        let c = (2.0 * std::f64::consts::PI).sqrt();
        let mut f = 0.0;
        for i in 0..n {
            let mut k = 1.0;
            for j in 0..d {
                let u = (q[j] - self.z.get(i, j)) / self.bw[j];
                k *= (-0.5 * u * u).exp() / c;
            }
            f += k;
        }
        let prod_bw: f64 = self.bw.iter().product();
        -(f / (n as f64 * prod_bw)).ln()
    }
}

/// Corner indices [0-based] from seg_lengths: 0, l1, l1 + l2, ...
fn corners(seg_lengths: &[usize]) -> Vec<usize> {
    let mut idx = vec![0usize];
    for &l in seg_lengths {
        idx.push(idx[idx.len() - 1] + l);
    }
    idx
}

/// `calcSlide`
fn slide(bmid: [f64; 2], isz: usize) -> f64 {
    let mpt = (isz as f64 / 2.0).round();
    let mdst = bmid[0] - mpt;
    (mpt - mdst) - bmid[0]
}

/// `flipAndSlide(trc, seg_lengths, isz)`: mirror a contour found on the
/// flipped image back onto the original one.
pub fn flip_and_slide(
    trc: &[[f64; 2]],
    seg_lengths: &[usize],
    isz: usize,
) -> Result<Vec<[f64; 2]>> {
    let l = corners(seg_lengths);
    if seg_lengths.len() != 4 || l[4] >= trc.len() {
        bail!("contour does not fit seg_lengths");
    }
    let bot = &trc[l[3]..=l[4]];
    let nb = bot.len() as f64;
    let bmid = [
        bot.iter().map(|p| p[0]).sum::<f64>() / nb,
        bot.iter().map(|p| p[1]).sum::<f64>() / nb,
    ];
    let f: Vec<[f64; 2]> = trc
        .iter()
        .map(|p| [-(p[0] - bmid[0]) + bmid[0], p[1]])
        .collect();
    let seg = |k: usize| -> Vec<[f64; 2]> {
        let mut s = f[l[k]..=l[k + 1]].to_vec();
        s.reverse();
        s
    };
    let (mut lft, mut top, mut rgt, bot) = (seg(0), seg(1), seg(2), seg(3));
    lft.pop();
    top.pop();
    rgt.pop();
    let sld = slide(bmid, isz);
    let mut out = Vec::with_capacity(trc.len());
    for p in rgt.iter().chain(&top).chain(&lft).chain(&bot) {
        out.push([p[0] + sld, p[1]]);
    }
    Ok(out)
}

/// `flipLine(mline, isz)`: mirror a midline about its first point and slide
/// it back onto the original image.
pub fn flip_line(m: &[[f64; 2]], isz: usize) -> Vec<[f64; 2]> {
    if m.is_empty() {
        return Vec::new();
    }
    let b = m[0];
    let sld = slide(b, isz);
    m.iter()
        .map(|p| [-(p[0] - b[0]) + b[0] + sld, p[1]])
        .collect()
}

/// `fliplr` of an image.
pub fn fliplr(img: &Image) -> Image {
    Image::from_fn(img.rows, img.cols, |r, c| {
        img.data[(img.cols - c) * img.rows + (r - 1)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_wrap_and_centre() {
        let c: Vec<[f64; 1]> = (0..5).map(|i| [i as f64]).collect();
        let s = split2segments(&c, 3, 2);
        // window 0 is centred on point 0
        assert_eq!(s[0], vec![[4.0], [0.0], [1.0]]);
        let p: Vec<[f64; 3]> = (0..5).map(|i| [i as f64, 0.0, 1.0]).collect();
        assert_eq!(prepare_targets(&p, 5), p);
    }

    #[test]
    fn flips_are_mirror_images() {
        let m = vec![[10.0, 50.0], [12.0, 40.0], [15.0, 30.0]];
        let f = flip_line(&m, 101);
        // first point mirrored about the image centre column 51
        assert_eq!(f[0], [92.0, 50.0]);
        assert_eq!(f[1], [90.0, 40.0]);
    }
}

/// `straightenSegment(crv, seg_lengths, 1)` with the third column set to 1:
/// replace the top [2nd] and bottom [4th] segments of an open contour by
/// straight lines between their end points.
pub fn straighten_segment(c: &[[f64; 3]], seg_lengths: &[usize]) -> Result<Vec<[f64; 3]>> {
    if seg_lengths.len() < 4 {
        bail!("straightening needs 4 segment lengths");
    }
    // Closed copy, as isOpen = 1 does
    let mut crv: Vec<[f64; 2]> = c.iter().map(|p| [p[0], p[1]]).collect();
    if let Some(&f) = crv.first() {
        crv.push(f);
    }
    // getSegment: L = cumsum([1 , slens]); segment k is L(k) : L(k+1) - 1
    let mut l = vec![1usize];
    for s in seg_lengths {
        l.push(l[l.len() - 1] + s);
    }
    for k in [2usize, 4] {
        let (a, b) = (l[k - 1] - 1, l[k] - 2); // 0-based, inclusive
        if b >= crv.len() || b < a {
            bail!("contour of {} points is shorter than its segments", c.len());
        }
        let line = crate::lower::interpolate_outline(&[crv[a], crv[b]], seg_lengths[k - 1])?;
        crv[a..=b].copy_from_slice(&line);
    }
    crv.pop();
    Ok(crv.into_iter().map(|p| [p[0], p[1], 1.0]).collect())
}
