//! Finding seedlings in the camera frames and cropping their hypocotyls.
//!
//! Replaces the parts of `imagePreprocessor.m` and the `Experiment`,
//! `Genotype`, `Seedling` and `Hypocotyl` classes that HypoQuantyl.m runs:
//! `segmentObjectsHQ` [method 2], `extractSeedlings`, `bwAnchorPoints`,
//! `calcAnchorPoints`, `filterSeedlings` ['new'], `cropFromAnchorPoints`,
//! `bufferCropBox` and the image getters, with the Image Processing Toolbox
//! functions they call: adaptive `imbinarize`, `bwareafilt`, `bwareaopen`,
//! `regionprops`, `imcrop` and `imresize`.
//!
//! Masks and images are `Mat`s, column-major like MATLAB. Boxes are
//! MATLAB's [x , y , width , height] rectangles; points are [x , y], 1-based.

use crate::matrix::Mat;
use crate::morph::{bwlabel8, imdilate, strel_disk};
use anyhow::{bail, Result};

// ----------------------------------------------------------------------------
// Toolbox functions

/// One 8-connected object: `regionprops` Area, BoundingBox, WeightedCentroid
/// [of a mask: the centroid] and its pixels [linear indices, column-major
/// order, as PixelIdxList].
#[derive(Clone, Debug)]
pub struct Region {
    pub area: usize,
    pub bbox: [f64; 4],
    pub centroid: [f64; 2],
    pub pixels: Vec<usize>,
}

/// `bwconncomp` + `regionprops`: objects in the order MATLAB labels them.
pub fn regions(bw: &Mat) -> Vec<Region> {
    let (lab, n) = bwlabel8(bw);
    let mut pix: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, &l) in lab.iter().enumerate() {
        if l > 0 {
            pix[l - 1].push(i);
        }
    }
    let rows = bw.rows;
    pix.into_iter()
        .map(|p| {
            let (mut r0, mut r1, mut c0, mut c1) = (usize::MAX, 0, usize::MAX, 0);
            let (mut sx, mut sy) = (0.0, 0.0);
            for &i in &p {
                let (r, c) = (i % rows, i / rows);
                r0 = r0.min(r);
                r1 = r1.max(r);
                c0 = c0.min(c);
                c1 = c1.max(c);
                sx += (c + 1) as f64;
                sy += (r + 1) as f64;
            }
            let n = p.len() as f64;
            Region {
                area: p.len(),
                bbox: [
                    c0 as f64 + 0.5,
                    r0 as f64 + 0.5,
                    (c1 - c0 + 1) as f64,
                    (r1 - r0 + 1) as f64,
                ],
                centroid: [sx / n, sy / n],
                pixels: p,
            }
        })
        .collect()
}

fn keep_regions(bw: &Mat, keep: impl Fn(usize) -> bool) -> Mat {
    let mut out = Mat::zeros(bw.rows, bw.cols);
    for r in regions(bw) {
        if keep(r.area) {
            for i in r.pixels {
                out.data[i] = 1.0;
            }
        }
    }
    out
}

/// `bwareafilt(bw, [lo , hi])`: objects with lo <= area <= hi.
pub fn bwareafilt(bw: &Mat, lo: f64, hi: f64) -> Mat {
    keep_regions(bw, |a| a as f64 >= lo && a as f64 <= hi)
}

/// `bwareaopen(bw, p)`: objects of at least p pixels.
pub fn bwareaopen(bw: &Mat, p: usize) -> Mat {
    keep_regions(bw, |a| a >= p)
}

/// `imcrop(m, rect)`: rows round(y) to round(y + h) and columns round(x) to
/// round(x + w), within the image. Empty when the rectangle misses it.
pub fn imcrop(m: &Mat, rect: [f64; 4]) -> Mat {
    let Some((r1, r2, c1, c2)) = crop_range(m.rows, m.cols, rect) else {
        return Mat::zeros(0, 0);
    };
    let mut out = Mat::zeros(r2 - r1 + 1, c2 - c1 + 1);
    for c in c1..=c2 {
        let src = (c - 1) * m.rows + r1 - 1;
        let dst = (c - c1) * out.rows;
        out.data[dst..dst + out.rows].copy_from_slice(&m.data[src..src + out.rows]);
    }
    out
}

/// Rows r1..=r2 and columns c1..=c2 [from 1] that `imcrop` keeps of a
/// rows x cols image, or None if the crop is empty.
fn crop_range(rows: usize, cols: usize, rect: [f64; 4]) -> Option<(usize, usize, usize, usize)> {
    let (r1, r2) = (rect[1].round(), (rect[1] + rect[3]).round());
    let (c1, c2) = (rect[0].round(), (rect[0] + rect[2]).round());
    let (rows, cols) = (rows as f64, cols as f64);
    if r1 > rows || r2 < 1.0 || c1 > cols || c2 < 1.0 || r2 < r1 || c2 < c1 {
        return None;
    }
    let (r1, r2) = (r1.max(1.0) as usize, r2.min(rows) as usize);
    let (c1, c2) = (c1.max(1.0) as usize, c2.min(cols) as usize);
    Some((r1, r2, c1, c2))
}

/// Size [rows , cols] of `imcrop` of a rows x cols image.
pub fn imcrop_size(size: (usize, usize), rect: [f64; 4]) -> (usize, usize) {
    crop_range(size.0, size.1, rect).map_or((0, 0), |(r1, r2, c1, c2)| (r2 - r1 + 1, c2 - c1 + 1))
}

fn cubic(x: f64) -> f64 {
    let a = x.abs();
    let (a2, a3) = (a * a, a * a * a);
    if a <= 1.0 {
        1.5 * a3 - 2.5 * a2 + 1.0
    } else if a <= 2.0 {
        -0.5 * a3 + 2.5 * a2 - 4.0 * a + 2.0
    } else {
        0.0
    }
}

/// `imresize`'s weights for one dimension [bicubic, antialiased when
/// shrinking]: for each output index, input indices [0-based] and weights.
fn contributions(n_in: usize, n_out: usize) -> Vec<Vec<(usize, f64)>> {
    let scale = n_out as f64 / n_in as f64;
    let (aa, width) = if scale < 1.0 {
        (scale, 4.0 / scale)
    } else {
        (1.0, 4.0)
    };
    let p = width.ceil() as i64 + 2;
    // Mirror indices outside the input, as [1:n , n:-1:1]
    let mirror = |i: i64| -> usize {
        let m = 2 * n_in as i64;
        let k = (i - 1).rem_euclid(m);
        if k < n_in as i64 {
            k as usize
        } else {
            (m - 1 - k) as usize
        }
    };
    let mut all: Vec<Vec<(i64, f64)>> = (1..=n_out)
        .map(|x| {
            let u = x as f64 / scale + 0.5 * (1.0 - 1.0 / scale);
            let left = (u - width / 2.0).floor() as i64;
            let w: Vec<(i64, f64)> = (0..p)
                .map(|k| {
                    let idx = left + k;
                    (idx, aa * cubic(aa * (u - idx as f64)))
                })
                .collect();
            let s: f64 = w.iter().map(|t| t.1).sum();
            w.into_iter().map(|(i, v)| (i, v / s)).collect()
        })
        .collect();
    // Columns whose weights are all zero are dropped
    let keep: Vec<bool> = (0..p as usize)
        .map(|k| all.iter().any(|w| w[k].1 != 0.0))
        .collect();
    for w in &mut all {
        let mut k = 0;
        w.retain(|_| {
            k += 1;
            keep[k - 1]
        });
    }
    all.into_iter()
        .map(|w| w.into_iter().map(|(i, v)| (mirror(i), v)).collect())
        .collect()
}

fn resize_rows(m: &Mat, n_out: usize, round_u8: bool) -> Mat {
    let w = contributions(m.rows, n_out);
    let mut out = Mat::zeros(n_out, m.cols);
    for c in 0..m.cols {
        let col = m.col(c);
        for (r, wr) in w.iter().enumerate() {
            let mut s = 0.0;
            for &(i, v) in wr {
                s += v * col[i];
            }
            out.data[c * n_out + r] = if round_u8 {
                s.round().clamp(0.0, 255.0)
            } else {
                s
            };
        }
    }
    out
}

fn transpose(m: &Mat) -> Mat {
    Mat::from_fn(m.cols, m.rows, |r, c| m.get(c, r))
}

fn resize_impl(m: &Mat, rows: usize, cols: usize, round_u8: bool) -> Mat {
    let scale = [rows as f64 / m.rows as f64, cols as f64 / m.cols as f64];
    // The dimension with the smaller scale first [stable for ties]
    if scale[1] < scale[0] {
        let t = resize_rows(&transpose(m), cols, round_u8);
        resize_rows(&transpose(&t), rows, round_u8)
    } else {
        let t = resize_rows(m, rows, round_u8);
        transpose(&resize_rows(&transpose(&t), cols, round_u8))
    }
}

/// `imresize(m, [rows , cols])` of a double image: bicubic, antialiased.
pub fn imresize(m: &Mat, rows: usize, cols: usize) -> Mat {
    resize_impl(m, rows, cols, false)
}

/// `imresize` of a logical mask: resized as 8-bit [0 or 255], then > 128.
pub fn imresize_mask(m: &Mat, rows: usize, cols: usize) -> Mat {
    let u = Mat {
        rows: m.rows,
        cols: m.cols,
        data: m
            .data
            .iter()
            .map(|&v| if v != 0.0 { 255.0 } else { 0.0 })
            .collect(),
    };
    let r = resize_impl(&u, rows, cols, true);
    Mat {
        data: r
            .data
            .iter()
            .map(|&v| if v > 128.0 { 1.0 } else { 0.0 })
            .collect(),
        ..r
    }
}

/// Local mean over an h x w box, the image padded by replicating its
/// borders [`adaptthresh`'s 'mean' statistic].
fn local_mean(img: &Mat, h: usize, w: usize) -> Mat {
    let (rows, cols) = (img.rows, img.cols);
    let (ph, pw) = ((h - 1) / 2, (w - 1) / 2);
    let (pr, pc) = (rows + 2 * ph, cols + 2 * pw);
    let at = |r: usize, c: usize| {
        let r = r.saturating_sub(ph).min(rows - 1);
        let c = c.saturating_sub(pw).min(cols - 1);
        img.data[c * rows + r]
    };
    // Integral image of the padded image, one extra row and column of zeros
    let mut s = vec![0.0f64; (pr + 1) * (pc + 1)];
    for c in 0..pc {
        let mut run = 0.0;
        for r in 0..pr {
            run += at(r, c);
            s[(c + 1) * (pr + 1) + r + 1] = s[c * (pr + 1) + r + 1] + run;
        }
    }
    let area = (h * w) as f64;
    Mat::from_fn(rows, cols, |r, c| {
        let (r2, c2) = (r + h, c + w);
        let v = s[c2 * (pr + 1) + r2] - s[c * (pr + 1) + r2] - s[c2 * (pr + 1) + r]
            + s[c * (pr + 1) + r];
        v / area
    })
}

/// The frame's mask as `Genotype.getImage(frm, 'bw')` gives it
/// [`segmentObjectsHQ` method 2]: adaptive threshold for a dark foreground
/// [sensitivity 0.5], inverted, so dark objects are true. `maxval` is the
/// largest value of the image's type [255 for 8-bit].
pub fn frame_mask(img: &Mat, maxval: f64) -> Mat {
    let sens = 0.5;
    let scaled = Mat {
        rows: img.rows,
        cols: img.cols,
        data: img.data.iter().map(|v| v / maxval).collect(),
    };
    let nh = 2 * (img.rows / 16) + 1;
    let nw = 2 * (img.cols / 16) + 1;
    let mean = local_mean(&scaled, nh, nw);
    // Threshold for a dark foreground: a fraction of the local mean, 0.9 at
    // sensitivity 0.5 [checked against MATLAB's masks: no pixel differs]
    let factor = 2.0 - (0.6 + (1.0 - sens));
    Mat {
        rows: img.rows,
        cols: img.cols,
        data: scaled
            .data
            .iter()
            .zip(&mean.data)
            .map(|(&v, &m)| {
                let t = (factor * m).clamp(0.0, 1.0);
                // imbinarize: v > t is background; inverted
                if v > t {
                    0.0
                } else {
                    1.0
                }
            })
            .collect(),
    }
}

/// MATLAB's `median`.
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

// ----------------------------------------------------------------------------
// Seedlings

/// Settings of the `Experiment`, `Genotype` and `Seedling` classes.
#[derive(Clone, Debug)]
pub struct PrepParams {
    /// SEEDLINGSIZE: smallest and largest seedling area [pixels]
    pub seedling_size: [f64; 2],
    /// HYPOCOTYLLENGTH [hlng]: length of the upper region [pixels]
    pub hypocotyl_length: f64,
    /// BOPEN: specks smaller than this are removed before the anchor points
    pub bopen: usize,
    /// Largest distance between one seedling's centroids in two frames
    pub link_distance: f64,
}

impl Default for PrepParams {
    fn default() -> Self {
        PrepParams {
            seedling_size: [5000.0, 70000.0],
            hypocotyl_length: 250.0,
            bopen: 400,
            link_distance: 120.0,
        }
    }
}

/// A seedling found in one frame [`RawSeedling` in `extractSeedlings`].
#[derive(Clone, Debug)]
pub struct RawSeedling {
    pub area: usize,
    /// Bounding box on the frame
    pub bbox: [f64; 4],
    /// Centroid on the frame [`Coordinates`]
    pub centroid: [f64; 2],
    /// Anchor points in the bounding box: top, bottom, left, right
    pub anchors: [[f64; 2]; 4],
}

/// `calcAnchorPoints(pList, ln, 0)` for pixels [x , y].
pub fn anchor_points(px: &[[f64; 2]], ln: f64) -> Result<[[f64; 2]; 4]> {
    if px.is_empty() {
        bail!("no pixels to place anchor points on");
    }
    let ytop = px.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let rng: Vec<[f64; 2]> = px.iter().copied().filter(|p| p[1] <= ytop + ln).collect();
    let pick = |f: &dyn Fn(&[f64; 2]) -> f64, want_min: bool| -> Vec<[f64; 2]> {
        let e = rng.iter().map(f).fold(
            if want_min {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
            |a, b| if want_min { a.min(b) } else { a.max(b) },
        );
        rng.iter().copied().filter(|p| f(p) == e).collect()
    };
    let (miny, maxy) = (pick(&|p| p[1], true), pick(&|p| p[1], false));
    let (minx, maxx) = (pick(&|p| p[0], true), pick(&|p| p[0], false));
    let med = |v: &[[f64; 2]], k: usize| median(&mut v.iter().map(|p| p[k]).collect::<Vec<_>>());
    Ok([
        [med(&miny, 0).ceil(), miny[0][1]],
        [med(&maxy, 0).ceil(), maxy[0][1]],
        [minx[0][0], med(&minx, 1).ceil()],
        [maxx[0][0], med(&maxx, 1).ceil()],
    ])
}

/// `extractSeedlings`: objects of seedling size in a frame's mask, with
/// their anchor points.
pub fn find_seedlings(bw: &Mat, p: &PrepParams) -> Result<Vec<RawSeedling>> {
    let dil = imdilate(bw, &strel_disk(3));
    let msk = bwareafilt(&dil, p.seedling_size[0], p.seedling_size[1]);
    let mut out = Vec::new();
    for r in regions(&msk) {
        let a = r.area as f64;
        if a < p.seedling_size[0] || a > p.seedling_size[1] {
            continue;
        }
        let crop = bwareaopen(&imcrop(&msk, r.bbox), p.bopen);
        // bwAnchorPoints: pixels of the first object of the cropped mask
        let first = regions(&crop).into_iter().next();
        let Some(obj) = first else {
            bail!(
                "seedling at {:?} has no object left after removing specks",
                r.centroid
            );
        };
        let px: Vec<[f64; 2]> = obj
            .pixels
            .iter()
            .map(|&i| [(i / crop.rows + 1) as f64, (i % crop.rows + 1) as f64])
            .collect();
        out.push(RawSeedling {
            area: r.area,
            bbox: r.bbox,
            centroid: r.centroid,
            anchors: anchor_points(&px, p.hypocotyl_length)?,
        });
    }
    Ok(out)
}

/// `filterSeedlings(..., 'new')`: link the seedlings of all frames into
/// tracks by their centroids. Seedlings closer than `link_distance` in any
/// two frames are one track; a track that contains two seedlings of the
/// first frame [a collision] is dropped, and so is any track that misses a
/// frame. Each track lists, frame by frame, the index of its seedling.
pub fn link_seedlings(raw: &[Vec<RawSeedling>], p: &PrepParams) -> Vec<Vec<usize>> {
    // Nodes in MATLAB's order: by raw index, then frame [cat(1, rs{:})]
    let maxn = raw.iter().map(|f| f.len()).max().unwrap_or(0);
    let mut nodes: Vec<(usize, usize)> = Vec::new(); // (frame, index)
    for k in 0..maxn {
        for (f, fr) in raw.iter().enumerate() {
            if k < fr.len() {
                nodes.push((f, k));
            }
        }
    }
    let crd = |n: (usize, usize)| raw[n.0][n.1].centroid;
    // Connected components [union-find], numbered by their first node
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..nodes.len() {
        for j in i + 1..nodes.len() {
            let (a, b) = (crd(nodes[i]), crd(nodes[j]));
            let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            // ddm = DD .* (DD < thr): zero distances make no edge either
            if d < p.link_distance && d > 0.0 {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                if ri != rj {
                    parent[ri.max(rj)] = ri.min(rj);
                }
            }
        }
    }
    let mut groups: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for (i, &n) in nodes.iter().enumerate() {
        let r = root(&mut parent, i);
        match groups.iter_mut().find(|g| g.0 == r) {
            Some(g) => g.1.push(n),
            None => groups.push((r, vec![n])),
        }
    }
    groups.sort_by_key(|g| g.0);
    let nfrms = raw.len();
    groups
        .into_iter()
        .filter_map(|(_, mut g)| {
            // Collision: more than one first-frame seedling in the group
            let starts = g
                .iter()
                .filter(|n| {
                    raw.first()
                        .is_some_and(|f0| f0.iter().any(|s| s.centroid == crd(**n)))
                })
                .count();
            if starts > 1 {
                return None;
            }
            g.sort_by_key(|n| n.0);
            if g.len() != nfrms {
                return None;
            }
            Some(g.into_iter().map(|n| n.1).collect())
        })
        .collect()
}

// ----------------------------------------------------------------------------
// Crop boxes and images

/// `bufferCropBox(bnd, soff, img)`: grow the box, then pull its right edge
/// back inside an image `width` wide.
pub fn buffer_crop_box(bnd: [f64; 4], soff: [f64; 4], width: usize) -> [f64; 4] {
    let mut b = [
        bnd[0] + soff[0],
        bnd[1] + soff[1],
        bnd[2] + soff[2],
        bnd[3] + soff[3],
    ];
    let oob = (b[0] + b[2]) - width as f64;
    if oob > 1.0 {
        b[2] -= oob;
    }
    b
}

/// `cropFromAnchorPoints`: upper and lower boxes in a seedling crop of
/// `rows x cols` pixels.
pub fn hypocotyl_boxes(anchors: &[[f64; 2]; 4], rows: usize, cols: usize) -> ([f64; 4], [f64; 4]) {
    let cut = anchors[1][1];
    let ubox = [0.0, 0.0, anchors[3][0], cut];
    let lbox = [
        0.0,
        (cut + 1.0).abs(),
        cols as f64,
        ((rows as f64 - cut) - 1.0).abs(),
    ];
    (ubox, lbox)
}

/// One seedling in one frame, with everything segmentation and remapping
/// need from preprocessing.
#[derive(Clone, Debug)]
pub struct FrameCrops {
    /// Seedling box on the frame, buffered by mbuf [`Seedling.getCropBox`]
    pub gbox: [f64; 4],
    /// Upper and lower boxes in the seedling crop, buffered
    /// [`Hypocotyl.getCropBox(frm, rgn, mbuf, ...)`]
    pub ubox: [f64; 4],
    pub lbox: [f64; 4],
    /// Seedling crop of the gray frame [`Seedling.getImage(frm, 'gray', mbuf)`]
    pub simg: Mat,
    /// Upper image and lower mask for segmentation, scaled to `size`
    pub uimg: Mat,
    pub lmsk: Mat,
}

/// Crops of one seedling in one frame [`Hypocotyl.getImage(frm, req, rgn,
/// [], mbuf, 0, scl)`], for abuf = 0.
pub fn crop_frame(
    gray: &Mat,
    bw: &Mat,
    s: &RawSeedling,
    mbuf: f64,
    size: usize,
) -> Result<FrameCrops> {
    // Boxes of the upper and lower regions from the unbuffered seedling crop
    let sbw = imcrop(bw, s.bbox);
    let (ubox0, lbox0) = hypocotyl_boxes(&s.anchors, sbw.rows, sbw.cols);

    let soff = [-mbuf, -mbuf, 2.0 * mbuf, mbuf];
    let gbox = buffer_crop_box(s.bbox, soff, gray.cols);
    let simg = imcrop(gray, gbox);
    let sbwb = imcrop(bw, gbox);
    if simg.rows == 0 || simg.cols == 0 {
        bail!("seedling box {:?} is outside the frame", gbox);
    }
    let hoff = [0.0, 0.0, 2.0 * mbuf, 0.0];
    let ubox = buffer_crop_box(ubox0, hoff, simg.cols);
    let lbox = buffer_crop_box(lbox0, hoff, simg.cols);
    let ucrop = imcrop(&simg, ubox);
    let lcrop = imcrop(&sbwb, lbox);
    if ucrop.rows == 0 || lcrop.rows == 0 {
        bail!("empty upper or lower region");
    }
    Ok(FrameCrops {
        gbox,
        ubox,
        lbox,
        uimg: imresize(&ucrop, size, size),
        lmsk: imresize_mask(&lcrop, size, size),
        simg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imcrop_rounds_like_matlab() {
        let m = Mat::from_fn(10, 8, |r, c| (r + 10 * c) as f64);
        let c = imcrop(&m, [2.5, 3.5, 3.0, 4.0]);
        // rows round(3.5) = 4 to round(7.5) = 8, cols 3 to round(5.5) = 6
        assert_eq!((c.rows, c.cols), (5, 4));
        assert_eq!(c.get(0, 0), m.get(3, 2));
    }

    #[test]
    fn resize_keeps_constant_images() {
        let m = Mat::from_fn(31, 17, |_, _| 7.0);
        for (r, c) in [(20, 40), (62, 9), (31, 17)] {
            let o = imresize(&m, r, c);
            assert!(o.data.iter().all(|v| (v - 7.0).abs() < 1e-12));
        }
    }

    #[test]
    fn identity_resize() {
        let m = Mat::from_fn(9, 5, |r, c| (r * r + c) as f64);
        let o = imresize(&m, 9, 5);
        for (a, b) in o.data.iter().zip(&m.data) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn anchor_points_of_a_bar() {
        // Vertical bar x = 3..5, y = 2..400
        let mut px = Vec::new();
        for x in 3..=5 {
            for y in 2..=400 {
                px.push([x as f64, y as f64]);
            }
        }
        let a = anchor_points(&px, 250.0).unwrap();
        assert_eq!(a, [[4.0, 2.0], [4.0, 252.0], [3.0, 127.0], [5.0, 127.0]]);
    }
}
