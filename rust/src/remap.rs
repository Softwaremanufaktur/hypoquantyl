//! Contours and midlines from the hypocotyl crops back onto the camera
//! frame, upper and lower halves joined.
//!
//! Replaces `getDomainInputs_remote.m` [with the segmentation given],
//! `thumb2full_remote.m` [toFlip = 0, as HypoQuantyl.m calls it],
//! `stitchContour` and `getSegment.m`.

use crate::lower::interpolate_outline;
use crate::prep::imcrop_size;
use anyhow::{bail, Result};

/// Points per remapped midline [`msz`, getDomainInputs_remote's default]
pub const MIDLINE_POINTS: usize = 50;

/// `getSegment(trc, k, slens)`: segment k [1-based] of a contour.
pub fn get_segment<'a>(c: &'a [[f64; 2]], k: usize, slens: &[usize]) -> Result<&'a [[f64; 2]]> {
    if k == 0 || k > slens.len() {
        bail!("no segment {k} with {} segment lengths", slens.len());
    }
    // L = cumsum([1 , slens]); rows L(k) to L(k+1) - 1
    let start: usize = slens[..k - 1].iter().sum();
    let stop = start + slens[k - 1];
    if stop > c.len() {
        bail!(
            "contour of {} points is too short for segments {:?}",
            c.len(),
            slens
        );
    }
    Ok(&c[start..stop])
}

/// `thumb2full_remote(himg, simg, cntr, mline, sbox, gbox, 0)`: scale points
/// on a resized crop [himg_rows x himg_cols] to the crop by `sbox` of the
/// seedling image [`ssize`: its rows and columns], then move them onto the
/// frame.
pub fn thumb_to_full(
    pts: &[[f64; 2]],
    himg: (usize, usize),
    ssize: (usize, usize),
    sbox: [f64; 4],
    gbox: [f64; 4],
) -> Result<Vec<[f64; 2]>> {
    let (cr, cc) = imcrop_size(ssize, sbox);
    if cr == 0 || himg.0 == 0 || himg.1 == 0 {
        bail!("empty crop {:?} of the seedling image", sbox);
    }
    let (sr, sc) = (cr as f64 / himg.0 as f64, cc as f64 / himg.1 as f64);
    let (ox, oy) = (gbox[0] + sbox[0], gbox[1] + sbox[1]);
    Ok(pts
        .iter()
        .map(|p| [p[0] * sc + ox, p[1] * sr + oy])
        .collect())
}

/// `stitchContour(gupp, glow, slens, npts)`: the outline of the whole
/// hypocotyl from the lower half's bottom and sides and the upper half's
/// sides and top, without repeated points, resampled to npts.
pub fn stitch_contour(
    upp: &[[f64; 2]],
    low: &[[f64; 2]],
    slens: &[usize],
    npts: usize,
) -> Result<Vec<[f64; 2]>> {
    let mut all: Vec<[f64; 2]> = Vec::new();
    for (c, k) in [(low, 1), (upp, 1), (upp, 2), (upp, 3), (low, 3), (low, 4)] {
        all.extend_from_slice(get_segment(c, k, slens)?);
    }
    // unique(..., 'rows', 'stable')
    let mut seen: Vec<[u64; 2]> = Vec::with_capacity(all.len());
    let mut uniq = Vec::with_capacity(all.len());
    for p in all {
        let key = [p[0].to_bits(), p[1].to_bits()];
        if !seen.contains(&key) {
            seen.push(key);
            uniq.push(p);
        }
    }
    interpolate_outline(&uniq, npts)
}

/// One frame of one seedling remapped: midline and contour on the frame
/// [`gmid` and `gcnt`].
#[derive(Clone, Debug)]
pub struct Remapped {
    pub midline: Vec<[f64; 2]>,
    pub contour: Vec<[f64; 2]>,
}

/// `getDomainInputs_remote` for a segmented frame. `ssize` is the size of
/// the seedling image [rows , cols]; `usize_` and `lsize` are
/// the sizes of the upper image and lower mask that were segmented; the
/// lower half may be missing.
#[allow(clippy::too_many_arguments)]
pub fn remap(
    ssize: (usize, usize),
    usize_: (usize, usize),
    lsize: (usize, usize),
    gbox: [f64; 4],
    ubox: [f64; 4],
    lbox: [f64; 4],
    upper: (&[[f64; 2]], &[[f64; 2]]),
    lower: Option<(&[[f64; 2]], &[[f64; 2]])>,
    slens: &[usize],
    npts: usize,
) -> Result<Remapped> {
    let gcupp = thumb_to_full(upper.0, usize_, ssize, ubox, gbox)?;
    let gmupp = thumb_to_full(upper.1, usize_, ssize, ubox, gbox)?;
    match lower {
        Some((lc, lm)) if !lm.is_empty() => {
            let gclow = thumb_to_full(lc, lsize, ssize, lbox, gbox)?;
            let gmlow = thumb_to_full(lm, lsize, ssize, lbox, gbox)?;
            let mut mid = gmlow;
            mid.extend_from_slice(&gmupp);
            Ok(Remapped {
                midline: interpolate_outline(&mid, MIDLINE_POINTS)?,
                contour: stitch_contour(&gcupp, &gclow, slens, npts)?,
            })
        }
        _ => Ok(Remapped {
            midline: interpolate_outline(&gmupp, MIDLINE_POINTS)?,
            contour: gcupp,
        }),
    }
}
