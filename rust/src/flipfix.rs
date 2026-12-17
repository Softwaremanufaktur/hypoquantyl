//! Fixing frames whose upper hypocotyl was segmented in the minority
//! direction.
//!
//! Replaces the flip fix in HypoQuantyl.m [after segmentation] with
//! `flipSegmentation.m`, `flipZVector.m` and `labelContour.m`. If more than
//! half of a seedling's frames were segmented on the flipped image, every
//! frame should be; frames that went the other way get the other direction's
//! prediction [kept as `flp`], mirrored onto the original image.

use crate::contour::{flip_and_slide, flip_line, ZRow};
use crate::upper::Prediction;
use anyhow::Result;

/// `flipZVector(z, sld)`
fn flip_zvector(z: &[ZRow], sld: usize) -> Vec<ZRow> {
    let zm: Vec<[f64; 2]> = z.iter().map(|r| [r[0], r[1]]).collect();
    let zt: Vec<[f64; 2]> = z.iter().map(|r| [r[2] + r[0], r[3] + r[1]]).collect();
    let zn: Vec<[f64; 2]> = z.iter().map(|r| [r[4] + r[0], r[5] + r[1]]).collect();
    let fm = flip_line(&zm, sld);
    let ft = flip_line(&zt, sld);
    let fn_ = flip_line(&zn, sld);
    // labelContour(fm): the rows within 2 pixels of the lowest point
    let ymax = fm.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let low: Vec<&[f64; 2]> = fm.iter().filter(|p| p[1] >= ymax - 2.0).collect();
    let n = low.len().max(1) as f64;
    let b = [
        low.iter().map(|p| p[0]).sum::<f64>() / n,
        low.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    (0..z.len())
        .map(|i| {
            [
                fm[i][0] - b[0],
                fm[i][1] - b[1],
                ft[i][0] - fm[i][0],
                ft[i][1] - fm[i][1],
                fn_[i][0] - fm[i][0],
                fn_[i][1] - fm[i][1],
            ]
        })
        .collect()
}

/// `flipSegmentation(seg, seg_lengths, isz, [], [], vsn)` of one prediction.
/// Without a scoring function MATLAB keeps the prediction's own score, and
/// so does this.
pub fn flip_prediction(p: &Prediction, seg_lengths: &[usize], isz: usize) -> Result<Prediction> {
    let c = flip_and_slide(&p.c, seg_lengths, isz)?;
    let m = flip_line(&p.m, isz);
    let b = flip_line(&p.b, isz);
    let mut z = flip_zvector(&p.z, *seg_lengths.last().unwrap_or(&51));
    // fz(:,1:2) + fb: row by row, or one base point for every row
    for (i, r) in z.iter_mut().enumerate() {
        if let Some(bi) = b.get(i).or(if b.len() == 1 { b.first() } else { None }) {
            r[0] += bi[0];
            r[1] += bi[1];
        }
    }
    Ok(Prediction { z, c, m, b, g: p.g })
}

/// Which frames disagree with the majority direction [`FBAD`]: the
/// majority is flipped when more than half of the frames are.
pub fn minority_frames(flips: &[bool]) -> Vec<bool> {
    let n = flips.iter().filter(|&&f| f).count();
    let majority = n as f64 / flips.len().max(1) as f64 > 0.5;
    flips.iter().map(|&f| f != majority).collect()
}

/// The fix for one frame: the other direction's prediction, mirrored, becomes
/// `init`, the old `init` becomes `flp`, and the direction is switched.
pub fn fix_frame(
    to_flip: bool,
    init: &Prediction,
    flp: &Prediction,
    seg_lengths: &[usize],
    isz: usize,
) -> Result<(bool, Prediction, Prediction)> {
    Ok((
        !to_flip,
        flip_prediction(flp, seg_lengths, isz)?,
        init.clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn majority_vote() {
        assert_eq!(
            minority_frames(&[true, true, false]),
            vec![false, false, true]
        );
        assert_eq!(minority_frames(&[true, false]), vec![true, false]);
        assert_eq!(minority_frames(&[false, false]), vec![false, false]);
    }
}
