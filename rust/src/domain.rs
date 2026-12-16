//! Sampling patterns. Replaces the disk part of `generateDomains.m`
//! [through `setupParams.m`].

use crate::matlab::linspace;

/// Disk domain of `res x res` points: radii 0..1 and angles -pi..pi on a
/// grid, listed in MATLAB's column order [radius changes fastest]. The centre
/// and the -pi/pi seam are repeated, as in MATLAB, so the patch comparison
/// weighs points the same way.
pub fn disk(res: usize) -> Vec<[f64; 2]> {
    let rho = linspace(0.0, 1.0, res);
    let theta = linspace(-std::f64::consts::PI, std::f64::consts::PI, res);
    let mut out = Vec::with_capacity(res * res);
    for &th in &theta {
        let (s, c) = th.sin_cos();
        for &r in &rho {
            out.push([r * c, r * s]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn disk_shape() {
        let d = super::disk(3);
        assert_eq!(d.len(), 9);
        assert_eq!(d[0], [0.0, 0.0]);
        // radius 1 at angle -pi
        assert!((d[2][0] + 1.0).abs() < 1e-15 && d[2][1].abs() < 1e-15);
        // radius 0.5 at angle 0
        assert!((d[4][0] - 0.5).abs() < 1e-15 && d[4][1].abs() < 1e-15);
    }
}
