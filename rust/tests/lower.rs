//! Lower hypocotyl segmentation against the original MATLAB code run in
//! Octave [mask smoothing reproduced as MATLAB does it].

use hypoquantyl::lower::{largest_boundary, mask2clipped, smooth_mask, LowerParams};
use hypoquantyl::matrix::Mat;

fn rows(name: &str) -> Vec<Vec<f64>> {
    let path = format!("{}/tests/data/{}", env!("CARGO_MANIFEST_DIR"), name);
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect())
        .collect()
}

fn mask(name: &str) -> Mat {
    let r = rows(name);
    Mat::from_fn(r.len(), r[0].len(), |i, j| r[i][j])
}

fn pts(name: &str) -> Vec<[f64; 2]> {
    rows(name).into_iter().map(|v| [v[0], v[1]]).collect()
}

fn worst(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()))
        .fold(0.0, f64::max)
}

#[test]
fn masks_contours_and_midlines_match_octave() {
    for t in 1..=3 {
        let msk = mask(&format!("low_msk{t}.txt"));
        let bw = smooth_mask(&msk, 5);
        let want_bw = mask(&format!("low_bw{t}.txt"));
        assert_eq!(bw.data, want_bw.data, "smoothed mask {t}");

        let b = largest_boundary(&bw).unwrap();
        assert_eq!(b, pts(&format!("low_bnd{t}.txt")), "boundary {t}");

        let tm = std::time::Instant::now();
        let r = mask2clipped(&msk, &LowerParams::default()).unwrap();
        let ms = tm.elapsed().as_secs_f64() * 1e3;
        let dc = worst(&r.contour, &pts(&format!("low_c{t}.txt")));
        let dm = worst(&r.midline, &pts(&format!("low_m{t}.txt")));
        eprintln!("mask {t}: {ms:.1} ms, contour {dc:.1e} px, midline {dm:.1e} px");
        assert!(dc < 1e-9 && dm < 1e-4, "mask {t}");
    }
}
