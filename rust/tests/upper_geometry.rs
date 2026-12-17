//! Upper segmentation geometry against the original MATLAB functions run in
//! Octave [with the original ba_interp2 MEX compiled for Octave].

use hypoquantyl::contour::*;
use hypoquantyl::image::Image;
use hypoquantyl::matrix::Mat;
use hypoquantyl::midline::{nate_midline, MidlineParams};

fn mat(name: &str) -> Mat {
    let path = format!("{}/tests/data/up_{}.txt", env!("CARGO_MANIFEST_DIR"), name);
    let s = std::fs::read_to_string(path).unwrap();
    let mut it = s.split_whitespace();
    let rows: usize = it.next().unwrap().parse().unwrap();
    let cols: usize = it.next().unwrap().parse().unwrap();
    let data: Vec<f64> = it.map(|v| v.parse().unwrap()).collect();
    assert_eq!(data.len(), rows * cols);
    Mat { rows, cols, data }
}

fn rows<const N: usize>(m: &Mat) -> Vec<[f64; N]> {
    assert_eq!(m.cols, N);
    (0..m.rows)
        .map(|r| std::array::from_fn(|c| m.get(r, c)))
        .collect()
}

fn pca(e: &str, m: &str) -> Pca {
    Pca {
        eig: mat(e),
        mean: mat(m).data,
    }
}

fn close<const N: usize>(what: &str, got: &[[f64; N]], want: &Mat, tol: f64) {
    let w = rows::<N>(want);
    assert_eq!(got.len(), w.len(), "{what}: rows");
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(&w) {
        for k in 0..N {
            worst = worst.max((g[k] - w[k]).abs());
        }
    }
    eprintln!("{what}: largest difference {worst:.1e}");
    assert!(worst <= tol, "{what}: {worst}");
}

#[test]
fn geometry_matches_octave() {
    let im = mat("img");
    let img = Image::from_col_major(im.rows, im.cols, im.data.clone());
    let c: Vec<[f64; 2]> = rows(&mat("contour"));

    let z = contour2corestructure(&c, 25);
    close("contour2corestructure", &z, &mat("z"), 1e-12);

    // Patches for every 20th Z-vector row
    let shapes = setup_shapes(&[2, 3, 4], &[0.5, 1.5]).unwrap();
    let zs: Vec<ZRow> = z.iter().step_by(20).copied().collect();
    let pimg = PaddedImage::new(&img);
    let p = sample_core_patches(&pimg, &zs, &shapes);
    let want = mat("patches");
    assert_eq!((p.rows, p.cols), (want.rows, want.cols));
    let worst = p
        .data
        .iter()
        .zip(&want.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("patches: largest difference {worst:.1e}");
    assert!(worst < 1e-9);

    let d: Vec<[f64; 3]> = rows(&mat("dvec"));
    let t = compute_targets(&d, &z);
    close("computeTargets", &t, &mat("targets"), 1e-12);

    let ws = whole_smoothing(&t, &pca("pdx_e", "pdx_m"), &pca("pdy_e", "pdy_m"), 5, 6);
    close("wholeSmoothing", &ws, &mat("whole"), 1e-9);

    let ls = local_smoothing(&ws, 13, &pca("pdw_e", "pdw_m"), 4);
    close("localSmoothing", &ls, &mat("local"), 1e-9);

    let pt = prepare_targets(&ls, 13);
    close("prepareTargets", &pt, &mat("prepared"), 1e-9);

    let xy: Vec<[f64; 2]> = pt.iter().map(|p| [p[0], p[1]]).collect();
    close(
        "curve2framebundle",
        &curve2framebundle(&xy),
        &mat("framebundle"),
        1e-12,
    );

    let m = nate_midline(&c, &[53, 52, 53, 51], &MidlineParams::default()).unwrap();
    close("nateMidline", &m, &mat("mline"), 1e-4);
    // Strip on the reference midline, so only the sampling is compared
    let mref: Vec<[f64; 2]> = rows(&mat("mline"));
    let s = straightened_patch(&img, &mref, 20);
    let want = mat("strip");
    assert_eq!((s.rows, s.cols), (want.rows, want.cols));
    let worst = s
        .data
        .iter()
        .zip(&want.data)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    eprintln!("getStraightenedMask: largest difference {worst:.1e}");
    assert!(worst < 1e-9);

    close(
        "flipAndSlide",
        &flip_and_slide(&c, &[53, 52, 53, 51], 101).unwrap(),
        &mat("flipc"),
        1e-12,
    );
    close("flipLine", &flip_line(&mref, 101), &mat("flipm"), 1e-12);

    // Z-vector from PCA output: 'rev' reshaping and normals
    let zp = mat("zprep").data;
    let n = 209;
    let mm: Vec<[f64; 2]> = (0..n).map(|i| [zp[i], zp[2 * n + i]]).collect();
    let tt: Vec<[f64; 2]> = (0..n).map(|i| [zp[n + i], zp[3 * n + i]]).collect();
    close(
        "addNormalVector",
        &add_normal_vector(&mm, &tt),
        &mat("znorm"),
        1e-12,
    );
}
