//! Upper segmentation against MATLAB, with the files export_for_rust.m
//! writes to rust/export. Skipped while that folder is missing. The midline
//! and the whole segmentation are checked once the export has the midline
//! models' training scores.

use hypoquantyl::image::Image;
use hypoquantyl::lower::{mask2clipped_with, LowerParams};
use hypoquantyl::midline::{Midline, MidlineParams};
use hypoquantyl::models::Store;
use hypoquantyl::upper::UpperModels;
use serde_json::Value;
use std::path::Path;

fn image(st: &Store, v: &Value) -> Image {
    let m = st.mat(v).unwrap();
    Image::from_col_major(m.rows, m.cols, m.data)
}

fn pts(st: &Store, v: &Value) -> Vec<[f64; 2]> {
    let m = st.mat(v).unwrap();
    (0..m.rows).map(|r| [m.get(r, 0), m.get(r, 1)]).collect()
}

fn maxdiff<const N: usize>(a: &[[f64; N]], b: &[[f64; N]]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(p, q)| (0..N).map(|k| (p[k] - q[k]).abs()).fold(0.0, f64::max))
        .fold(0.0, f64::max)
}

#[test]
fn upper_matches_matlab() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("export");
    if !dir.join("reference.json").exists() {
        eprintln!("rust/export not found: run export_for_rust.m in MATLAB to enable this test");
        return;
    }
    let st = Store::open(&dir).unwrap();
    let rf = Store::open_named(&dir, "reference").unwrap();
    let full = UpperModels::load(&st);
    if let Err(e) = &full {
        eprintln!("midline not checked: {e:#}");
    }
    let um = match full {
        Ok(u) => u,
        Err(_) => {
            let placeholder = Midline::Nate {
                seg_lengths: vec![53, 52, 53, 51],
                params: MidlineParams::default(),
            };
            UpperModels::load_with_midline(&st, Some(placeholder)).unwrap()
        }
    };
    let have_midline = !matches!(um.mline, Midline::Nate { .. })
        || st
            .hq("mline")
            .and_then(|h| h["text"].as_str())
            .is_some_and(|t| t.contains("nateMidline"));
    for f in rf.root["frames"].as_array().unwrap() {
        let frm = f["frame"].as_f64().unwrap();
        for side in ["original", "flipped"] {
            let u = &f["upper"][side];
            if u.get("error").is_some() {
                continue;
            }
            let input = image(&rf, &u["input"]);
            let img = image(&rf, &u["image"]);
            let dn = um
                .hist
                .apply(&input)
                .data
                .iter()
                .zip(&img.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let b = um.bvec(&img).unwrap();
            let bref = rf.vec(&u["bvec"]).unwrap();
            let z = um.zvec(&img, b).unwrap();
            let zm = rf.mat(&u["zvec"]).unwrap();
            let zref: Vec<[f64; 6]> = (0..zm.rows)
                .map(|r| std::array::from_fn(|k| zm.get(r, k)))
                .collect();
            // Contour from MATLAB's Z-vector, so the nets' rounding does not
            // carry over
            let c = um.contour(&img, &zref).unwrap();
            let cref = pts(&rf, &u["contour"]);
            let mref = pts(&rf, &u["mline"]);
            let g = um.score.score(&img, &mref).unwrap();
            let gref = rf.num(&u["score"]).unwrap();
            let (dz, dc) = (maxdiff(&z, &zref), maxdiff(&c, &cref));
            eprintln!(
                "frame {frm} {side}: hist {dn:.1e} bvec {:.1e} zvec {dz:.1e} contour {dc:.1e} score {g:.6} vs {gref:.6}",
                (b[0] - bref[0]).abs()
            );
            assert!(dn < 1e-9 && (b[0] - bref[0]).abs() < 1e-3 && dz < 1e-2 && dc < 1e-6);
            assert!((g - gref).abs() < 1e-6 * gref.abs().max(1.0));
            if have_midline {
                let m = um.mline.trace(&cref).unwrap();
                let dm = maxdiff(&m, &mref);
                eprintln!("frame {frm} {side}: midline {dm:.1e}");
                assert!(dm < 1e-6);
            }
        }
        if !have_midline {
            continue;
        }
        if let Some(s) = f.get("segment") {
            let uimg = image(&rf, &f["uimg"]);
            let r = um.segment(&uimg, None, true).unwrap();
            // A plain number in the JSON [or a matrix]
            let to_flip = s["toFlip"]
                .as_f64()
                .unwrap_or_else(|| rf.num(&s["toFlip"]).unwrap())
                != 0.0;
            assert_eq!(r.to_flip, to_flip, "frame {frm}: direction");
            let dc = maxdiff(&r.init.c, &pts(&rf, &s["init"]["c"]));
            let dm = maxdiff(&r.init.m, &pts(&rf, &s["init"]["m"]));
            eprintln!("frame {frm} segment: contour {dc:.1e} midline {dm:.1e}");
            assert!(dc < 0.05 && dm < 0.05);

            // Lower hypocotyl from the mask, with the same midline method
            let msk = rf.mat(&f["lmsk"]).unwrap();
            let lp = LowerParams {
                seg_lengths: um.seg_lengths.clone(),
                ..LowerParams::default()
            };
            let lo = mask2clipped_with(&msk, &lp, &um.mline).unwrap();
            let lc = maxdiff(&lo.contour, &pts(&rf, &s["lower"]["c"]));
            let lm = maxdiff(&lo.midline, &pts(&rf, &s["lower"]["m"]));
            eprintln!("frame {frm} lower: contour {lc:.1e} midline {lm:.1e}");
            assert!(lc < 1e-6 && lm < 1e-6);
        }
    }
}
