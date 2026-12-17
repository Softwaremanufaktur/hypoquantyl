//! Upper segmentation against MATLAB, with the files export_for_rust.m
//! writes to rust/export. Skipped while that folder is missing.

use hypoquantyl::image::Image;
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

fn maxdiff(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(b)
        .map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()))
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
    let um = UpperModels::load(&st).unwrap();
    let frames = rf.root["frames"].as_array().unwrap();
    for f in frames {
        let frm = f["frame"].as_f64().unwrap();
        for side in ["original", "flipped"] {
            let u = &f["upper"][side];
            if u.get("error").is_some() {
                continue;
            }
            let img = image(&rf, &u["image"]);
            let p = um.predict(&img).unwrap();
            let bz = rf.mat(&u["zvec"]).unwrap();
            let dz =
                p.z.iter()
                    .enumerate()
                    .map(|(i, r)| {
                        (0..6)
                            .map(|j| (r[j] - bz.get(i, j)).abs())
                            .fold(0.0, f64::max)
                    })
                    .fold(0.0, f64::max);
            let dc = maxdiff(&p.c, &pts(&rf, &u["contour"]));
            let dm = maxdiff(&p.m, &pts(&rf, &u["mline"]));
            let g = rf.num(&u["score"]).unwrap();
            eprintln!(
                "frame {frm} {side}: zvec {dz:.2e} contour {dc:.2e} midline {dm:.2e} score {:.4} vs {g:.4}",
                p.g
            );
            assert!(
                dz < 0.05 && dc < 0.5 && dm < 0.5,
                "frame {frm} {side} differs"
            );
            assert!((p.g - g).abs() < 0.05 * g.abs().max(1.0));
        }
        if let Some(s) = f.get("segment") {
            let uimg = image(&rf, &f["uimg"]);
            let r = um.segment(&uimg, None, true).unwrap();
            let to_flip = rf.num(&s["toFlip"]).unwrap() != 0.0;
            eprintln!("frame {frm}: flip {} vs {to_flip}", r.to_flip);
            assert_eq!(r.to_flip, to_flip);
            let dc = maxdiff(&r.init.c, &pts(&rf, &s["init"]["c"]));
            let dm = maxdiff(&r.init.m, &pts(&rf, &s["init"]["m"]));
            eprintln!("frame {frm} segment: contour {dc:.2e} midline {dm:.2e}");
            assert!(dc < 0.5 && dm < 0.5);
        }
    }
}
