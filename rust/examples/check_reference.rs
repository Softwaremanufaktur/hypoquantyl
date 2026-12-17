//! Step-by-step comparison with the MATLAB reference in rust/export.
//! cargo run --release --example check_reference [frame] [original|flipped]

use hypoquantyl::image::Image;
use hypoquantyl::matrix::Mat;
use hypoquantyl::midline::{Midline, MidlineParams};
use hypoquantyl::models::Store;
use hypoquantyl::upper::{Step, UpperModels};
use serde_json::Value;
use std::path::Path;

fn worst(a: &[f64], m: &Mat) -> f64 {
    if a.len() != m.data.len() {
        return f64::INFINITY;
    }
    a.iter()
        .zip(&m.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Column-major values of rows of N
fn cm<const N: usize>(v: &[[f64; N]]) -> Vec<f64> {
    (0..N).flat_map(|k| v.iter().map(move |r| r[k])).collect()
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let frame: usize = args.get(1).map_or(1, |a| a.parse().unwrap());
    let side = args.get(2).map_or("original", |s| s.as_str()).to_string();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("export");
    let st = Store::open(&dir)?;
    let rf = Store::open_named(&dir, "reference")?;
    let placeholder = Midline::Nate {
        seg_lengths: vec![60, 15, 60, 15],
        params: MidlineParams::default(),
    };
    let um = match UpperModels::load(&st) {
        Ok(u) => u,
        Err(e) => {
            println!("[full load failed: {e:#}]\n[using a placeholder midline]");
            UpperModels::load_with_midline(&st, Some(placeholder))?
        }
    };
    println!(
        "nsegs {} nsplt {} npx {} npy {} npw {} fix {:?} shapes {}",
        um.nsegs,
        um.nsplt,
        um.npx,
        um.npy,
        um.npw,
        um.fix,
        um.shapes.len()
    );
    let f: &Value = &rf.root["frames"][frame - 1];
    let u = &f["upper"][side.as_str()];
    let im = |v: &Value| -> anyhow::Result<Image> {
        let m = rf.mat(v)?;
        Ok(Image::from_col_major(m.rows, m.cols, m.data))
    };
    let input = im(&u["input"])?;
    let img = im(&u["image"])?;
    let norm = um.hist.apply(&input);
    println!(
        "histogram normalization: {:.2e}",
        worst(&norm.data, &rf.mat(&u["image"])?)
    );

    let t = std::time::Instant::now();
    let b = um.bvec(&img)?;
    println!(
        "bvec {:?} vs {:?} [{:.0} ms]",
        b,
        rf.vec(&u["bvec"])?,
        t.elapsed().as_secs_f64() * 1e3
    );
    let t = std::time::Instant::now();
    let z = um.zvec(&img, b)?;
    println!(
        "zvec: {:.2e} [{:.0} ms]",
        worst(&cm(&z), &rf.mat(&u["zvec"])?),
        t.elapsed().as_secs_f64() * 1e3
    );

    // Contour from MATLAB's Z-vector, so the nets' rounding does not carry over
    let zref: Vec<[f64; 6]> = {
        let m = rf.mat(&u["zvec"])?;
        (0..m.rows)
            .map(|r| std::array::from_fn(|k| m.get(r, k)))
            .collect()
    };
    let mut steps: Vec<Step> = Vec::new();
    let t = std::time::Instant::now();
    let c = um.contour_traced(&img, &zref, Some(&mut steps))?;
    let tc = t.elapsed().as_secs_f64();
    let its = u["iterations"].as_array().unwrap();
    for (i, (s, r)) in steps.iter().zip(its).enumerate() {
        let p = |k: &str| rf.mat(&r[k]).unwrap();
        let pr: Vec<f64> = {
            let n = s.projected.len();
            let k = s.projected[0].len();
            (0..k)
                .flat_map(|j| (0..n).map(move |e| (e, j)))
                .map(|(e, j)| s.projected[e][j])
                .collect()
        };
        let dv = p("dvec");
        let d2: Vec<f64> = (0..2)
            .flat_map(|k| s.dvec.iter().map(move |r| r[k]))
            .collect();
        println!("iter {:2}: zvec {:.1e} proj {:.1e} dvec {:.1e} targets {:.1e} whole {:.1e} local {:.1e}", i + 1,
            worst(&cm(&s.zvec), &p("zvec")), worst(&pr, &p("projected")), if dv.cols == 2 { worst(&d2, &dv) } else { worst(&cm(&s.dvec), &dv) },
            worst(&cm(&s.targets), &p("targets")), worst(&cm(&s.whole), &p("whole")), worst(&cm(&s.local), &p("local")));
    }
    println!(
        "contour: {:.2e} [{:.0} ms]",
        worst(&cm(&c), &rf.mat(&u["contour"])?),
        tc * 1e3
    );
    let mref: Vec<[f64; 2]> = {
        let m = rf.mat(&u["mline"])?;
        (0..m.rows).map(|r| [m.get(r, 0), m.get(r, 1)]).collect()
    };
    match um.mline.trace(&c) {
        Ok(m) => println!("midline: {:.2e}", worst(&cm(&m), &rf.mat(&u["mline"])?)),
        Err(e) => println!("midline: {e:#}"),
    }
    let g = um.score.score(&img, &mref)?;
    println!(
        "score on MATLAB's midline: {g:.6} vs {:.6}",
        rf.num(&u["score"])?
    );
    Ok(())
}
