//! Where the time of one upper prediction goes, on the exported models.
//! RAYON_NUM_THREADS=1 cargo run --release --example bench_segment

use hypoquantyl::contour::*;
use hypoquantyl::image::Image;
use hypoquantyl::models::Store;
use hypoquantyl::upper::UpperModels;
use std::path::Path;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("export");
    let t = Instant::now();
    let st = Store::open(&dir)?;
    let um = UpperModels::load(&st)?;
    println!("load models: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let rf = Store::open_named(&dir, "reference")?;
    let m = rf.mat(&rf.root["frames"][0]["upper"]["original"]["image"])?;
    let img = Image::from_col_major(m.rows, m.cols, m.data);
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let b = um.bvec(&img)?;
    println!("bvec: {:.1} ms", ms(t));
    let t = Instant::now();
    let z = um.zvec(&img, b)?;
    println!("zvec [10 CNNs]: {:.1} ms", ms(t));

    let t = Instant::now();
    let pimg = PaddedImage::new(&img);
    println!("padded image: {:.1} ms", ms(t));
    let t = Instant::now();
    let p = sample_core_patches(&pimg, &z, &um.shapes);
    println!("patches [{}x{}]: {:.1} ms", p.rows, p.cols, ms(t));
    let t = Instant::now();
    let mut s = 0.0;
    for e in 0..p.rows {
        let row: Vec<f64> = (0..p.cols).map(|j| p.get(e, j)).collect();
        s += um.pdp[0].scores(&row, um.pdp[0].eig.cols)[0];
    }
    println!("projection: {:.1} ms [{s:.1}]", ms(t));
    let t = Instant::now();
    let c = um.contour(&img, &z)?;
    println!("contour [15 iterations]: {:.1} ms", ms(t));
    let t = Instant::now();
    let ml = um.mline.trace(&c)?;
    println!("midline: {:.2} ms", ms(t));
    let t = Instant::now();
    let g = um.score.score(&img, &ml)?;
    println!("score: {:.2} ms [{g:.3}]", ms(t));
    let t = Instant::now();
    let r = um.segment(&img, None, true)?;
    println!(
        "whole frame [both directions]: {:.1} ms [flip {}]",
        ms(t),
        r.to_flip
    );
    Ok(())
}
