//! Speed of tracking at HypoQuantyl's default settings on a synthetic frame
//! pair. Run with: cargo run --release --example bench_track

use hypoquantyl::curve::Curve;
use hypoquantyl::domain::disk;
use hypoquantyl::image::Image;
use hypoquantyl::tracking::{initial_pcts, track_pair, track_point, PairContext, TrackParams};
use std::time::Instant;

fn texture(r: f64, c: f64) -> f64 {
    128.0
        + 40.0 * (r * 0.071 + c * 0.023).sin() * (c * 0.051).cos()
        + 50.0 * (0.00021 * r * r + 0.0003 * c * c).sin()
}

fn main() {
    let (rows, cols) = (1000, 1000);
    let src = Image::from_fn(rows, cols, |r, c| texture(r as f64, c as f64));
    let trg = Image::from_fn(rows, cols, |r, c| texture(r as f64 - 4.0, c as f64));
    let mid: Vec<[f64; 2]> = (0..200)
        .map(|i| {
            [
                500.0 + 30.0 * (i as f64 / 60.0).sin(),
                150.0 + 3.5 * i as f64,
            ]
        })
        .collect();
    let (cs, ct) = (Curve::new(&mid).unwrap(), Curve::new(&mid).unwrap());
    let p = TrackParams::default();
    let dk = disk(p.dres);
    let pcts = initial_pcts(p.npcts);

    // One thread, one point at a time
    let ctx = PairContext {
        isrc: &src,
        itrg: &trg,
        src: &cs,
        trg: &ct,
        disk: &dk,
        params: &p,
    };
    let t = Instant::now();
    for &q in &pcts {
        track_point(&ctx, q).unwrap();
    }
    let one = t.elapsed().as_secs_f64();
    println!(
        "1 thread:  {} points in {:.3} s  ->  {:.1} ms per point",
        pcts.len(),
        one,
        1e3 * one / pcts.len() as f64
    );

    // All threads
    let t = Instant::now();
    let r = track_pair(&src, &trg, &cs, &ct, &pcts, &dk, &p).unwrap();
    let all = t.elapsed().as_secs_f64();
    // To check that a change leaves the results alone
    let sum: f64 = r.iter().map(|t| t.pct + t.stretch + t.x + t.y).sum();
    println!("checksum {sum:.15e}");
    println!(
        "{} threads: {} points in {:.3} s  ->  one frame pair",
        rayon::current_num_threads(),
        pcts.len(),
        all
    );
}
