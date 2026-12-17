//! Time and accuracy of one growth-curve fit at realistic size [61 points x
//! 10 frames]. Run with: cargo run --release --example bench_fit
use hypoquantyl::kinematics::{fit_flf, flf, KinematicsParams};
use std::time::Instant;
fn main() {
    let truth = [1.6, 0.03, 120.0, 0.25];
    let x: Vec<f64> = (0..610).map(|i| (i % 61) as f64 * 6.0).collect();
    let v: Vec<f64> = flf(&x, &truth)
        .iter()
        .enumerate()
        .map(|(i, a)| a + 0.05 * ((i as f64) * 1.7).sin())
        .collect();
    let kp = KinematicsParams::default();
    let t = Instant::now();
    let p = fit_flf(&x, &v, &[1.0, 0.02, 150.0, 0.3], &kp);
    println!("fit {:?} in {:.3} s", p, t.elapsed().as_secs_f64());
}
