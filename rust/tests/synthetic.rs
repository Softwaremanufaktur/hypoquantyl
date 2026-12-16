//! End-to-end tracking on images where the true motion is known.

use hypoquantyl::image::Image;
use hypoquantyl::tracking::{track_seedling, TrackParams};

/// Smooth random blobs, like cell texture: no repeats, so one best match
fn texture(r: f64, c: f64) -> f64 {
    let mut seed: u64 = 12345;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut v = 60.0;
    for _ in 0..400 {
        let (br, bc, a, w) = (
            rnd() * 320.0 - 10.0,
            rnd() * 200.0,
            rnd() * 120.0 - 40.0,
            3.0 + rnd() * 6.0,
        );
        let d2 = (r - br).powi(2) + (c - bc).powi(2);
        v += a * (-d2 / (2.0 * w * w)).exp();
    }
    v
}

fn vertical_midline(y0: f64, y1: f64, n: usize) -> Vec<[f64; 2]> {
    (0..n)
        .map(|i| [100.0, y0 + (y1 - y0) * i as f64 / (n - 1) as f64])
        .collect()
}

#[test]
fn finds_a_known_shift() {
    let shift = 5.0; // texture moves 5 rows down the midline
    let src = Image::from_fn(300, 200, |r, c| texture(r as f64, c as f64));
    let trg = Image::from_fn(300, 200, |r, c| texture(r as f64 - shift, c as f64));
    let mid = vertical_midline(50.0, 250.0, 101);
    let params = TrackParams {
        npcts: 11,
        dres: 60,
        ..Default::default()
    };

    let imgs = [src, trg];
    let f = track_seedling(
        |i| Ok(imgs[i].clone()),
        &[mid.clone(), mid],
        &params,
        |_| {},
    )
    .unwrap();
    assert_eq!(f.len(), 1);
    assert_eq!(f[0].len(), 11);

    // Interior points: the patch must fit on the image and the shift must be
    // inside the search window
    for (k, t) in f[0].iter().enumerate().skip(1).take(9) {
        let p = k as f64 / 10.0;
        let want = p + shift / 200.0;
        eprintln!(
            "point {k}: tracked {:.5} want {want:.5} stretch {:.4}",
            t.pct, t.stretch
        );
        assert!(
            (t.pct - want).abs() < 2e-3,
            "point {k}: tracked {} want {want}",
            t.pct
        );
        assert!(
            (t.stretch - 1.0).abs() < 0.02,
            "point {k}: stretch {}",
            t.stretch
        );
        assert!((t.y - (50.0 + want * 200.0)).abs() < 0.5 && (t.x - 100.0).abs() < 1e-9);
    }
}

#[test]
fn lagrangian_mode_runs() {
    let imgs: Vec<Image> = (0..3)
        .map(|k| {
            Image::from_fn(300, 200, |r, c| {
                texture(r as f64 - 3.0 * k as f64, c as f64)
            })
        })
        .collect();
    let mid = vertical_midline(50.0, 250.0, 101);
    let params = TrackParams {
        npcts: 5,
        dres: 40,
        eul: false,
        ..Default::default()
    };
    let f = track_seedling(|i| Ok(imgs[i].clone()), &vec![mid; 3], &params, |_| {}).unwrap();
    assert_eq!(f.len(), 2);
    // The middle point moves 3 rows per frame: 0.5 -> 0.515 -> 0.53
    assert!((f[0][2].pct - 0.515).abs() < 2e-3, "{:?}", f[0][2]);
    assert!((f[1][2].pct - 0.53).abs() < 2e-3, "{:?}", f[1][2]);
}
