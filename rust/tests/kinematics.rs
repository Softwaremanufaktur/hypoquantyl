//! Velocity and REGR from simulated tracking with a known velocity profile.

use hypoquantyl::curve::Curve;
use hypoquantyl::kinematics::{average, flf, process_seedling, KinematicsParams};
use hypoquantyl::tracking::{initial_pcts, Tracked};

/// A straight midline of length `len` [base at fraction 0, apex at 1] in
/// every frame; each point moves away from the apex by v(distance to apex).
fn simulate(
    truth: [f64; 4],
    len: f64,
    npairs: usize,
    npcts: usize,
) -> (Vec<Vec<Tracked>>, Vec<Curve>) {
    let mid: Vec<[f64; 2]> = (0..201)
        .map(|i| [300.0, 100.0 + len * i as f64 / 200.0])
        .collect();
    let curves: Vec<Curve> = (0..=npairs).map(|_| Curve::new(&mid).unwrap()).collect();
    let pcts = initial_pcts(npcts);
    let tracked = (0..npairs)
        .map(|_| {
            pcts.iter()
                .map(|&p| {
                    let ls = (1.0 - p) * len;
                    let lt = (ls + flf(&[ls], &truth)[0]).min(len);
                    let pt = 1.0 - lt / len;
                    Tracked {
                        pct: pt,
                        stretch: 1.0,
                        x: 300.0,
                        y: 100.0 + pt * len,
                    }
                })
                .collect()
        })
        .collect();
    (tracked, curves)
}

#[test]
fn recovers_velocity_profile() {
    let truth = [2.0, 0.03, 120.0, 0.25];
    let (tracked, curves) = simulate(truth, 600.0, 12, 61);
    let kp = KinematicsParams::default();
    let k = process_seedling(&tracked, &curves, &kp).unwrap();
    assert_eq!(k.fits.len(), 3); // 12 pairs, windows of 10
    assert_eq!((k.velocity.rows, k.velocity.cols), (1000, 3));

    // The fitted velocity matches the true profile along the midline. The
    // disk smoothing of the arc length grids blurs it a little.
    for (w, p) in k.fits.iter().enumerate() {
        for &l in &[50.0, 100.0, 150.0, 250.0, 400.0] {
            let (got, want) = (flf(&[l], p)[0], flf(&[l], &truth)[0]);
            assert!(
                (got - want).abs() < 0.05 * truth[0],
                "window {w}, L = {l}: {got} vs {want} [fit {p:?}]"
            );
        }
    }

    // REGR is the slope of the velocity map
    let v = k.velocity.col(0);
    let r = k.regr.col(0);
    assert!((r[500] - (v[501] - v[499]) / 2.0).abs() < 1e-12);
}

#[test]
fn averages_two_seedlings() {
    let kp = KinematicsParams::default();
    let (t1, c1) = simulate([2.0, 0.03, 120.0, 0.25], 600.0, 12, 61);
    let (t2, c2) = simulate([1.6, 0.03, 140.0, 0.25], 550.0, 12, 61);
    let k1 = process_seedling(&t1, &c1, &kp).unwrap();
    let k2 = process_seedling(&t2, &c2, &kp).unwrap();
    let s = average(&[&k1, &k2], &kp, None).unwrap();
    assert_eq!((s.uvel.rows, s.uvel.cols), (1000, 3));
    // Threshold: the shorter midline [550 px]; the disk smoothing also
    // averages the full length with its shorter neighbours, as in MATLAB
    assert!(s.lthr > 530.0 && s.lthr < 550.0, "lthr {}", s.lthr);
    for r in [100, 500, 900] {
        let m = (s.ivel[0].get(r, 0) + s.ivel[1].get(r, 0)) / 2.0;
        assert!((s.uvel.get(r, 0) - m).abs() < 1e-12);
        assert!(s.evel.get(r, 0) >= 0.0);
    }
}

#[test]
fn too_few_frames_is_an_error() {
    let (t, c) = simulate([2.0, 0.03, 120.0, 0.25], 600.0, 5, 61);
    let e = process_seedling(&t, &c, &KinematicsParams::default()).unwrap_err();
    assert!(e.to_string().contains("vrng"), "{e}");
}

#[test]
fn fit_stays_inside_bounds() {
    use hypoquantyl::kinematics::fit_flf;
    // Negative velocities cannot be fitted with vmax >= 0
    let x: Vec<f64> = (0..100).map(|i| i as f64 * 3.0).collect();
    let v = vec![-1.0; 100];
    let kp = KinematicsParams::default();
    let p = fit_flf(&x, &v, &[-1.4, 0.02, 98.0, 0.3], &kp);
    for i in 0..4 {
        assert!(p[i] >= kp.lb[i] && p[i] <= kp.ub[i], "{p:?}");
    }
}
