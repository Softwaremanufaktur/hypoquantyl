//! Midline tracing against the original `nateMidline` run in Octave.

use hypoquantyl::midline::{nate_midline, MidlineParams};

fn read(name: &str) -> Vec<[f64; 2]> {
    let path = format!("{}/tests/data/{}", env!("CARGO_MANIFEST_DIR"), name);
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            [v[0], v[1]]
        })
        .collect()
}

fn check(trc: &str, rf: &str) {
    let c = read(trc);
    let want = read(rf);
    let t = std::time::Instant::now();
    let got = nate_midline(&c, &[53, 52, 53, 51], &MidlineParams::default()).unwrap();
    eprintln!("{trc}: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(&want) {
        worst = worst.max((g[0] - w[0]).abs().max((g[1] - w[1]).abs()));
    }
    eprintln!("{trc}: largest difference {worst:.2e} px");
    assert!(worst < 1e-6, "got {:?}\nwant {:?}", got, want);
}

#[test]
fn straight_contour_matches_octave() {
    check("mid_trc.txt", "mid_ref.txt");
}

#[test]
fn curved_contour_matches_octave() {
    check("mid_trc2.txt", "mid_ref2.txt");
}
