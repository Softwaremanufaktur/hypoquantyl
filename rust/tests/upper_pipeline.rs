//! The whole upper pipeline on small stand-in models, written in the format
//! export_for_rust.m uses. The networks return constants, so the result is
//! known: the contour follows the Z-vector the PCA gives.

use hypoquantyl::contour::{contour2corestructure, ZRow};
use hypoquantyl::image::Image;
use hypoquantyl::matrix::Mat;
use hypoquantyl::models::Store;
use hypoquantyl::segment::{read_segment_job, run_segment_job};
use hypoquantyl::upper::UpperModels;
use serde_json::{json, Value};

fn mat(name: &str) -> Mat {
    let path = format!("{}/tests/data/up_{}.txt", env!("CARGO_MANIFEST_DIR"), name);
    let s = std::fs::read_to_string(path).unwrap();
    let mut it = s.split_whitespace();
    let rows: usize = it.next().unwrap().parse().unwrap();
    let cols: usize = it.next().unwrap().parse().unwrap();
    Mat {
        rows,
        cols,
        data: it.map(|v| v.parse().unwrap()).collect(),
    }
}

struct Bin(Vec<f64>);

impl Bin {
    fn m(&mut self, size: &[usize], data: Vec<f64>) -> Value {
        assert_eq!(size.iter().product::<usize>(), data.len());
        let off = self.0.len();
        self.0.extend(data);
        json!({"type": "mat", "size": size, "offset": off, "value": []})
    }
    fn n(&mut self, x: f64) -> Value {
        self.m(&[1, 1], vec![x])
    }
    /// Network that ignores the image and returns `out`.
    fn constant_cnn(&mut self, h: usize, w: usize, out: &[f64]) -> Value {
        json!({"type": "cnn", "layers": [
            {"type": "input", "inputSize": [h, w, 1], "normalization": "none"},
            {"type": "fc", "weights": self.m(&[out.len(), h * w], vec![0.0; out.len() * h * w]),
             "bias": self.m(&[out.len(), 1], out.to_vec())},
            {"type": "regression"}
        ]})
    }
    fn pca(&mut self, eig: Mat, mean: Vec<f64>, k: usize) -> Value {
        let n = mean.len();
        json!({"type": "pca", "numberOfPCs": k, "inputSize": [100, n],
               "eigVecs": self.m(&[eig.rows, eig.cols], eig.data),
               "meanVals": self.m(&[1, n], mean)})
    }
}

/// Stand-in models [JSON and numbers], the Z-vector they give and the image.
fn stand_in() -> (Value, Vec<f64>, Vec<ZRow>, Image) {
    let im = mat("img");
    let img = Image::from_col_major(im.rows, im.cols, im.data.clone());
    let isz = img.rows;
    let mut b = Bin(Vec::new());

    // Z-vector the PCA returns: the core structure of the reference contour,
    // relative to the B-vector [bx, isz - 5]
    let c: Vec<[f64; 2]> = {
        let m = mat("contour");
        (0..m.rows).map(|r| [m.get(r, 0), m.get(r, 1)]).collect()
    };
    let z = contour2corestructure(&c, 25);
    let n = z.len();
    let bx = 50.0;
    let by = isz as f64 - 5.0;
    let mut zp = vec![0.0; 4 * n];
    for (i, r) in z.iter().enumerate() {
        zp[i] = r[0] - bx;
        zp[n + i] = r[2];
        zp[2 * n + i] = r[1] - by;
        zp[3 * n + i] = r[3];
    }

    let shp = 4500; // patch values for myShps [2 3 4] and zoomLvl [0.5 1.5]
    let nb = b.constant_cnn(11, isz, &[bx]);
    let nz1 = b.constant_cnn(isz, isz, &[0.0]);
    let nz2 = b.constant_cnn(isz, isz, &[0.0]);
    let pz = b.pca(Mat::zeros(4 * n, 2), zp, 2);
    let nd = json!({"type": "fitnet", "chain": true, "input": [], "output": [], "layers": [
        {"weights": b.m(&[2, 1], vec![0.0, 0.0]), "bias": b.m(&[2, 1], vec![0.0, 0.0]), "transfer": "purelin"}
    ]});
    let pdp = json!({"type": "struct",
        "EigVecs": {"type": "cell", "size": [1, 1], "items": [b.m(&[shp, 1], vec![0.0; shp])]},
        "MeanVals": {"type": "cell", "size": [1, 1], "items": [b.m(&[1, shp], vec![0.0; shp])]}});
    // Smoothing with every PC changes nothing, so the contour is known
    let eye = |n: usize| Mat::from_fn(n, n, |r, c| if r == c { 1.0 } else { 0.0 });
    let pdx = b.pca(eye(209), vec![0.0; 209], 209);
    let pdy = b.pca(eye(209), vec![0.0; 209], 209);
    // Local smoothing with every PC keeps the windows as they are
    let pdw = b.pca(eye(26), vec![0.0; 26], 26);
    let mscore = {
        let psz = 20;
        let w = 50 * 2 * psz;
        json!({"type": "handle", "text": "@(i,m)mgrade(mcnv(msample(i,m)))", "workspace": {
            "msample": {"type": "handle", "text": "@(i,m)sampleMidline(i,m,0,psz,'full')",
                        "workspace": {"psz": b.n(psz as f64)}},
            "mcnv": {"type": "handle", "text": "@(m)pcaProject(m,mvecs,mmns)", "workspace": {
                "mvecs": b.m(&[w, 1], vec![0.0; w]), "mmns": b.m(&[1, w], vec![0.0; w])}},
            "mgrade": {"type": "handle", "text": "@(x)-log(mvksdensity(z,x.*(zs.^-1),'bandwidth',bwid))",
                "workspace": {"z": b.m(&[3, 1], vec![0.0, 1.0, -1.0]), "zs": b.n(1.0), "bwid": b.n(0.5)}}
        }})
    };
    let slens = b.m(&[1, 4], vec![53.0, 52.0, 53.0, 51.0]);
    let root = json!({"version": 1, "hq": {
        "Nb": nb, "Nz": {"type": "struct", "N1": nz1, "N2": nz2}, "pz": pz,
        "Nd": {"type": "struct", "N1": nd},
        "bpredict": {"type": "handle", "text": "@(i,z,r)predictBvectorFromImage(i,Nb,z,r)",
                     "workspace": {"Nb": {"type": "ref", "name": "Nb"}}},
        "zpredict": {"type": "handle", "text": "@(i,r)predictZvectorFromImage(i,Nz,pz,r)",
                     "workspace": {"Nz": {"type": "ref", "name": "Nz"}, "pz": {"type": "ref", "name": "pz"}}},
        "cpredict": {"type": "handle", "text": "@(i,zs)displacementWindowPredictor(...)", "workspace": {
            "Nd": {"type": "ref", "name": "Nd"}, "pdp": pdp, "pdx": pdx, "pdy": pdy, "pdw": pdw,
            "npxy": b.m(&[0, 0], vec![]), "npw": b.m(&[0, 0], vec![]), "toFix": b.n(0.0),
            "myShps": b.m(&[1, 3], vec![2.0, 3.0, 4.0]), "zoomLvl": b.m(&[1, 2], vec![0.5, 1.5])}},
        "mline": {"type": "handle", "text": "@(c)nateMidline(c,seg_lengths,rho,edg,res,mpts)", "workspace": {
            "seg_lengths": slens, "rho": b.n(5.0), "edg": b.n(3.0), "res": b.n(0.1), "mpts": b.n(50.0)}},
        "mscore": mscore,
        "href": b.m(&[0, 0], vec![])
    }});

    (root, b.0, z, img)
}

#[test]
fn stand_in_models_give_the_expected_contour() {
    let (root, bin, z, img) = stand_in();
    let isz = img.rows;
    let st = Store::from_parts(root, bin);
    let um = UpperModels::load(&st).unwrap();
    assert_eq!(
        (um.nsegs, um.nsplt, um.npx, um.npy, um.npw),
        (209, 13, 209, 209, 26)
    );

    let p = um.predict(&img).unwrap();
    // The Z-vector comes back where it was taken from
    let dz =
        p.z.iter()
            .zip(&z)
            .map(|(a, b)| (0..6).map(|k| (a[k] - b[k]).abs()).fold(0.0, f64::max))
            .fold(0.0, f64::max);
    assert!(dz < 1e-9, "zvec {dz}");
    // Zero displacements put the contour on the core structure's midpoints
    assert_eq!(p.c.len(), 210);
    assert_eq!(p.c[0], p.c[209]);
    // [the start point moves with localSmoothing's circshift]
    let dc =
        p.c.iter()
            .map(|a| {
                z.iter()
                    .map(|b| (a[0] - b[0]).hypot(a[1] - b[1]))
                    .fold(f64::INFINITY, f64::min)
            })
            .fold(0.0, f64::max);
    eprintln!("contour vs midpoints: {dc:.1e} px");
    assert!(dc < 1e-9);
    assert_eq!(p.m.len(), 50);
    assert_eq!(p.b, vec![p.m[0]]);
    assert!(p.g.is_finite());

    // Whole segmentation: same image both ways gives finite results and the
    // flipped result lands back on the original image
    let r = um.segment(&img, None, true).unwrap();
    assert!(r.init.g.is_finite() && r.flp.is_some());
    assert_eq!(r.init.c.len(), 210);
    let f = um.segment(&img, Some(true), false).unwrap();
    assert!(f.to_flip && f.flp.is_none());
    assert!(f
        .init
        .c
        .iter()
        .all(|q| q[0] > -10.0 && q[0] < isz as f64 + 10.0));
}

/// `hq segment` job on disk: two frames, the second without a lower mask.
#[test]
fn segment_job_runs_end_to_end() {
    let (root, bin, _, img) = stand_in();
    let dir = std::env::temp_dir().join(format!("hq_segment_test_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("export")).unwrap();
    let wbin = |path: std::path::PathBuf, v: &[f64]| {
        std::fs::write(
            path,
            v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
        )
        .unwrap()
    };
    std::fs::write(dir.join("export/models.json"), root.to_string()).unwrap();
    wbin(dir.join("export/models.bin"), &bin);
    // HQ_STANDIN_DIR=<folder> keeps a copy, to try the MATLAB side with it
    if let Ok(keep) = std::env::var("HQ_STANDIN_DIR") {
        std::fs::create_dir_all(&keep).unwrap();
        std::fs::write(format!("{keep}/models.json"), root.to_string()).unwrap();
        wbin(format!("{keep}/models.bin").into(), &bin);
    }

    let msk = {
        let path = format!("{}/tests/data/low_msk1.txt", env!("CARGO_MANIFEST_DIR"));
        let rows: Vec<Vec<f64>> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect())
            .collect();
        Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
    };
    let mut data = img.data.clone();
    data.extend(&msk.data);
    wbin(dir.join("images.bin"), &data);
    let n = img.data.len();
    let job = json!({"models": "export", "data": "images.bin",
    "params": {"keep_both": true, "flp": null, "nopts": 0, "dsz": 5, "smth": 5, "npts": 151},
    "frames": [
        {"upper": {"rows": img.rows, "cols": img.cols, "offset": 0},
         "lower": {"rows": msk.rows, "cols": msk.cols, "offset": n}},
        {"upper": {"rows": img.rows, "cols": img.cols, "offset": 0}, "lower": null}
    ]});
    std::fs::write(dir.join("job.json"), job.to_string()).unwrap();

    let job = read_segment_job(&dir.join("job.json")).unwrap();
    let r = run_segment_job(&job, &|_| {}).unwrap();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(r.frames.len(), 2);
    for f in &r.frames {
        assert!(f.upper.error.is_none(), "{:?}", f.upper.error);
        assert_eq!(f.upper.init.as_ref().unwrap().c.len(), 210);
        assert!(f.upper.flp.is_some());
    }
    assert!(
        r.frames[0].lower.error.is_none(),
        "{:?}",
        r.frames[0].lower.error
    );
    assert_eq!(r.frames[0].lower.m.len(), 50);
    assert!(r.frames[1].lower.error.is_some());
    // Same JSON shape MATLAB reads
    let txt = serde_json::to_string(&r).unwrap();
    assert!(txt.contains("\"to_flip\""));
}
