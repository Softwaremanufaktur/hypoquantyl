//! Preprocessing of the reference frames against MATLAB's crops.
//! cargo run --release --example check_prep
use hypoquantyl::matrix::Mat;
use hypoquantyl::models::Store;
use hypoquantyl::prep::*;
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("export");
    let rf = Store::open_named(&dir, "reference")?;
    let p = PrepParams::default();
    for f in rf.root["frames"].as_array().unwrap() {
        let get = |k: &str| rf.mat(&f[k]);
        let full = get("full")?;
        let bw = frame_mask(&full, 255.0);
        let seeds = find_seedlings(&bw, &p)?;
        println!(
            "frame {}: {} seedlings, fg {:.3}",
            f["frame"],
            seeds.len(),
            bw.data.iter().sum::<f64>() / bw.data.len() as f64
        );
        let Some(s) = seeds.first() else { continue };
        let c = crop_frame(&full, &bw, s, 20.0, 201)?;
        let show =
            |n: &str, a: &[f64], b: &Mat| println!("  {n}: rust {:?} matlab {:?}", a, b.data);
        show("gbox", &c.gbox, &get("gbox")?);
        show("ubox", &c.ubox, &get("ubox")?);
        show("lbox", &c.lbox, &get("lbox")?);
        let diff = |a: &Mat, b: &Mat| -> String {
            if (a.rows, a.cols) != (b.rows, b.cols) {
                return format!("size {}x{} vs {}x{}", a.rows, a.cols, b.rows, b.cols);
            }
            let m = a
                .data
                .iter()
                .zip(&b.data)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0, f64::max);
            let n = a.data.iter().zip(&b.data).filter(|(x, y)| x != y).count();
            format!("max diff {m:.3e}, {n} of {} differ", a.data.len())
        };
        println!("  simg {}", diff(&c.simg, &get("simg")?));
        println!("  uimg {}", diff(&c.uimg, &get("uimg")?));
        println!("  lmsk {}", diff(&c.lmsk, &get("lmsk")?));
        // The lower mask before resizing, from MATLAB's own gray crop: is
        // the threshold the same?
        // Same steps from MATLAB's boxes: threshold and resize alone
        let (gb, ub, lb) = (get("gbox")?.data, get("ubox")?.data, get("lbox")?.data);
        let bx = |v: &Vec<f64>| [v[0], v[1], v[2], v[3]];
        let simg = imcrop(&full, bx(&gb));
        println!("  [matlab boxes] simg {}", diff(&simg, &get("simg")?));
        let u = imresize(&imcrop(&simg, bx(&ub)), 201, 201);
        println!("  [matlab boxes] uimg {}", diff(&u, &get("uimg")?));
        let l = imresize_mask(&imcrop(&imcrop(&bw, bx(&gb)), bx(&lb)), 201, 201);
        println!("  [matlab boxes] lmsk {}", diff(&l, &get("lmsk")?));
        let lg = imresize(&imcrop(&simg, bx(&lb)), 201, 201);
        println!("  [matlab boxes] limg {}", diff(&lg, &get("limg")?));
        // Remapping MATLAB's segmentation with MATLAB's boxes
        let pts =
            |m: Mat| -> Vec<[f64; 2]> { (0..m.rows).map(|r| [m.get(r, 0), m.get(r, 1)]).collect() };
        let seg = &f["segment"];
        let (uc, um) = (
            pts(rf.mat(&seg["init"]["c"])?),
            pts(rf.mat(&seg["init"]["m"])?),
        );
        let (lc, lm) = (
            pts(rf.mat(&seg["lower"]["c"])?),
            pts(rf.mat(&seg["lower"]["m"])?),
        );
        let r = hypoquantyl::remap::remap(
            (simg.rows, simg.cols),
            (201, 201),
            (201, 201),
            bx(&gb),
            bx(&ub),
            bx(&lb),
            (&uc, &um),
            Some((&lc, &lm)),
            &[60, 15, 60, 15],
            151,
        )?;
        let cmp = |a: &[[f64; 2]], b: Mat| -> String {
            let b = pts(b);
            if a.len() != b.len() {
                return format!("{} vs {} points", a.len(), b.len());
            }
            let d = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (p[0] - q[0]).abs().max((p[1] - q[1]).abs()))
                .fold(0.0, f64::max);
            format!("max diff {d:.2e}")
        };
        println!(
            "  remap midline {} contour {}",
            cmp(&r.midline, get("midline")?),
            cmp(&r.contour, get("contour")?)
        );
        // Flip fix: the other direction's prediction, mirrored back, should
        // lie near init; mirroring twice gives the same curves back
        if seg["flp"].is_object() {
            let pred = |v: &serde_json::Value| -> anyhow::Result<hypoquantyl::upper::Prediction> {
                let z = rf.mat(&v["z"])?;
                Ok(hypoquantyl::upper::Prediction {
                    z: (0..z.rows)
                        .map(|r| std::array::from_fn(|k| z.get(r, k)))
                        .collect(),
                    c: pts(rf.mat(&v["c"])?),
                    m: pts(rf.mat(&v["m"])?),
                    b: pts(rf.mat(&v["b"])?),
                    g: 0.0,
                })
            };
            let (init, flp) = (pred(&seg["init"])?, pred(&seg["flp"])?);
            let sl = [60, 15, 60, 15];
            let back = hypoquantyl::flipfix::flip_prediction(&flp, &sl, 201)?;
            let twice = hypoquantyl::flipfix::flip_prediction(
                &hypoquantyl::flipfix::flip_prediction(&init, &sl, 201)?,
                &sl,
                201,
            )?;
            let mean = |a: &[[f64; 2]], b: &[[f64; 2]]| {
                a.iter()
                    .zip(b)
                    .map(|(p, q)| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt())
                    .sum::<f64>()
                    / a.len().max(1) as f64
            };
            println!(
                "  flip: mirrored flp to init mean {:.2} px; twice c {:.1e} m {:.1e}",
                mean(&back.c, &init.c),
                mean(&twice.c, &init.c),
                mean(&twice.m, &init.m)
            );
        }
        println!(
            "  anchors {:?} centroid {:?} area {}",
            s.anchors, s.centroid, s.area
        );
    }
    Ok(())
}
