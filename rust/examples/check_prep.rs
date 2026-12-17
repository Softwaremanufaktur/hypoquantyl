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
        println!(
            "  anchors {:?} centroid {:?} area {}",
            s.anchors, s.centroid, s.area
        );
    }
    Ok(())
}
