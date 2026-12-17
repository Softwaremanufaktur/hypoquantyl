//! Files `hq run` writes for each genotype:
//!
//! - `velocity_regr.png`: the figure of show_results.m
//! - `velocity.csv`, `regr.csv` and their standard errors
//!   `velocity_sem.csv`, `regr_sem.csv`: the average maps in mm / h and
//!   % / h, a row per distance from the apex, a column per hour
//! - `lengths.csv`: midline length of each seedling in each frame [mm]
//! - `results.json` + `results.bin`: everything else [boxes, midlines,
//!   contours, tracked points, fits, maps per seedling], in the format of
//!   export_for_rust.m: numbers sit in the .bin file [float64,
//!   little-endian, column by column] and the JSON gives their size and
//!   offset. `hqReadResults.m` reads both into MATLAB.

use crate::config::Config;
use crate::kinematics::Units;
use crate::matrix::Mat;
use crate::pipeline::{GenotypeResult, Steps};
use crate::plot::{figure, Axes, Panel};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Numbers for the .bin file; `mat` gives the JSON that points at them.
#[derive(Default)]
struct Bin {
    data: Vec<f64>,
}

impl Bin {
    fn nd(&mut self, size: &[usize], vals: impl IntoIterator<Item = f64>) -> Value {
        let off = self.data.len();
        self.data.extend(vals);
        debug_assert_eq!(self.data.len() - off, size.iter().product::<usize>());
        json!({"type": "mat", "size": size, "offset": off})
    }

    fn mat(&mut self, m: &Mat) -> Value {
        self.nd(&[m.rows, m.cols], m.data.iter().copied())
    }

    /// Points as an n x 2 matrix.
    fn pts(&mut self, p: &[[f64; 2]]) -> Value {
        self.nd(
            &[p.len(), 2],
            p.iter().map(|q| q[0]).chain(p.iter().map(|q| q[1])),
        )
    }

    /// Same-sized point lists as an n x 2 x k array.
    fn pts3(&mut self, ps: &[&[[f64; 2]]]) -> Value {
        let n = ps.first().map_or(0, |p| p.len());
        if ps.iter().any(|p| p.len() != n) {
            return Value::Null;
        }
        let mut v = Vec::with_capacity(n * 2 * ps.len());
        for p in ps {
            v.extend(p.iter().map(|q| q[0]));
            v.extend(p.iter().map(|q| q[1]));
        }
        self.nd(&[n, 2, ps.len()], v)
    }

    fn save(&self, path: &Path) -> Result<()> {
        let raw: Vec<u8> = self.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, raw).with_context(|| format!("could not write {}", path.display()))
    }
}

/// Midline length [pixels].
fn arc_length(p: &[[f64; 2]]) -> f64 {
    p.windows(2)
        .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
        .sum()
}

fn map(m: &Mat, f: impl Fn(f64) -> f64) -> Mat {
    Mat {
        rows: m.rows,
        cols: m.cols,
        data: m.data.iter().map(|&v| f(v)).collect(),
    }
}

/// Distance from the apex of each map row [mm] and hours of each column.
fn axes(rows: usize, cols: usize, lthr: f64, u: &Units) -> (Vec<f64>, Vec<f64>) {
    let lmm = lthr / u.pix_per_mm;
    let d = (0..rows)
        .map(|r| lmm * r as f64 / (rows - 1).max(1) as f64)
        .collect();
    let h = (1..=cols).map(|c| c as f64 * u.frm_per_hr).collect();
    (d, h)
}

fn write_map_csv(path: &Path, m: &Mat, dist: &[f64], hours: &[f64]) -> Result<()> {
    let mut s = String::from("distance_mm");
    for h in hours {
        write!(s, ",{h:.4}").unwrap();
    }
    s.push('\n');
    for r in 0..m.rows {
        write!(s, "{:.6}", dist[r]).unwrap();
        for c in 0..m.cols {
            write!(s, ",{:.8e}", m.get(r, c)).unwrap();
        }
        s.push('\n');
    }
    std::fs::write(path, s).with_context(|| format!("could not write {}", path.display()))
}

/// Make a name safe as a folder name.
fn clean(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || "-_.".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "genotype".into()
    } else {
        s
    }
}

/// Write every file of one genotype; returns its folder.
pub fn write_genotype(cfg: &Config, r: &GenotypeResult, steps: &Steps) -> Result<PathBuf> {
    let dir = cfg.data.output.join(clean(&r.genotype.name));
    std::fs::create_dir_all(&dir).with_context(|| format!("could not create {}", dir.display()))?;
    let u = cfg.units.units();
    let mut bin = Bin::default();

    // Average maps, converted
    let mut stats = Value::Null;
    if let Some(st) = &r.stats {
        let (vel, reg) = (map(&st.uvel, |v| u.vf2h(v)), map(&st.uregr, |v| u.rf2h(v)));
        let (evel, ereg) = (map(&st.evel, |v| u.vf2h(v)), map(&st.eregr, |v| u.rf2h(v)));
        let (dist, hours) = axes(vel.rows, vel.cols, st.lthr, &u);
        write_map_csv(&dir.join("velocity.csv"), &vel, &dist, &hours)?;
        write_map_csv(&dir.join("regr.csv"), &reg, &dist, &hours)?;
        write_map_csv(&dir.join("velocity_sem.csv"), &evel, &dist, &hours)?;
        write_map_csv(&dir.join("regr_sem.csv"), &ereg, &dist, &hours)?;

        let ttl = r.genotype.name.replace('_', " ");
        figure(
            &[
                Panel {
                    map: &vel,
                    title: format!("V (mm / h)\n{ttl}"),
                    range: cfg.plot.velocity_range,
                    nticks: 4,
                },
                Panel {
                    map: &reg,
                    title: format!("REGR (% / h)\n{ttl}"),
                    range: cfg.plot.regr_range,
                    nticks: 5,
                },
            ],
            &Axes {
                length_mm: st.lthr / u.pix_per_mm,
                hours_per_column: u.frm_per_hr,
                mark_column: cfg.plot.blue_light_frame,
            },
            &dir.join("velocity_regr.png"),
        )?;

        let ivel: Vec<Value> = st
            .ivel
            .iter()
            .map(|m| bin.mat(&map(m, |v| u.vf2h(v))))
            .collect();
        let ireg: Vec<Value> = st
            .iregr
            .iter()
            .map(|m| bin.mat(&map(m, |v| u.rf2h(v))))
            .collect();
        stats = json!({
            "about": "Average over the seedlings in 'averaged': velocity [mm / h] and REGR [% / h], a row per distance from the apex [distance_mm], a column per hour [hours]; sem: standard error of the mean; per_seedling: the same maps of each averaged seedling",
            "velocity": bin.mat(&vel),
            "regr": bin.mat(&reg),
            "velocity_sem": bin.mat(&evel),
            "regr_sem": bin.mat(&ereg),
            "distance_mm": bin.nd(&[dist.len(), 1], dist.iter().copied()),
            "hours": bin.nd(&[1, hours.len()], hours.iter().copied()),
            "per_seedling": {"velocity": ivel, "regr": ireg},
            "length_threshold_px": st.lthr,
            "pixels_and_frames": {
                "velocity": bin.mat(&st.uvel),
                "regr": bin.mat(&st.uregr),
            },
        });
    }

    // Midline lengths
    let nfrm = r.genotype.frames.len();
    let mut s = String::from("frame,hours");
    for sd in &r.seedlings {
        write!(s, ",seedling_{}_mm", sd.number).unwrap();
    }
    s.push('\n');
    for f in 0..nfrm {
        write!(s, "{},{:.4}", f + 1, f as f64 * u.frm_per_hr).unwrap();
        for sd in &r.seedlings {
            let m = &sd.frames[f].midline;
            if m.is_empty() {
                s.push_str(",NaN");
            } else {
                write!(s, ",{:.6}", arc_length(m) / u.pix_per_mm).unwrap();
            }
        }
        s.push('\n');
    }
    std::fs::write(dir.join("lengths.csv"), s).context("could not write lengths.csv")?;

    // Per seedling
    let seedlings: Vec<Value> = r
        .seedlings
        .iter()
        .map(|sd| {
            let frames: Vec<Value> = sd
                .frames
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    json!({
                        "frame": i + 1,
                        "gbox": f.gbox, "ubox": f.ubox, "lbox": f.lbox,
                        "to_flip": f.to_flip,
                        "flip_fixed": f.flip_fixed,
                        "upper_score": f.upper.as_ref().map(|u| u.g).filter(|g| g.is_finite()),
                        "error": f.error,
                        "lower_error": f.lower_error,
                    })
                })
                .collect();
            let mids: Vec<&[[f64; 2]]> = sd.frames.iter().map(|f| &f.midline[..]).collect();
            let cnts: Vec<&[[f64; 2]]> = sd.frames.iter().map(|f| &f.contour[..]).collect();
            let upper: Vec<Value> = sd
                .frames
                .iter()
                .map(|f| match &f.upper {
                    Some(p) => json!({"c": bin.pts(&p.c), "m": bin.pts(&p.m)}),
                    None => Value::Null,
                })
                .collect();
            let lower: Vec<Value> = sd
                .frames
                .iter()
                .map(|f| match &f.lower {
                    Some(l) => json!({"c": bin.pts(&l.contour), "m": bin.pts(&l.midline)}),
                    None => Value::Null,
                })
                .collect();
            let tracking = sd.tracking.as_ref().map(|t| {
                let mut v = json!({
                    "about": "points: [pct , stretch , x , y] of each tracked point [points x 4 x frame pairs]",
                    "points": bin.nd(&[t.points, 4, t.pairs], {
                        // data is point by point, pair by pair
                        let mut out = vec![0.0; t.points * 4 * t.pairs];
                        for p in 0..t.pairs {
                            for i in 0..t.points {
                                for k in 0..4 {
                                    out[i + t.points * (k + 4 * p)] =
                                        t.data[(p * t.points + i) * 4 + k];
                                }
                            }
                        }
                        out
                    }),
                    "seconds": t.seconds,
                });
                if let Some(k) = &t.kinematics {
                    v["kinematics"] = json!({
                        "about": "trackingProcessor in pixels and frames: psrc/ptrg fractions along the midline, lsrc/ltrg distances from the apex [points x pairs], fits [vmax k x0 n] per window, velocity/regr [ltrp x windows]",
                        "psrc": bin.mat(&k.psrc), "ptrg": bin.mat(&k.ptrg),
                        "lsrc": bin.mat(&k.lsrc), "ltrg": bin.mat(&k.ltrg),
                        "fits": bin.nd(&[k.fits.len(), 4], (0..4).flat_map(|c| k.fits.iter().map(move |f| f[c]))),
                        "velocity": bin.mat(&k.velocity),
                        "regr": bin.mat(&k.regr),
                    });
                }
                v
            });
            json!({
                "number": sd.number,
                "averaged": r.averaged.contains(&sd.number),
                "error": sd.error,
                "frames": frames,
                "midlines": bin.pts3(&mids),
                "contours": bin.pts3(&cnts),
                "upper": upper,
                "lower": lower,
                "tracking": tracking,
            })
        })
        .collect();

    let names: Vec<String> = r
        .genotype
        .frames
        .iter()
        .map(|p| {
            p.file_name()
                .map_or(String::new(), |n| n.to_string_lossy().into_owned())
        })
        .collect();
    let doc = json!({
        "type": "hq_results",
        "version": 1,
        "program": format!("hq {}", env!("CARGO_PKG_VERSION")),
        "genotype": r.genotype.name,
        "images": r.genotype.frames.first().and_then(|p| p.parent()),
        "frames": names,
        "error": r.error,
        "averaged": r.averaged,
        "first_tracked_frame": r.first_frame,
        "stats": stats,
        "seedlings": seedlings,
        "settings": serde_json::to_value(cfg)?,
        "seconds": steps.0.iter().map(|(n, s)| json!({"step": n, "seconds": s})).collect::<Vec<_>>(),
        "data_file": "results.bin",
    });
    let jf = dir.join("results.json");
    std::fs::write(&jf, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("could not write {}", jf.display()))?;
    bin.save(&dir.join("results.bin"))?;
    Ok(dir)
}
