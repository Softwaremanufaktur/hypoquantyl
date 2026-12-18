//! Files `hq plate` writes into the output folder:
//!
//! - `overview.png`: first and last frame with every seedling's midline and
//!   number [red: analysed, orange: left out automatically, grey: left out
//!   by `select` / `exclude`; dashed: not found in that frame, drawn from
//!   the nearest frame]; `previews/`: the same for every frame
//!   [`previews = true`]
//! - `seedlings.csv`: each seedling's number, use and reason, frames found
//! - `lengths.csv`: length of the detected midline per frame [mm; the stem
//!   as found, not always the whole hypocotyl]
//! - growth: `velocity.csv`, `regr.csv` [a row per distance from the apex:
//!   mean, standard error, count, then each analysed seedling],
//!   `regr_map.csv` [a row per distance, a column per time window],
//!   `growth.png`, `regr_map.png`
//! - bending: `tip_angle.csv`, `tip_angle_relative.csv`, `tip_angle.png`,
//!   `curvature.csv`, `curvature_sem.csv`, `curvature.png`
//! - `results.json`: settings and all numbers; `midlines.json`: the
//!   midlines as an `hq bending` job [re-run the bending with other
//!   settings without detecting again]

use super::{PlateConfig, PlateResult, Use};
use crate::bending::Series;
use crate::matrix::Mat;
use crate::plot::{figure, line_figure, Axes, Colors, LinePanel, Panel, Picture};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

const RED: [u8; 3] = [235, 40, 40];
const ORANGE: [u8; 3] = [255, 150, 0];
const GREY: [u8; 3] = [140, 140, 140];
const YELLOW: [u8; 3] = [255, 230, 0];
const WHITE: [u8; 3] = [255, 255, 255];

fn colour(u: &Use) -> [u8; 3] {
    match u {
        Use::Used => RED,
        Use::Flagged(_) => ORANGE,
        Use::NotSelected => GREY,
    }
}

fn frame_name(p: &Path) -> String {
    p.file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}

fn write(path: &Path, s: &str) -> Result<()> {
    std::fs::write(path, s).with_context(|| format!("could not write {}", path.display()))
}

/// Draw one frame's midlines and numbers at (x0, 0) of the picture. A
/// seedling not found in this frame is drawn dashed, with its midline from
/// the nearest frame it was found in.
fn draw_frame(pic: &mut Picture, r: &PlateResult, f: usize, x0: f64, hpf: f64) {
    let nf = r.frames.len();
    for (t, u) in r.tracks.iter().zip(&r.uses) {
        let found = t.frames[f].as_ref();
        let near = found.or_else(|| {
            (1..nf).find_map(|k| {
                let before = f.checked_sub(k).and_then(|i| t.frames[i].as_ref());
                before.or_else(|| t.frames.get(f + k).and_then(|d| d.as_ref()))
            })
        });
        if let Some(d) = near {
            let pts: Vec<[f64; 2]> = d
                .path
                .iter()
                .map(|q| [x0 + q[1] / 2.0, q[0] / 2.0])
                .collect();
            if found.is_some() {
                pic.polyline(&pts, 3.0, colour(u));
            } else {
                pic.dashed(&pts, 3.0, colour(u), 8.0);
            }
            pic.label(
                &t.number.to_string(),
                pts[0][0] + 6.0,
                (pts[0][1] - 34.0).max(0.0),
                26.0,
                YELLOW,
            );
        }
    }
    pic.label(
        &format!(
            "{}  (hour {})",
            frame_name(&r.frames[f]),
            crate::plot::label(f as f64 * hpf)
        ),
        x0 + 20.0,
        8.0,
        30.0,
        WHITE,
    );
}

fn write_previews(cfg: &PlateConfig, r: &PlateResult, dir: &Path) -> Result<()> {
    let hpf = cfg.data.hours_per_frame;
    let nf = r.frames.len();
    let get = |f: usize| r.previews.iter().find(|p| p.0 == f);
    if let (Some(a), Some(b)) = (get(0), get(nf - 1)) {
        let gap = 20;
        let mut pic = Picture::new(a.1 + gap + b.1, a.2.max(b.2) + 50)?;
        pic.grey(0, 0, a.1, a.2, &a.3);
        pic.grey(a.1 + gap, 0, b.1, b.2, &b.3);
        draw_frame(&mut pic, r, 0, 0.0, hpf);
        draw_frame(&mut pic, r, nf - 1, (a.1 + gap) as f64, hpf);
        pic.label(
            "red: analysed    orange: left out automatically [see seedlings.csv]    grey: left out by select / exclude    dashed: not found in this frame [midline of the nearest frame]",
            20.0,
            (a.2.max(b.2) + 8) as f64,
            28.0,
            WHITE,
        );
        pic.save(&dir.join("overview.png"))?;
    }
    if cfg.data.previews {
        let pd = dir.join("previews");
        std::fs::create_dir_all(&pd)?;
        for (f, w, h, px) in &r.previews {
            let mut pic = Picture::new(*w, *h)?;
            pic.grey(0, 0, *w, *h, px);
            draw_frame(&mut pic, r, *f, 0.0, hpf);
            pic.save(&pd.join(format!("{}.png", frame_name(&r.frames[*f]))))?;
        }
    }
    Ok(())
}

/// Rows of distance with mean, sem, n and each seedling's column.
fn write_profile_csv(
    path: &Path,
    dist: &[f64],
    mean: &[f64],
    sem: &[f64],
    n: &[f64],
    per: &[(usize, &[f64])],
) -> Result<()> {
    let mut s = String::from("distance_mm,mean,sem,n");
    for (k, _) in per {
        write!(s, ",seedling_{k}").unwrap();
    }
    s.push('\n');
    for i in 0..dist.len() {
        write!(s, "{:.4},{:.6e},{:.6e},{}", dist[i], mean[i], sem[i], n[i]).unwrap();
        for (_, v) in per {
            write!(s, ",{:.6e}", v[i]).unwrap();
        }
        s.push('\n');
    }
    write(path, &s)
}

/// Write every file; returns the output folder.
pub fn write_all(cfg: &PlateConfig, r: &PlateResult) -> Result<PathBuf> {
    let dir = cfg.data.output.clone();
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("could not make the output folder {}", dir.display()))?;
    let ppm = cfg.detection.pix_per_mm;
    let hpf = cfg.data.hours_per_frame;
    let nf = r.frames.len();
    let hours: Vec<f64> = (0..nf).map(|f| f as f64 * hpf).collect();
    let numbers: Vec<usize> = r.tracks.iter().map(|t| t.number).collect();
    let used: Vec<usize> = (0..r.tracks.len())
        .filter(|&i| r.uses[i] == Use::Used)
        .collect();

    write_previews(cfg, r, &dir)?;

    // Seedlings and lengths
    let mut s = String::from(
        "seedling,use,reason,frames_found,apex_x_first,apex_y_first,apex_x_last,apex_y_last\n",
    );
    let mut seeds = Vec::new();
    for (t, u) in r.tracks.iter().zip(&r.uses) {
        let first = t.frames.iter().flatten().next().unwrap();
        let last = t.frames.iter().rev().flatten().next().unwrap();
        let (use_s, why) = match u {
            Use::Used => ("used", String::new()),
            Use::Flagged(w) => ("left out", w.clone()),
            Use::NotSelected => ("not selected", String::new()),
        };
        writeln!(
            s,
            "{},{},{},{},{:.1},{:.1},{:.1},{:.1}",
            t.number,
            use_s,
            why,
            t.found(),
            first.path[0][1],
            first.path[0][0],
            last.path[0][1],
            last.path[0][0]
        )
        .unwrap();
        seeds.push(json!({
            "number": t.number, "use": use_s, "reason": why, "frames_found": t.found(),
        }));
    }
    write(&dir.join("seedlings.csv"), &s)?;
    let mut s = String::from("frame,hours");
    for n in &numbers {
        write!(s, ",seedling_{n}_mm").unwrap();
    }
    s.push('\n');
    for f in 0..nf {
        write!(s, "{},{:.4}", f + 1, hours[f]).unwrap();
        for t in &r.tracks {
            match &t.frames[f] {
                Some(d) => write!(s, ",{:.4}", super::detect::arc_len(&d.path) / ppm).unwrap(),
                None => s.push_str(",NaN"),
            }
        }
        s.push('\n');
    }
    write(&dir.join("lengths.csv"), &s)?;

    let mut res = json!({
        "about": "hq plate: hypocotyls on a whole plate. Seedling numbers as in overview.png. Points are [x, y] pixels of the frames.",
        "settings": cfg,
        "frames": r.frames.iter().map(|p| p.file_name().unwrap_or_default().to_string_lossy().into_owned()).collect::<Vec<_>>(),
        "hours": hours,
        "detections_per_frame": r.counts.iter().map(|c| json!({"found": c.0, "kept": c.1})).collect::<Vec<_>>(),
        "seedlings": seeds,
        "used": used.iter().map(|&i| numbers[i]).collect::<Vec<_>>(),
    });

    // Growth
    if cfg.growth.regr {
        let dist: Vec<f64> = r.distances_px.iter().map(|d| d / ppm).collect();
        let vel: Vec<(usize, &[f64])> = used
            .iter()
            .filter_map(|&i| {
                r.growth[i]
                    .as_ref()?
                    .velocity
                    .as_deref()
                    .map(|v| (numbers[i], v))
            })
            .collect();
        let rg: Vec<(usize, &[f64])> = used
            .iter()
            .filter_map(|&i| {
                r.growth[i]
                    .as_ref()?
                    .regr
                    .as_deref()
                    .map(|v| (numbers[i], v))
            })
            .collect();
        let rows =
            |p: &[(usize, &[f64])]| -> Vec<Vec<f64>> { p.iter().map(|x| x.1.to_vec()).collect() };
        let (vrows, rrows) = (rows(&vel), rows(&rg));
        let vr: Vec<&[f64]> = vrows.iter().map(|v| &v[..]).collect();
        let rr: Vec<&[f64]> = rrows.iter().map(|v| &v[..]).collect();
        let (vm, vs, vn) = super::regr::mean_sem(&vr);
        let (rm, rs, rn) = super::regr::mean_sem(&rr);
        if !dist.is_empty() && !vr.is_empty() {
            write_profile_csv(&dir.join("velocity.csv"), &dist, &vm, &vs, &vn, &vel)?;
            write_profile_csv(&dir.join("regr.csv"), &dist, &rm, &rs, &rn, &rg)?;
            let n = vr.len();
            line_figure(
                &[
                    LinePanel {
                        title: format!("Velocity away from the apex (mm / h)\n{n} seedlings"),
                        ylabel: "mm / h".into(),
                        hours: &dist,
                        mean: &vm,
                        sem: &vs,
                        others: vr.clone(),
                        range: [0.0, 0.0],
                        xlabel: "distance from the apex (mm)".into(),
                    },
                    LinePanel {
                        title: format!("REGR (% / h)\n{n} seedlings"),
                        ylabel: "% / h".into(),
                        hours: &dist,
                        mean: &rm,
                        sem: &rs,
                        others: rr.clone(),
                        range: [0.0, 0.0],
                        xlabel: "distance from the apex (mm)".into(),
                    },
                ],
                None,
                &dir.join("growth.png"),
            )?;
            // REGR over time: windows x distances, mean over the seedlings
            let nw = r
                .growth
                .iter()
                .flatten()
                .map(|g| g.regr_t.len())
                .max()
                .unwrap_or(0);
            if nw > 0 {
                let mut map = Mat::zeros(dist.len(), nw);
                for w in 0..nw {
                    let rows: Vec<&[f64]> = used
                        .iter()
                        .filter_map(|&i| r.growth[i].as_ref()?.regr_t.get(w).map(|v| &v[..]))
                        .collect();
                    let (m, _, _) = super::regr::mean_sem(&rows);
                    for (d, v) in m.iter().enumerate() {
                        map.data[w * dist.len() + d] = *v;
                    }
                }
                let first_h = 0.5 * r.window as f64 * hpf;
                let wh: Vec<f64> = (0..nw).map(|w| first_h + w as f64 * hpf).collect();
                write_map_csv(&dir.join("regr_map.csv"), &map, &dist, &wh)?;
                figure(
                    &[Panel {
                        map: &map,
                        title: format!(
                            "REGR (% / h), {} h windows\ndistance from {:.2} mm",
                            crate::plot::label(r.window as f64 * hpf),
                            dist[0]
                        ),
                        range: cfg.plot.regr_range,
                        nticks: 4,
                        colors: Colors::Jet,
                    }],
                    &Axes {
                        length_mm: dist[dist.len() - 1] - dist[0],
                        hours_per_column: hpf,
                        first_column_hours: first_h,
                        mark_column: 0,
                    },
                    &dir.join("regr_map.png"),
                )?;
                res["growth_map"] = json!({"hours": wh, "regr": (0..nw).map(|w| map.data[w*dist.len()..(w+1)*dist.len()].to_vec()).collect::<Vec<_>>()});
            }
        }
        res["growth"] = json!({
            "about": "velocity [mm / h] away from the apex and REGR [% / h] at each distance [mm] from the apex; mean over the used seedlings",
            "distance_mm": dist,
            "velocity": {"mean": vm, "sem": vs, "n": vn},
            "regr": {"mean": rm, "sem": rs, "n": rn},
            "window_hours": r.window as f64 * hpf,
            "per_seedling": r.tracks.iter().zip(&r.growth).map(|(t, g)| json!({
                "number": t.number,
                "flag": g.as_ref().map(|g| g.flag.clone()),
                "velocity": g.as_ref().and_then(|g| g.velocity.clone()),
                "regr": g.as_ref().and_then(|g| g.regr.clone()),
            })).collect::<Vec<_>>(),
        });
    }

    // Bending
    if let Some(b) = &r.bending {
        let side = if b.params.sign().unwrap_or(1.0) > 0.0 {
            "right"
        } else {
            "left"
        };
        let mut bj = json!({"params": b.params, "averaged": b.averaged.iter().map(|&i| numbers[i]).collect::<Vec<_>>()});
        let series = |sr: &Series| json!({"mean": sr.mean, "sem": sr.sem, "n": sr.n});
        if let (Some(abs), Some(rel)) = (&b.tip_angle, &b.tip_angle_relative) {
            let per = |rel: bool| -> Vec<(usize, &[f64])> {
                numbers
                    .iter()
                    .zip(&b.seedlings)
                    .map(|(&n, s)| {
                        (
                            n,
                            if rel {
                                &s.tip_angle_relative[..]
                            } else {
                                &s.tip_angle[..]
                            },
                        )
                    })
                    .collect()
            };
            write_angle_csv(&dir.join("tip_angle.csv"), abs, &per(false), hpf)?;
            write_angle_csv(&dir.join("tip_angle_relative.csv"), rel, &per(true), hpf)?;
            let others = |rel: bool| -> Vec<&[f64]> {
                b.averaged
                    .iter()
                    .map(|&i| {
                        if rel {
                            &b.seedlings[i].tip_angle_relative[..]
                        } else {
                            &b.seedlings[i].tip_angle[..]
                        }
                    })
                    .collect()
            };
            line_figure(
                &[
                    LinePanel {
                        title: format!(
                            "Tip angle (deg, + = {side})\n{} seedlings",
                            b.averaged.len()
                        ),
                        ylabel: "angle (deg)".into(),
                        hours: &hours,
                        mean: &abs.mean,
                        sem: &abs.sem,
                        others: others(false),
                        range: cfg.plot.tip_angle_range,
                        xlabel: String::new(),
                    },
                    LinePanel {
                        title: "Change since the first frame (deg)".into(),
                        ylabel: "angle (deg)".into(),
                        hours: &hours,
                        mean: &rel.mean,
                        sem: &rel.sem,
                        others: others(true),
                        range: cfg.plot.tip_angle_range,
                        xlabel: String::new(),
                    },
                ],
                None,
                &dir.join("tip_angle.png"),
            )?;
            bj["tip_angle"] = series(abs);
            bj["tip_angle_relative"] = series(rel);
            bj["tip_angle_per_seedling"] = json!(b.seedlings.iter().zip(&numbers).map(|(s, n)| json!({"number": n, "tip_angle": s.tip_angle, "tip_angle_relative": s.tip_angle_relative})).collect::<Vec<_>>());
        }
        if let (Some(k), Some(ke)) = (&b.curvature, &b.curvature_sem) {
            let dist = b.distance_mm();
            write_map_csv(&dir.join("curvature.csv"), k, &dist, &hours)?;
            write_map_csv(&dir.join("curvature_sem.csv"), ke, &dist, &hours)?;
            figure(
                &[Panel {
                    map: k,
                    title: format!(
                        "Curvature (deg / mm, + = {side})\n{} seedlings",
                        b.averaged.len()
                    ),
                    range: cfg.plot.curvature_range,
                    nticks: 5,
                    colors: Colors::Diverging,
                }],
                &Axes {
                    length_mm: b.curvature_length_mm,
                    hours_per_column: hpf,
                    first_column_hours: 0.0,
                    mark_column: 0,
                },
                &dir.join("curvature.png"),
            )?;
            bj["curvature"] = json!({"distance_mm": dist, "mean": k, "sem": ke});
        }
        res["bending"] = bj;
    }
    write(&dir.join("results.json"), &serde_json::to_string(&res)?)?;

    // Midlines as an hq bending job [x, y; base to apex; 0.1 pixel]
    let r1 = |v: f64| (v * 10.0).round() / 10.0;
    let mids: Vec<Value> = r
        .tracks
        .iter()
        .zip(&r.uses)
        .map(|(t, u)| {
            json!({
                "name": format!("seedling_{}", t.number),
                "exclude": *u != Use::Used,
                "midlines": t.frames.iter().map(|d| d.as_ref().map_or(Vec::new(), |d| {
                    d.path.iter().rev().map(|q| [r1(q[1]), r1(q[0])]).collect::<Vec<_>>()
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    write(
        &dir.join("midlines.json"),
        &serde_json::to_string(&json!({
            "params": cfg.bending,
            "pix_per_mm": ppm,
            "seedlings": mids,
        }))?,
    )?;
    Ok(dir)
}

/// A map: a row per distance from the apex, a column per time [hours].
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

/// Tip angles per frame: mean, standard error, count, then each seedling.
fn write_angle_csv(
    path: &Path,
    sr: &Series,
    per: &[(usize, &[f64])],
    hours_per_frame: f64,
) -> Result<()> {
    let mut s = String::from("frame,hours,mean_deg,sem_deg,n");
    for (num, _) in per {
        write!(s, ",seedling_{num}_deg").unwrap();
    }
    s.push('\n');
    for f in 0..sr.mean.len() {
        write!(
            s,
            "{},{:.4},{:.6},{:.6},{}",
            f + 1,
            f as f64 * hours_per_frame,
            sr.mean[f],
            sr.sem[f],
            sr.n[f]
        )
        .unwrap();
        for (_, v) in per {
            write!(s, ",{:.6}", v.get(f).copied().unwrap_or(f64::NAN)).unwrap();
        }
        s.push('\n');
    }
    std::fs::write(path, s).with_context(|| format!("could not write {}", path.display()))
}
