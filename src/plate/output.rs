//! Files `hq run` writes into the output folder:
//!
//! - `overview.png`: first and last frame with every seedling's midline and
//!   number [red: analysed, orange: left out automatically, grey: left out
//!   by `select` / `exclude`; dashed: not found in that frame, drawn from
//!   the nearest frame]; `previews/`: the same for every frame
//!   [`previews = true`]
//! - `seedlings.csv`: each seedling's number, use and reason, frames found,
//!   window of its growth measurement
//! - `lengths.csv`: length of the detected midline per frame [mm; the stem
//!   as found, not always the whole hypocotyl]
//! - growth: `velocity.csv`, `regr.csv` [a row per distance from the apex:
//!   mean, standard error, count, then each analysed seedling],
//!   `regr_map.csv` [a row per distance, a column per time window],
//!   `growth.png`, `regr_map.png`
//! - bending: `tip_angle.csv`, `tip_angle_relative.csv`, `tip_angle.png`,
//!   `curvature.csv`, `curvature_sem.csv`, `curvature.png`
//! - fits: `fits.csv` [a row per analysed seedling], `velocity_fit.csv`,
//!   `regr_fit.csv`, `tip_angle_fit.csv` [the fitted curves], `fits/`
//!   [a figure per seedling: data and fit]; with groups `groups.csv`,
//!   `groups_velocity.csv`, `groups_regr.csv`, `groups_tip_angle.csv` and
//!   `group_<name>.png`
//! - `results.json`: settings and all numbers; `midlines.json`: every
//!   seedling's midline per frame [x, y pixels, base to apex]

use super::fit::{
    bending_curve, bending_summary, growth_curve, growth_summary, BendingSummary, Fit,
    GrowthSummary,
};
use super::regr::mean_sem;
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
    let dir = cfg.result_dir();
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
        "seedling,group,use,reason,frames_found,apex_x_first,apex_y_first,apex_x_last,apex_y_last,window_hours\n",
    );
    let mut seeds = Vec::new();
    for ((t, u), g) in r.tracks.iter().zip(&r.uses).zip(&r.growth) {
        // Time between the frames compared for its growth [hours]
        let win = g.as_ref().map(|g| g.window as f64 * hpf);
        let first = t.frames.iter().flatten().next().unwrap();
        let last = t.frames.iter().rev().flatten().next().unwrap();
        let (use_s, why) = match u {
            Use::Used => ("used", String::new()),
            Use::Flagged(w) => ("left out", w.clone()),
            Use::NotSelected => ("not selected", String::new()),
        };
        writeln!(
            s,
            "{},{},{},{},{},{:.1},{:.1},{:.1},{:.1},{}",
            t.number,
            cfg.groups.of(t.number).map(clean).unwrap_or_default(),
            use_s,
            why,
            t.found(),
            first.path[0][1],
            first.path[0][0],
            last.path[0][1],
            last.path[0][0],
            win.map(|w| format!("{w}")).unwrap_or_default()
        )
        .unwrap();
        seeds.push(json!({
            "number": t.number, "group": cfg.groups.of(t.number), "use": use_s, "reason": why, "frames_found": t.found(),
            "window_hours": win,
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
        "about": "hq: hypocotyls on a whole plate. Seedling numbers as in overview.png. Points are [x, y] pixels of the frames.",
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
                        fit: None,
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
                        fit: None,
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
                        fit: None,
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
                        fit: None,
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
    write_fits(cfg, r, &dir, &mut res)?;
    write(&dir.join("results.json"), &serde_json::to_string(&res)?)?;

    // Midlines of every seedling and frame [x, y; base to apex; 0.1 pixel]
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

/// Make a name safe for a file name or a CSV column.
fn clean(name: &str) -> String {
    let s: String = name
        .trim()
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
        "group".into()
    } else {
        s
    }
}

const GROWTH_COLS: &str =
    "vmax_mm_h,k_per_mm,x0_mm,n,regr_peak_pct_h,regr_peak_at_mm,growth_zone_95_mm,growth_r2";
const BENDING_COLS: &str = "angle_start_deg,angle_end_deg,amplitude_deg,t_half_h,width_h,max_rate_deg_h,t_10_90_h,bending_r2";

fn growth_vals(s: Option<&GrowthSummary>) -> [f64; 8] {
    s.map_or([f64::NAN; 8], |s| {
        [
            s.vmax,
            s.k,
            s.x0,
            s.n,
            s.regr_peak,
            s.regr_peak_at,
            s.zone_95,
            s.r2,
        ]
    })
}

fn bending_vals(s: Option<&BendingSummary>) -> [f64; 8] {
    s.map_or([f64::NAN; 8], |s| {
        [
            s.angle_start,
            s.angle_end,
            s.amplitude,
            s.t_half,
            s.width,
            s.max_rate,
            s.t_10_90,
            s.r2,
        ]
    })
}

fn push_vals(s: &mut String, v: &[f64]) {
    for x in v {
        write!(s, ",{x:.6}").unwrap();
    }
}

/// Mean and standard error of each column over the rows [finite values].
fn col_mean_sem<const N: usize>(rows: &[[f64; N]]) -> ([f64; N], [f64; N]) {
    let r: Vec<&[f64]> = rows.iter().map(|r| &r[..]).collect();
    if r.is_empty() {
        return ([f64::NAN; N], [f64::NAN; N]);
    }
    let (m, e, _) = mean_sem(&r);
    (std::array::from_fn(|i| m[i]), std::array::from_fn(|i| e[i]))
}

/// Fitted REGR [% / h] of a growth curve at the distances.
fn regr_curve(p: &[f64; 4], dist: &[f64]) -> Vec<f64> {
    let h = 1e-4;
    dist.iter()
        .map(|&x| (growth_curve(x + h, p) - growth_curve(x - h, p)) / (2.0 * h) * 100.0)
        .collect()
}

/// Fits per seedling and per group: tables, curves, figures and the `fits`
/// part of results.json.
fn write_fits(cfg: &PlateConfig, r: &PlateResult, dir: &Path, res: &mut Value) -> Result<()> {
    let f = &r.fits;
    if !cfg.fit.velocity && !cfg.fit.tip_angle {
        return Ok(());
    }
    let ppm = cfg.detection.pix_per_mm;
    let hpf = cfg.data.hours_per_frame;
    let nf = r.frames.len();
    let hours: Vec<f64> = (0..nf).map(|k| k as f64 * hpf).collect();
    let dist: Vec<f64> = r.distances_px.iter().map(|d| d / ppm).collect();
    let max_mm = cfg.growth.max_mm;
    let used: Vec<usize> = (0..r.tracks.len())
        .filter(|&i| r.uses[i] == Use::Used)
        .collect();
    let num = |i: usize| r.tracks[i].number;
    let vel = |i: usize| -> Option<&[f64]> { r.growth[i].as_ref()?.velocity.as_deref() };
    let rg = |i: usize| -> Option<&[f64]> { r.growth[i].as_ref()?.regr.as_deref() };
    let ang = |i: usize| -> Option<&[f64]> {
        let b = r.bending.as_ref()?;
        b.tip_angle.as_ref()?;
        Some(&b.seedlings[i].tip_angle[..])
    };
    let from_mm = dist.first().copied().unwrap_or(0.0);
    let gs = |x: &Option<Fit>| x.as_ref().map(|x| growth_summary(x, from_mm, max_mm));
    let bs = |x: &Option<Fit>| x.as_ref().map(bending_summary);

    // fits.csv: a row per analysed seedling
    let mut s = format!("seedling,group,{GROWTH_COLS},{BENDING_COLS}\n");
    let mut js = Vec::new();
    for &i in &used {
        let (g, b) = (gs(&f.growth[i]), bs(&f.bending[i]));
        write!(
            s,
            "{},{}",
            num(i),
            cfg.groups.of(num(i)).map(clean).unwrap_or_default()
        )
        .unwrap();
        push_vals(&mut s, &growth_vals(g.as_ref()));
        push_vals(&mut s, &bending_vals(b.as_ref()));
        s.push('\n');
        js.push(json!({"seedling": num(i), "group": cfg.groups.of(num(i)), "growth": g, "bending": b,
            "growth_params": f.growth[i].as_ref().map(|x| x.params), "bending_params": f.bending[i].as_ref().map(|x| x.params)}));
    }
    write(&dir.join("fits.csv"), &s)?;

    // Fitted curves of each seedling and group
    let fitted_g: Vec<(String, [f64; 4])> = used
        .iter()
        .filter_map(|&i| {
            f.growth[i]
                .as_ref()
                .map(|x| (format!("seedling_{}", num(i)), x.params))
        })
        .chain(f.groups.iter().filter_map(|g| {
            g.growth
                .as_ref()
                .map(|x| (format!("group_{}", clean(&g.name)), x.params))
        }))
        .collect();
    let fitted_b: Vec<(String, [f64; 4])> = used
        .iter()
        .filter_map(|&i| {
            f.bending[i]
                .as_ref()
                .map(|x| (format!("seedling_{}", num(i)), x.params))
        })
        .chain(f.groups.iter().filter_map(|g| {
            g.bending
                .as_ref()
                .map(|x| (format!("group_{}", clean(&g.name)), x.params))
        }))
        .collect();
    if !fitted_g.is_empty() {
        for (file, regr) in [("velocity_fit.csv", false), ("regr_fit.csv", true)] {
            let mut s = String::from("distance_mm");
            for (n, _) in &fitted_g {
                write!(s, ",{n}").unwrap();
            }
            s.push('\n');
            let cols: Vec<Vec<f64>> = fitted_g
                .iter()
                .map(|(_, p)| {
                    if regr {
                        regr_curve(p, &dist)
                    } else {
                        dist.iter().map(|&x| growth_curve(x, p)).collect()
                    }
                })
                .collect();
            for (k, x) in dist.iter().enumerate() {
                write!(s, "{x:.4}").unwrap();
                for c in &cols {
                    write!(s, ",{:.6e}", c[k]).unwrap();
                }
                s.push('\n');
            }
            write(&dir.join(file), &s)?;
        }
    }
    if !fitted_b.is_empty() {
        let mut s = String::from("frame,hours");
        for (n, _) in &fitted_b {
            write!(s, ",{n}").unwrap();
        }
        s.push('\n');
        for (k, t) in hours.iter().enumerate() {
            write!(s, "{},{t:.4}", k + 1).unwrap();
            for (_, p) in &fitted_b {
                write!(s, ",{:.6}", bending_curve(*t, p)).unwrap();
            }
            s.push('\n');
        }
        write(&dir.join("tip_angle_fit.csv"), &s)?;
    }

    // One figure per analysed seedling: its data and fits
    let fd = dir.join("fits");
    std::fs::create_dir_all(&fd)?;
    for &i in &used {
        let gfit: Option<Vec<f64>> = f.growth[i]
            .as_ref()
            .map(|x| dist.iter().map(|&d| growth_curve(d, &x.params)).collect());
        let bfit: Option<Vec<f64>> = f.bending[i]
            .as_ref()
            .map(|x| hours.iter().map(|&t| bending_curve(t, &x.params)).collect());
        let zd = vec![0.0; dist.len()];
        let zh = vec![0.0; nf];
        let mut panels = Vec::new();
        if let (Some(v), Some(gf)) = (vel(i), gfit.as_deref()) {
            let x = f.growth[i].as_ref().unwrap();
            panels.push(LinePanel {
                title: format!("Seedling {}: velocity (mm / h)\nfit R2 {:.2}", num(i), x.r2),
                ylabel: "mm / h".into(),
                hours: &dist,
                mean: v,
                sem: &zd,
                others: Vec::new(),
                range: [0.0, 0.0],
                xlabel: "distance from the apex (mm)".into(),
                fit: Some(gf),
            });
        }
        if let (Some(a), Some(bf)) = (ang(i), bfit.as_deref()) {
            let x = f.bending[i].as_ref().unwrap();
            panels.push(LinePanel {
                title: format!("Seedling {}: tip angle (deg)\nfit R2 {:.2}", num(i), x.r2),
                ylabel: "angle (deg)".into(),
                hours: &hours,
                mean: a,
                sem: &zh,
                others: Vec::new(),
                range: cfg.plot.tip_angle_range,
                xlabel: String::new(),
                fit: Some(bf),
            });
        }
        if !panels.is_empty() {
            line_figure(&panels, None, &fd.join(format!("seedling_{}.png", num(i))))?;
        }
    }

    // Groups
    if f.groups.is_empty() {
        res["fits"] = json!({"seedlings": js});
        return Ok(());
    }
    let mut s = format!("group,kind,seedlings_n,seedlings,{GROWTH_COLS},{BENDING_COLS}\n");
    let mut jg = Vec::new();
    let mut cv = String::from("distance_mm");
    let mut cr = String::from("distance_mm");
    let mut ca = String::from("frame,hours");
    let mut cvd: Vec<Vec<f64>> = Vec::new();
    let mut crd: Vec<Vec<f64>> = Vec::new();
    let mut cad: Vec<Vec<f64>> = Vec::new();
    for g in &f.groups {
        let name = clean(&g.name);
        let list: Vec<String> = g.members.iter().map(|&i| num(i).to_string()).collect();
        let rows_g: Vec<[f64; 8]> = g
            .members
            .iter()
            .filter_map(|&i| gs(&f.growth[i]))
            .map(|x| growth_vals(Some(&x)))
            .collect();
        let rows_b: Vec<[f64; 8]> = g
            .members
            .iter()
            .filter_map(|&i| bs(&f.bending[i]))
            .map(|x| bending_vals(Some(&x)))
            .collect();
        let (gm, ge) = col_mean_sem(&rows_g);
        let (bm, be) = col_mean_sem(&rows_b);
        let (pg, pb) = (gs(&g.growth), bs(&g.bending));
        for (kind, gv, bv) in [
            (
                "fit of the mean curve",
                growth_vals(pg.as_ref()),
                bending_vals(pb.as_ref()),
            ),
            ("mean of the seedling fits", gm, bm),
            ("sem of the seedling fits", ge, be),
        ] {
            write!(s, "{name},{kind},{},{}", g.members.len(), list.join(" ")).unwrap();
            push_vals(&mut s, &gv);
            push_vals(&mut s, &bv);
            s.push('\n');
        }
        jg.push(json!({"name": g.name, "seedlings": g.members.iter().map(|&i| num(i)).collect::<Vec<_>>(),
            "growth": pg, "bending": pb, "growth_params": g.growth.as_ref().map(|x| x.params),
            "bending_params": g.bending.as_ref().map(|x| x.params),
            "growth_mean_of_seedlings": gm.to_vec(), "growth_sem_of_seedlings": ge.to_vec(),
            "bending_mean_of_seedlings": bm.to_vec(), "bending_sem_of_seedlings": be.to_vec()}));

        // Mean curves of the group with its fit
        let mv: Vec<&[f64]> = g.members.iter().filter_map(|&i| vel(i)).collect();
        let mr: Vec<&[f64]> = g.members.iter().filter_map(|&i| rg(i)).collect();
        let ma: Vec<&[f64]> = g.members.iter().filter_map(|&i| ang(i)).collect();
        let nan_d = vec![f64::NAN; dist.len()];
        let nan_h = vec![f64::NAN; nf];
        let ms = |rows: &[&[f64]], nan: &[f64]| {
            if rows.is_empty() {
                (nan.to_vec(), nan.to_vec(), vec![0.0; nan.len()])
            } else {
                mean_sem(rows)
            }
        };
        let (vm, ve, vn) = ms(&mv, &nan_d);
        let (rm, re, rn) = ms(&mr, &nan_d);
        let (am, ae, an) = ms(&ma, &nan_h);
        let vfit: Vec<f64> = g.growth.as_ref().map_or(nan_d.clone(), |x| {
            dist.iter().map(|&d| growth_curve(d, &x.params)).collect()
        });
        let rfit: Vec<f64> = g
            .growth
            .as_ref()
            .map_or(nan_d.clone(), |x| regr_curve(&x.params, &dist));
        let afit: Vec<f64> = g.bending.as_ref().map_or(nan_h.clone(), |x| {
            hours.iter().map(|&t| bending_curve(t, &x.params)).collect()
        });
        write!(cv, ",{name}_mean,{name}_sem,{name}_n,{name}_fit").unwrap();
        write!(cr, ",{name}_mean,{name}_sem,{name}_n,{name}_fit").unwrap();
        write!(ca, ",{name}_mean,{name}_sem,{name}_n,{name}_fit").unwrap();
        cvd.extend([vm.clone(), ve.clone(), vn, vfit.clone()]);
        crd.extend([rm.clone(), re.clone(), rn, rfit.clone()]);
        cad.extend([am.clone(), ae.clone(), an, afit.clone()]);

        let mut panels = Vec::new();
        if !mv.is_empty() {
            panels.push(LinePanel {
                title: format!("{}: velocity (mm / h)\n{} seedlings", g.name, mv.len()),
                ylabel: "mm / h".into(),
                hours: &dist,
                mean: &vm,
                sem: &ve,
                others: mv.clone(),
                range: [0.0, 0.0],
                xlabel: "distance from the apex (mm)".into(),
                fit: g.growth.is_some().then_some(&vfit[..]),
            });
        }
        if !mr.is_empty() {
            panels.push(LinePanel {
                title: format!("{}: REGR (% / h)\n{} seedlings", g.name, mr.len()),
                ylabel: "% / h".into(),
                hours: &dist,
                mean: &rm,
                sem: &re,
                others: mr.clone(),
                range: [0.0, 0.0],
                xlabel: "distance from the apex (mm)".into(),
                fit: g.growth.is_some().then_some(&rfit[..]),
            });
        }
        if !ma.is_empty() {
            panels.push(LinePanel {
                title: format!("{}: tip angle (deg)\n{} seedlings", g.name, ma.len()),
                ylabel: "angle (deg)".into(),
                hours: &hours,
                mean: &am,
                sem: &ae,
                others: ma.clone(),
                range: cfg.plot.tip_angle_range,
                xlabel: String::new(),
                fit: g.bending.is_some().then_some(&afit[..]),
            });
        }
        if !panels.is_empty() {
            line_figure(&panels, None, &dir.join(format!("group_{name}.png")))?;
        }
    }
    write(&dir.join("groups.csv"), &s)?;
    let table = |head: String, x: Vec<String>, cols: &[Vec<f64>]| {
        let mut s = head;
        s.push('\n');
        for (k, xv) in x.iter().enumerate() {
            s.push_str(xv);
            for c in cols {
                write!(s, ",{:.6e}", c[k]).unwrap();
            }
            s.push('\n');
        }
        s
    };
    let xd: Vec<String> = dist.iter().map(|x| format!("{x:.4}")).collect();
    let xh: Vec<String> = hours
        .iter()
        .enumerate()
        .map(|(k, t)| format!("{},{t:.4}", k + 1))
        .collect();
    if cfg.growth.regr {
        write(
            &dir.join("groups_velocity.csv"),
            &table(cv, xd.clone(), &cvd),
        )?;
        write(&dir.join("groups_regr.csv"), &table(cr, xd, &crd))?;
    }
    if r.bending.as_ref().is_some_and(|b| b.tip_angle.is_some()) {
        write(&dir.join("groups_tip_angle.csv"), &table(ca, xh, &cad))?;
    }
    res["fits"] = json!({"seedlings": js, "groups": jg,
        "about": "growth: v(x) = vmax (1 + exp(-k (x - x0)))^(-1/n), x mm from the apex, v mm / h. bending: angle(t) = angle_start + amplitude / (1 + exp(-(t - t_half) / width)), t hours, degrees. *_params: the fitted parameters in that order."});
    Ok(())
}
