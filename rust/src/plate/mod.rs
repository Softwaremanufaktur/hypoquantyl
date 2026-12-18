//! `hq plate`: hypocotyls on a whole plate, photographed over time.
//!
//! For photos where HypoQuantyl's models do not fit [many seedlings at low
//! resolution, e.g. a camera over a square plate]: finds every hypocotyl
//! in each frame [`detect`], follows them through the frames and numbers
//! them [`track`], measures growth from the marks moving along each stem
//! [`regr`], and the bending with [`crate::bending`].
//!
//! Run 1 analyses every seedling found and writes `overview.png` with
//! their numbers; `select` and `exclude` then pick seedlings by number for
//! the next run. The same images and detection settings give the same
//! numbers.

pub mod detect;
pub mod filters;
pub mod output;
pub mod regr;
pub mod track;

use crate::bending::BendingParams;
use anyhow::{bail, Context, Result};
use filters::Gray;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateConfig {
    pub data: PlateData,
    pub detection: PlateParams,
    pub tracking: PlateTracking,
    pub growth: PlateGrowth,
    pub bending: BendingParams,
    pub plot: PlatePlot,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateData {
    /// Folder with the frames [one photo per time point, in name order]
    pub images: PathBuf,
    /// Extension of the frames [any letter case]
    pub extension: String,
    /// Where results go
    pub output: PathBuf,
    /// Hours between frames
    pub hours_per_frame: f64,
    /// Seedling numbers to analyse [empty: every one found]
    pub select: Vec<usize>,
    /// Seedling numbers to leave out
    pub exclude: Vec<usize>,
    /// Also write a preview image of every frame
    pub previews: bool,
}

impl Default for PlateData {
    fn default() -> Self {
        PlateData {
            images: PathBuf::new(),
            extension: "tif".into(),
            output: PathBuf::from("hq_plate_output"),
            hours_per_frame: 1.0,
            select: Vec::new(),
            exclude: Vec::new(),
            previews: false,
        }
    }
}

/// Detection settings [the cut-offs].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateParams {
    /// Image scale [pixels per mm]
    pub pix_per_mm: f64,
    /// Ridge strength a hypocotyl needs somewhere along it, and everywhere
    /// along it [percentiles of the whole image]
    pub ridge_percentile: f64,
    pub ridge_low_percentile: f64,
    /// Least contrast against the background [x the median of all
    /// candidates in the frame]
    pub min_contrast: f64,
    /// Widest stem [x the median width]; wider ones are blurred ghosts
    pub max_width: f64,
    /// Margin along the plate edges where lines are ignored [fraction of
    /// the image width]
    pub border: f64,
    /// Shortest hypocotyl [mm]
    pub min_length_mm: f64,
    /// Follow faint bent tops past the apex
    pub extend_apex: bool,
    /// Contrast the line past the apex needs to be followed [noise units]
    pub extend_threshold: f64,
}

impl Default for PlateParams {
    fn default() -> Self {
        PlateParams {
            pix_per_mm: 30.0,
            ridge_percentile: 97.0,
            ridge_low_percentile: 93.0,
            min_contrast: 0.5,
            max_width: 1.6,
            border: 0.03,
            min_length_mm: 2.0,
            extend_apex: false,
            extend_threshold: 0.7,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateTracking {
    /// Largest distance between a seedling's midlines in two frames
    /// [pixels, median over the midline]
    pub max_shift_px: f64,
    /// Fraction of the frames a seedling must be found in
    pub min_frames: f64,
}

impl Default for PlateTracking {
    fn default() -> Self {
        PlateTracking {
            max_shift_px: 20.0,
            min_frames: 0.5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateGrowth {
    /// Measure velocity and REGR along the hypocotyl
    pub regr: bool,
    /// Time between the frames compared [hours]
    pub window_hours: f64,
    /// How far down from the apex [mm]
    pub max_mm: f64,
}

impl Default for PlateGrowth {
    fn default() -> Self {
        PlateGrowth {
            regr: true,
            window_hours: 4.0,
            max_mm: 12.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlatePlot {
    /// Colour range of the REGR map [% / h]
    pub regr_range: [f64; 2],
    /// Range of the tip angle charts [degrees; [0, 0]: from the values]
    pub tip_angle_range: [f64; 2],
    /// Colour range of the curvature map [degrees / mm]
    pub curvature_range: [f64; 2],
}

impl Default for PlatePlot {
    fn default() -> Self {
        PlatePlot {
            regr_range: [0.0, 0.6],
            tip_angle_range: [0.0, 0.0],
            curvature_range: [-60.0, 60.0],
        }
    }
}

/// The settings file `hq plate init` writes.
pub const TEMPLATE: &str = include_str!("../../plate.example.toml");

impl PlateConfig {
    /// Read a settings file. Relative paths in it are relative to the file.
    pub fn load(path: &Path) -> Result<Self> {
        let txt = std::fs::read_to_string(path)
            .with_context(|| format!("could not read the settings file {}", path.display()))?;
        let mut cfg = Self::parse(&txt).with_context(|| format!("in {}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        for p in [&mut cfg.data.images, &mut cfg.data.output] {
            if !p.as_os_str().is_empty() && p.is_relative() {
                *p = base.join(&*p);
            }
        }
        Ok(cfg)
    }

    pub fn parse(txt: &str) -> Result<Self> {
        let user: toml::Table = txt.parse().context("not a valid settings file")?;
        let known = toml::Table::try_from(PlateConfig::default())?;
        let mut bad = Vec::new();
        unknown_keys(&user, &known, "", &mut bad);
        if !bad.is_empty() {
            bail!(
                "unknown setting(s): {} [see plate.example.toml for the names]",
                bad.join(", ")
            );
        }
        let cfg: PlateConfig = user
            .try_into()
            .context("a setting has the wrong kind of value")?;
        cfg.bending.check()?;
        let d = &cfg.detection;
        if !(d.pix_per_mm > 0.0) || !(cfg.data.hours_per_frame > 0.0) {
            bail!("detection.pix_per_mm and data.hours_per_frame must be more than 0");
        }
        if !(0.0..=100.0).contains(&d.ridge_percentile)
            || !(0.0..=100.0).contains(&d.ridge_low_percentile)
            || d.ridge_low_percentile > d.ridge_percentile
        {
            bail!("detection: ridge_low_percentile <= ridge_percentile, both 0 to 100");
        }
        if !(cfg.tracking.min_frames >= 0.0 && cfg.tracking.min_frames <= 1.0) {
            bail!("tracking.min_frames is a fraction of the frames [0 to 1]");
        }
        Ok(cfg)
    }
}

/// Frames in the folder, in name order.
pub fn list_frames(dir: &Path, ext: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("could not open the image folder {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case(ext.trim_start_matches('.')))
        })
        .collect();
    v.sort();
    if v.is_empty() {
        bail!("no .{ext} frames in {}", dir.display());
    }
    Ok(v)
}

fn load_gray(p: &Path) -> Result<Gray> {
    Ok(Gray::from_image(&crate::image::Image::load(p)?))
}

/// How a seedling is used.
#[derive(Clone, Debug, PartialEq)]
pub enum Use {
    /// In the analysis and the averages
    Used,
    /// Left out automatically [the reason]
    Flagged(String),
    /// Left out by `select` / `exclude`
    NotSelected,
}

/// Everything `hq plate` found.
pub struct PlateResult {
    pub frames: Vec<PathBuf>,
    pub tracks: Vec<track::Track>,
    pub uses: Vec<Use>,
    pub distances_px: Vec<f64>,
    pub window: usize,
    pub growth: Vec<Option<regr::SeedlingGrowth>>,
    pub bending: Option<crate::bending::Bending>,
    /// Detections per frame [kept and rejected]
    pub counts: Vec<(usize, usize)>,
    /// 8-bit previews at half size [frame index, width, height, pixels]
    pub previews: Vec<(usize, usize, usize, Vec<u8>)>,
}

/// 8-bit image at half size, stretched from the 1st to the 99.8th
/// percentile.
fn preview(g: &Gray) -> (usize, usize, Vec<u8>) {
    let lo = filters::percentile(&g.d, 1.0);
    let hi = filters::percentile(&g.d, 99.8);
    let (w, h) = (g.w / 2, g.h / 2);
    let mut px = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = 0.25
                * (g.at(2 * y, 2 * x)
                    + g.at(2 * y + 1, 2 * x)
                    + g.at(2 * y, 2 * x + 1)
                    + g.at(2 * y + 1, 2 * x + 1));
            px[y * w + x] =
                (((v - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    (w, h, px)
}

/// Run the whole analysis.
pub fn run(cfg: &PlateConfig, log: &(dyn Fn(String) + Sync)) -> Result<PlateResult> {
    let frames = list_frames(&cfg.data.images, &cfg.data.extension)?;
    let nf = frames.len();
    log(format!("{nf} frames in {}", cfg.data.images.display()));
    let p = &cfg.detection;

    // 1. Detection, a few frames at a time [memory]
    let batch = rayon::current_num_threads().clamp(1, 4);
    let mut dets: Vec<Vec<detect::Detection>> = Vec::with_capacity(nf);
    for chunk in frames.chunks(batch) {
        let part: Vec<Result<Vec<detect::Detection>>> = chunk
            .par_iter()
            .map(|f| Ok(detect::detect(&load_gray(f)?, p)))
            .collect();
        for (r, f) in part.into_iter().zip(chunk) {
            let d = r.with_context(|| format!("in {}", f.display()))?;
            log(format!(
                "  {}: {} lines, {} kept",
                f.file_name().unwrap_or_default().to_string_lossy(),
                d.len(),
                d.iter().filter(|x| x.reject.is_empty()).count()
            ));
            dets.push(d);
        }
    }
    let counts: Vec<(usize, usize)> = dets
        .iter()
        .map(|d| (d.len(), d.iter().filter(|x| x.reject.is_empty()).count()))
        .collect();

    // 2. Tracking and numbers
    let tracks = track::track(dets, cfg.tracking.max_shift_px, cfg.tracking.min_frames);
    log(format!(
        "{} seedlings followed through the frames",
        tracks.len()
    ));
    if tracks.is_empty() {
        bail!("no seedling was found in enough frames [see tracking.min_frames and the detection settings]");
    }
    let maxn = tracks.len();
    for &k in cfg.data.select.iter().chain(&cfg.data.exclude) {
        if k == 0 || k > maxn {
            bail!("seedling {k} in select / exclude does not exist [1 to {maxn}]");
        }
    }

    // 3. Profiles along the stems, and previews [frames read again]
    let want_prev = |f: usize| cfg.data.previews || f == 0 || f == nf - 1;
    let mut profiles: Vec<Vec<Option<Vec<f64>>>> = vec![vec![None; nf]; tracks.len()];
    let mut previews = Vec::new();
    let idx: Vec<usize> = (0..nf).collect();
    for chunk in idx.chunks(batch) {
        let part: Vec<
            Result<(
                usize,
                Vec<Option<Vec<f64>>>,
                Option<(usize, usize, Vec<u8>)>,
            )>,
        > = chunk
            .par_iter()
            .map(|&f| {
                if !cfg.growth.regr && !want_prev(f) {
                    return Ok((f, Vec::new(), None));
                }
                let g = load_gray(&frames[f])?;
                let pr = if cfg.growth.regr {
                    tracks
                        .iter()
                        .map(|t| {
                            t.frames[f]
                                .as_ref()
                                .map(|d| regr::profile(&g, &d.path[d.ext..]))
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                Ok((f, pr, want_prev(f).then(|| preview(&g))))
            })
            .collect();
        for r in part {
            let (f, pr, pv) = r?;
            for (k, v) in pr.into_iter().enumerate() {
                profiles[k][f] = v;
            }
            if let Some((w, h, px)) = pv {
                previews.push((f, w, h, px));
            }
        }
    }

    // 4. Growth
    let ppm = p.pix_per_mm;
    let window = ((cfg.growth.window_hours / cfg.data.hours_per_frame).round() as usize).max(1);
    let s = regr::distances(cfg.growth.max_mm * ppm);
    let growth: Vec<Option<regr::SeedlingGrowth>> = if cfg.growth.regr {
        if window >= nf {
            bail!("growth.window_hours spans all {nf} frames: use a shorter window");
        }
        profiles
            .par_iter()
            .map(|pr| Some(regr::growth(pr, &s, window, cfg.data.hours_per_frame, ppm)))
            .collect()
    } else {
        vec![None; tracks.len()]
    };

    // 5. Who is analysed
    let uses: Vec<Use> = tracks
        .iter()
        .zip(&growth)
        .map(|(t, g)| {
            let n = t.number;
            if cfg.data.exclude.contains(&n)
                || (!cfg.data.select.is_empty() && !cfg.data.select.contains(&n))
            {
                Use::NotSelected
            } else if !cfg.data.select.is_empty() {
                Use::Used // picked by hand: used even when flagged
            } else {
                match g.as_ref().map(|g| g.flag.clone()).filter(|f| !f.is_empty()) {
                    Some(f) => Use::Flagged(f),
                    None => Use::Used,
                }
            }
        })
        .collect();
    log(format!(
        "{} used, {} left out automatically, {} not selected",
        uses.iter().filter(|u| **u == Use::Used).count(),
        uses.iter().filter(|u| matches!(u, Use::Flagged(_))).count(),
        uses.iter().filter(|u| **u == Use::NotSelected).count()
    ));

    // 6. Bending [midlines base to apex, x and y]
    let bending = if cfg.bending.any() {
        let mids: Vec<Vec<Vec<[f64; 2]>>> = tracks
            .iter()
            .map(|t| {
                t.frames
                    .iter()
                    .map(|d| {
                        d.as_ref().map_or(Vec::new(), |d| {
                            d.path.iter().rev().map(|q| [q[1], q[0]]).collect()
                        })
                    })
                    .collect()
            })
            .collect();
        let avg: Vec<bool> = uses.iter().map(|u| *u == Use::Used).collect();
        Some(crate::bending::analyse(&mids, &avg, &cfg.bending, ppm)?)
    } else {
        None
    };

    Ok(PlateResult {
        frames,
        tracks,
        uses,
        distances_px: s,
        window,
        growth,
        bending,
        counts,
        previews,
    })
}

/// Keys of `user` that `known` lacks, as dotted paths.
fn unknown_keys(
    user: &toml::Table,
    known: &toml::Table,
    pre: &str,
    out: &mut Vec<String>,
) {
    for (k, v) in user {
        let path = format!("{pre}{k}");
        match known.get(k) {
            None => out.push(path),
            Some(toml::Value::Table(kt)) => {
                if let toml::Value::Table(ut) = v {
                    unknown_keys(ut, kt, &format!("{path}."), out);
                }
            }
            Some(_) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_gives_the_defaults() {
        let c = PlateConfig::parse(TEMPLATE).unwrap();
        assert_eq!(
            toml::Table::try_from(&c).unwrap(),
            toml::Table::try_from(PlateConfig::default()).unwrap()
        );
        assert!(PlateConfig::parse("[detection]\nridge_percent = 9\n").is_err());
    }
}
