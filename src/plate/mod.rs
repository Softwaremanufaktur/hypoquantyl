//! Hypocotyls on a whole plate, photographed over time [`hq run`].
//!
//! For photos where HypoQuantyl's models do not fit [many seedlings at low
//! resolution, e.g. a camera over a square plate]: finds every hypocotyl
//! in each frame [`detect`], follows them through the frames and numbers
//! them [`track`], measures growth from the marks moving along each stem
//! [`regr`], the bending with [`crate::bending`], and fits growth and
//! bending curves per seedling and per group [`fit`].
//!
//! Run 1 analyses every seedling found and writes `overview.png` with
//! their numbers; `select`, `exclude` and `groups` then pick seedlings by
//! number for the next run. The same images and detection settings give
//! the same numbers.

pub mod detect;
pub mod filters;
pub mod fit;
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
    pub fit: PlateFit,
    pub groups: Groups,
    pub plot: PlatePlot,
}

/// Fitted curves [see [`fit`]].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PlateFit {
    /// Growth curve through each seedling's velocity along the hypocotyl
    pub velocity: bool,
    /// Bending curve through each seedling's tip angle over time
    pub tip_angle: bool,
    /// Largest fitted velocity at the apex [x vmax; 1: no limit]
    pub apex_fraction: f64,
}

impl Default for PlateFit {
    fn default() -> Self {
        PlateFit {
            velocity: true,
            tip_angle: true,
            apex_fraction: 1.0,
        }
    }
}

/// Named groups of seedling numbers [e.g. genotypes], in the order written.
#[derive(Clone, Debug, Default)]
pub struct Groups(pub Vec<(String, Vec<usize>)>);

impl Serialize for Groups {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut m = s.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            m.serialize_entry(k, v)?;
        }
        m.end()
    }
}

impl<'de> Deserialize<'de> for Groups {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Groups;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("group names with lists of seedling numbers, e.g. Col-0 = [3, 4, 5]")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Groups, A::Error> {
                let mut v = Vec::new();
                while let Some((k, n)) = a.next_entry::<String, Vec<usize>>()? {
                    v.push((k, n));
                }
                Ok(Groups(v))
            }
        }
        d.deserialize_map(V)
    }
}

impl Groups {
    /// The group of seedling `n`, if any.
    pub fn of(&self, n: usize) -> Option<&str> {
        self.0
            .iter()
            .find(|(_, v)| v.contains(&n))
            .map(|(k, _)| k.as_str())
    }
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
    /// End each midline where the hypocotyl meets the root [seed coat or
    /// where the line gets thinner]
    pub cut_root: bool,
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
            cut_root: true,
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

/// The settings file `hq init` writes.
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

    /// Folder the results of this run go to: `output`/<name of the image
    /// folder>, e.g. images = ".../sarah/tiff_Doro" gives
    /// hq_plate_output/tiff_Doro.
    pub fn result_dir(&self) -> PathBuf {
        let imgs = &self.data.images;
        let name = imgs
            .file_name()
            .map(|n| n.to_os_string())
            .or_else(|| {
                // "." or ".." : the name of the folder it stands for
                imgs.canonicalize()
                    .ok()
                    .and_then(|p| p.file_name().map(|n| n.to_os_string()))
            })
            .unwrap_or_else(|| "images".into());
        self.data.output.join(name)
    }

    pub fn parse(txt: &str) -> Result<Self> {
        let user: toml::Table = txt.parse().context("not a valid settings file")?;
        let known = toml::Table::try_from(PlateConfig::default())?;
        let mut bad = Vec::new();
        // Group names are the user's own
        let mut chk = user.clone();
        chk.remove("groups");
        unknown_keys(&chk, &known, "", &mut bad);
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
        if !(cfg.fit.apex_fraction >= 0.0 && cfg.fit.apex_fraction <= 1.0) {
            bail!("fit.apex_fraction is a fraction of vmax [0 to 1; 1: no limit]");
        }
        let mut seen = std::collections::HashMap::new();
        for (name, v) in &cfg.groups.0 {
            if name.trim().is_empty() || v.is_empty() {
                bail!("groups: each group needs a name and at least one seedling number");
            }
            for &n in v {
                if let Some(other) = seen.insert(n, name) {
                    bail!("groups: seedling {n} is in both '{other}' and '{name}'");
                }
                if cfg.data.exclude.contains(&n) {
                    bail!("groups: seedling {n} of '{name}' is also in data.exclude");
                }
            }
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

/// Everything `hq run` found.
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
    pub fits: Fits,
}

/// Fitted curves.
#[derive(Default)]
pub struct Fits {
    /// Per seedling [None: not analysed, too few points or switched off]
    pub growth: Vec<Option<fit::Fit>>,
    pub bending: Vec<Option<fit::Fit>>,
    pub groups: Vec<GroupFit>,
}

/// A group's fits, through the mean curve of its seedlings.
pub struct GroupFit {
    pub name: String,
    /// Seedlings [indexes into the tracks]
    pub members: Vec<usize>,
    pub growth: Option<fit::Fit>,
    pub bending: Option<fit::Fit>,
}

/// Velocity [mm / h] of seedling `i` along `dist_mm`, if measured.
fn velocity_of(growth: &[Option<regr::SeedlingGrowth>], i: usize) -> Option<&[f64]> {
    growth[i].as_ref()?.velocity.as_deref()
}

fn fit_all(
    cfg: &PlateConfig,
    tracks: &[track::Track],
    uses: &[Use],
    growth: &[Option<regr::SeedlingGrowth>],
    bending: Option<&crate::bending::Bending>,
    s: &[f64],
    nf: usize,
) -> Fits {
    let ppm = cfg.detection.pix_per_mm;
    let dist: Vec<f64> = s.iter().map(|d| d / ppm).collect();
    let hours: Vec<f64> = (0..nf)
        .map(|f| f as f64 * cfg.data.hours_per_frame)
        .collect();
    let af = cfg.fit.apex_fraction;
    let angle_of = |i: usize| -> Option<&[f64]> {
        let b = bending?;
        b.tip_angle.as_ref()?;
        Some(&b.seedlings[i].tip_angle[..])
    };
    let n = tracks.len();
    let per: Vec<(Option<fit::Fit>, Option<fit::Fit>)> = (0..n)
        .into_par_iter()
        .map(|i| {
            if uses[i] != Use::Used {
                return (None, None);
            }
            let g = cfg
                .fit
                .velocity
                .then(|| velocity_of(growth, i).and_then(|v| fit::fit_growth(&dist, v, af)))
                .flatten();
            let b = cfg
                .fit
                .tip_angle
                .then(|| angle_of(i).and_then(|a| fit::fit_bending(&hours, a)))
                .flatten();
            (g, b)
        })
        .collect();
    let (gfit, bfit): (Vec<_>, Vec<_>) = per.into_iter().unzip();
    let vel: Vec<Option<&[f64]>> = (0..n).map(|i| velocity_of(growth, i)).collect();
    let ang: Vec<Option<&[f64]>> = (0..n).map(angle_of).collect();
    let groups = cfg
        .groups
        .0
        .par_iter()
        .map(|(name, nums)| {
            let members: Vec<usize> = nums
                .iter()
                .filter_map(|&k| tracks.iter().position(|t| t.number == k))
                .collect();
            // The group's mean curve [its seedlings share the distances and
            // times, so this fit equals the one through all their points;
            // R2 then says how well the curve fits the mean]
            let pool = |get: &[Option<&[f64]>], x: &[f64]| {
                let rows: Vec<&[f64]> = members.iter().filter_map(|&i| get[i]).collect();
                if rows.is_empty() {
                    return (Vec::new(), Vec::new());
                }
                (x.to_vec(), regr::mean_sem(&rows).0)
            };
            let growth = cfg
                .fit
                .velocity
                .then(|| {
                    let (x, y) = pool(&vel, &dist);
                    fit::fit_growth(&x, &y, af)
                })
                .flatten();
            let bending = cfg
                .fit
                .tip_angle
                .then(|| {
                    let (x, y) = pool(&ang, &hours);
                    fit::fit_bending(&x, &y)
                })
                .flatten();
            GroupFit {
                name: name.clone(),
                members,
                growth,
                bending,
            }
        })
        .collect();
    Fits {
        growth: gfit,
        bending: bfit,
        groups,
    }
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
    let mut tracks = track::track(dets, cfg.tracking.max_shift_px, cfg.tracking.min_frames);
    if p.cut_root {
        track::cut_at_junctions(&mut tracks, p.pix_per_mm);
        let cut = tracks
            .iter()
            .filter(|t| t.frames.iter().flatten().any(|d| d.junction.is_some()))
            .count();
        log(format!(
            "root-shoot junction found for {cut} of {} seedlings",
            tracks.len()
        ));
    }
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
    for (name, v) in &cfg.groups.0 {
        if let Some(k) = v.iter().find(|&&k| k == 0 || k > maxn) {
            bail!("seedling {k} of group '{name}' does not exist [1 to {maxn}]");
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
            // Picked by hand [select or a group]: used even when flagged
            let picked = cfg.data.select.contains(&n) || cfg.groups.of(n).is_some();
            if cfg.data.exclude.contains(&n) {
                Use::NotSelected
            } else if picked {
                Use::Used
            } else if !cfg.data.select.is_empty() {
                Use::NotSelected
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

    // 7. Fitted curves: each analysed seedling, and each group [its mean
    //    curve]
    let fits = fit_all(cfg, &tracks, &uses, &growth, bending.as_ref(), &s, nf);
    if !cfg.groups.0.is_empty() {
        for g in &fits.groups {
            log(format!(
                "Group {}: {} seedlings{}{}",
                g.name,
                g.members.len(),
                g.growth
                    .as_ref()
                    .map_or(String::new(), |f| format!(", growth curve R2 {:.2}", f.r2)),
                g.bending
                    .as_ref()
                    .map_or(String::new(), |f| format!(", bending curve R2 {:.2}", f.r2)),
            ));
        }
    }

    Ok(PlateResult {
        fits,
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
fn unknown_keys(user: &toml::Table, known: &toml::Table, pre: &str, out: &mut Vec<String>) {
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

    #[test]
    fn results_go_to_a_folder_named_after_the_images() {
        let mut c = PlateConfig::default();
        c.data.images = PathBuf::from("/Users/me/hypo/sarah/tiff_Doro");
        assert_eq!(c.result_dir(), PathBuf::from("hq_plate_output/tiff_Doro"));
        c.data.images = PathBuf::from("/Users/me/hypo/sarah/tiff_Doro/");
        assert_eq!(c.result_dir(), PathBuf::from("hq_plate_output/tiff_Doro"));
    }
}
