//! `hq run`: the whole of HypoQuantyl.m without MATLAB.
//!
//! For each genotype folder: find the seedlings in every frame and link
//! them across frames [imagePreprocessor], segment the upper and lower
//! hypocotyl of each seedling in each frame [hypocotylSegmenter], fix frames
//! segmented in the minority direction, put the midlines back onto the
//! frames [getDomainInputs_remote], track the midline points from frame to
//! frame and fit the growth curves [trackingToCondor], then average the
//! velocity and REGR over the seedlings [averageTracking]. Then, if asked
//! for, the bending of each seedling from its midlines [`crate::bending`].

use crate::bending::{analyse as analyse_bending, Bending};
use crate::config::Config;
use crate::flipfix::{fix_frame, minority_frames};
use crate::image::Image;
use crate::io::{run_seedling, SeedlingInput, SeedlingOutput};
use crate::kinematics::{average, Stats};
use crate::lower::{mask2clipped_with, LowerParams, LowerResult};
use crate::matrix::Mat;
use crate::models::Store;
use crate::prep::{
    crop_frame, find_seedlings, frame_mask, link_seedlings, PrepParams, RawSeedling,
};
use crate::remap::remap;
use crate::upper::{Prediction, UpperModels};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

/// A genotype: a folder of frames.
#[derive(Clone, Debug)]
pub struct Genotype {
    pub name: String,
    pub frames: Vec<PathBuf>,
}

/// One seedling in one frame, segmented and put back onto the frame.
#[derive(Clone, Debug, Default)]
pub struct FrameResult {
    /// Seedling box on the frame and the upper and lower boxes in it
    pub gbox: [f64; 4],
    pub ubox: [f64; 4],
    pub lbox: [f64; 4],
    /// Size of the seedling crop [rows , cols]
    pub ssize: (usize, usize),
    /// Upper hypocotyl segmented on the flipped image
    pub to_flip: Option<bool>,
    /// ...and switched by the flip fix
    pub flip_fixed: bool,
    /// Upper hypocotyl on the 201 x 201 image, and the other direction's
    /// prediction [flp]
    pub upper: Option<Prediction>,
    pub upper_other: Option<Prediction>,
    /// Lower hypocotyl on the 201 x 201 mask
    pub lower: Option<LowerResult>,
    pub lower_error: Option<String>,
    /// Midline [50 points] and contour on the frame
    pub midline: Vec<[f64; 2]>,
    pub contour: Vec<[f64; 2]>,
    /// Why this frame has no midline
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SeedlingResult {
    /// Seedling number [from 1, in the order MATLAB numbers them]
    pub number: usize,
    pub frames: Vec<FrameResult>,
    /// Tracking, velocity and REGR
    pub tracking: Option<SeedlingOutput>,
    pub error: Option<String>,
}

impl SeedlingResult {
    pub fn kinematics(&self) -> Option<&crate::kinematics::SeedlingKinematics> {
        self.tracking.as_ref()?.kinematics.as_ref()
    }
}

#[derive(Clone, Debug)]
pub struct GenotypeResult {
    pub genotype: Genotype,
    pub seedlings: Vec<SeedlingResult>,
    /// Seedling numbers in the average
    pub averaged: Vec<usize>,
    pub stats: Option<Stats>,
    /// Tip angles and curvature [when bending.tip_angle or .curvature]
    pub bending: Option<Bending>,
    /// First tracked frame [from 1]
    pub first_frame: usize,
    pub error: Option<String>,
}

/// Run times of the steps, for the summary.
#[derive(Clone, Debug, Default)]
pub struct Steps(pub Vec<(String, f64)>);

impl Steps {
    pub fn add(&mut self, name: &str, t: Instant) {
        let s = t.elapsed().as_secs_f64();
        match self.0.iter_mut().find(|(n, _)| n == name) {
            Some(e) => e.1 += s,
            None => self.0.push((name.to_string(), s)),
        }
    }
}

fn frames_in(dir: &Path, ext: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("could not read the folder {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case(ext))
        })
        .collect();
    v.sort();
    Ok(v)
}

/// Visible subfolders, sorted.
fn subfolders(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("could not read the folder {}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_dir()
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .collect();
    v.sort();
    Ok(v)
}

/// The image folder of the settings: `images`, or the first folder twice
/// down from `path_to_data/tset` as HypoQuantyl.m picks it.
pub fn image_folder(cfg: &Config) -> Result<PathBuf> {
    let d = &cfg.data;
    if !d.images.as_os_str().is_empty() {
        return Ok(d.images.clone());
    }
    if d.path_to_data.as_os_str().is_empty() {
        bail!("set data.images [or data.path_to_data and data.tset] in the settings file");
    }
    let mut p = d.path_to_data.join(&d.tset);
    for _ in 0..2 {
        p = subfolders(&p)?
            .into_iter()
            .next()
            .with_context(|| format!("no folder found in {}", p.display()))?;
    }
    Ok(p)
}

/// Genotypes in the image folder: its subfolders with frames, or the
/// folder itself if it holds frames.
pub fn find_genotypes(dir: &Path, ext: &str) -> Result<Vec<Genotype>> {
    let name = |p: &Path| {
        p.file_name()
            .map_or(String::new(), |n| n.to_string_lossy().into_owned())
    };
    let here = frames_in(dir, ext)?;
    if !here.is_empty() {
        return Ok(vec![Genotype {
            name: name(dir),
            frames: here,
        }]);
    }
    let mut out = Vec::new();
    for sub in subfolders(dir)? {
        let frames = frames_in(&sub, ext)?;
        if !frames.is_empty() {
            out.push(Genotype {
                name: name(&sub),
                frames,
            });
        }
    }
    if out.is_empty() {
        bail!(
            "no .{ext} frames in {} or its folders [check data.images and data.extension]",
            dir.display()
        );
    }
    Ok(out)
}

/// A frame as a matrix and its largest possible value [255 for 8-bit].
fn load_frame(path: &Path) -> Result<(Mat, f64)> {
    let img = Image::load(path)?;
    // The image type is not kept: values above 255 can only be 16-bit
    let mx = img.data.iter().cloned().fold(0.0, f64::max);
    let maxval = if mx <= 255.0 { 255.0 } else { 65535.0 };
    Ok((
        Mat {
            rows: img.rows,
            cols: img.cols,
            data: img.data,
        },
        maxval,
    ))
}

fn prep_params(cfg: &Config) -> PrepParams {
    let p = &cfg.preprocessing;
    PrepParams {
        seedling_size: p.seedling_size,
        hypocotyl_length: p.hypocotyl_length,
        bopen: p.min_speck,
        link_distance: p.link_distance,
    }
}

/// Everything that does not change between genotypes.
pub struct Pipeline<'a> {
    pub cfg: &'a Config,
    pub models: UpperModels,
    pub log: &'a (dyn Fn(&str) + Sync),
}

impl<'a> Pipeline<'a> {
    pub fn new(cfg: &'a Config, log: &'a (dyn Fn(&str) + Sync)) -> Result<Self> {
        let dir = cfg.models_dir();
        let st = Store::open(&dir).with_context(|| {
            format!(
                "loading the models from {} [set data.models in the settings file]",
                dir.display()
            )
        })?;
        let models = UpperModels::load(&st).context("loading the segmentation models")?;
        Ok(Pipeline { cfg, models, log })
    }

    /// Seedlings in every frame, linked into tracks: per seedling, the index
    /// of its detection in each frame.
    pub fn detect(&self, g: &Genotype) -> Result<(Vec<Vec<RawSeedling>>, Vec<Vec<usize>>)> {
        let pp = prep_params(self.cfg);
        let raw: Vec<Vec<RawSeedling>> = g
            .frames
            .par_iter()
            .map(|f| -> Result<Vec<RawSeedling>> {
                let (img, maxval) = load_frame(f)?;
                let bw = frame_mask(&img, maxval);
                find_seedlings(&bw, &pp)
                    .with_context(|| format!("finding seedlings in {}", f.display()))
            })
            .collect::<Result<_>>()?;
        let tracks = link_seedlings(&raw, &pp);
        Ok((raw, tracks))
    }

    /// Crop and segment every seedling in every frame [frames in parallel].
    pub fn segment(
        &self,
        g: &Genotype,
        raw: &[Vec<RawSeedling>],
        tracks: &[Vec<usize>],
    ) -> Result<Vec<Vec<FrameResult>>> {
        let cfg = self.cfg;
        let um = &self.models;
        let size = cfg.preprocessing.size;
        let force = cfg.segmentation.force_flip()?;
        let keep_both = cfg.segmentation.fix_flips;
        let lp = LowerParams {
            dsz: cfg.segmentation.dsz,
            smth: cfg.segmentation.smth,
            npts: cfg.segmentation.npts,
            seg_lengths: um.seg_lengths.clone(),
            ..LowerParams::default()
        };
        let nfrm = g.frames.len();
        let done = AtomicUsize::new(0);
        // [frame][seedling]
        let per_frame: Vec<Vec<FrameResult>> = g
            .frames
            .par_iter()
            .enumerate()
            .map(|(fi, f)| -> Result<Vec<FrameResult>> {
                let (img, maxval) = load_frame(f)?;
                let bw = frame_mask(&img, maxval);
                let out = tracks
                    .iter()
                    .map(|t| {
                        let s = &raw[fi][t[fi]];
                        let mut r = FrameResult::default();
                        let crops = match crop_frame(&img, &bw, s, cfg.preprocessing.buffer, size) {
                            Ok(c) => c,
                            Err(e) => {
                                r.error = Some(format!("{e:#}"));
                                return r;
                            }
                        };
                        r.gbox = crops.gbox;
                        r.ubox = crops.ubox;
                        r.lbox = crops.lbox;
                        r.ssize = (crops.simg.rows, crops.simg.cols);
                        let uimg = Image::from_col_major(
                            crops.uimg.rows,
                            crops.uimg.cols,
                            crops.uimg.data,
                        );
                        match um.segment(&uimg, force, keep_both) {
                            Ok(u) => {
                                r.to_flip = Some(u.to_flip);
                                r.upper = Some(u.init);
                                r.upper_other = u.flp;
                            }
                            Err(e) => r.error = Some(format!("upper hypocotyl: {e:#}")),
                        }
                        match mask2clipped_with(&crops.lmsk, &lp, &um.mline) {
                            Ok(l) => r.lower = Some(l),
                            Err(e) => r.lower_error = Some(format!("lower hypocotyl: {e:#}")),
                        }
                        r
                    })
                    .collect();
                let k = done.fetch_add(1, Ordering::Relaxed) + 1;
                if k % 10 == 0 || k == nfrm {
                    (self.log)(&format!("| {} | segmented {k} of {nfrm} frames", g.name));
                }
                Ok(out)
            })
            .collect::<Result<_>>()?;
        // [seedling][frame]
        Ok((0..tracks.len())
            .map(|si| per_frame.iter().map(|f| f[si].clone()).collect())
            .collect())
    }

    /// Flip fix [HypoQuantyl.m]: per seedling, frames segmented in the
    /// minority direction take the other direction's prediction.
    pub fn fix_flips(&self, frames: &mut [FrameResult]) -> Result<usize> {
        if !self.cfg.segmentation.fix_flips {
            return Ok(0);
        }
        let flips: Vec<bool> = frames.iter().filter_map(|f| f.to_flip).collect();
        let bad = minority_frames(&flips);
        let isz = self.cfg.preprocessing.size;
        let mut k = 0;
        let mut n = 0;
        for f in frames.iter_mut() {
            let Some(tf) = f.to_flip else { continue };
            if bad[k] {
                if let (Some(init), Some(other)) = (&f.upper, &f.upper_other) {
                    let (t, i, o) = fix_frame(tf, init, other, &self.models.seg_lengths, isz)?;
                    f.to_flip = Some(t);
                    f.upper = Some(i);
                    f.upper_other = Some(o);
                    f.flip_fixed = true;
                    n += 1;
                }
            }
            k += 1;
        }
        Ok(n)
    }

    /// Midline and contour on the frame [getDomainInputs_remote].
    pub fn remap(&self, f: &mut FrameResult) {
        if f.error.is_some() {
            return;
        }
        let Some(u) = &f.upper else { return };
        let size = self.cfg.preprocessing.size;
        let r = remap(
            f.ssize,
            (size, size),
            (size, size),
            f.gbox,
            f.ubox,
            f.lbox,
            (&u.c, &u.m),
            f.lower.as_ref().map(|l| (&l.contour[..], &l.midline[..])),
            &self.models.seg_lengths,
            self.cfg.segmentation.npts,
        );
        match r {
            Ok(r) => {
                f.midline = r.midline;
                f.contour = r.contour;
            }
            Err(e) => f.error = Some(format!("remapping: {e:#}")),
        }
    }

    /// Tracking, velocity and REGR of one seedling.
    pub fn track(&self, g: &Genotype, s: &SeedlingResult) -> Result<SeedlingOutput> {
        let tc = &self.cfg.tracking;
        let n = g.frames.len();
        let last = if tc.last_frame == 0 {
            n
        } else {
            tc.last_frame.min(n)
        };
        let first = tc.first_frame;
        if first >= last {
            bail!("tracking needs at least 2 frames [first_frame {first}, last_frame {last}]");
        }
        let rng = first - 1..last;
        if let Some((i, f)) = s.frames[rng.clone()]
            .iter()
            .enumerate()
            .find(|(_, f)| f.midline.is_empty())
        {
            bail!(
                "no midline in frame {}: {}",
                first + i,
                f.error.as_deref().unwrap_or("segmentation failed")
            );
        }
        let input = SeedlingInput {
            name: format!("{} | seedling {}", g.name, s.number),
            images: g.frames[rng.clone()].to_vec(),
            midlines: s.frames[rng].iter().map(|f| f.midline.clone()).collect(),
        };
        let log = |l: String| (self.log)(&l);
        let out = run_seedling(&input, &tc.params, Some(&self.cfg.kinematics), &log);
        match &out.error {
            Some(e) => bail!("{e}"),
            None => Ok(out),
        }
    }

    /// The whole pipeline for one genotype.
    pub fn run_genotype(&self, g: &Genotype, steps: &mut Steps) -> GenotypeResult {
        let mut res = GenotypeResult {
            genotype: g.clone(),
            seedlings: Vec::new(),
            averaged: Vec::new(),
            stats: None,
            bending: None,
            first_frame: self.cfg.tracking.first_frame,
            error: None,
        };
        let log = self.log;

        let t = Instant::now();
        let det = self.detect(g);
        steps.add("Preprocessing", t);
        let (raw, tracks) = match det {
            Ok(d) => d,
            Err(e) => {
                res.error = Some(format!("{e:#}"));
                return res;
            }
        };
        let nraw: usize = raw.iter().map(Vec::len).sum();
        log(&format!(
            "| {} | {} frames | {} seedling(s) found in every frame [{} detections] [{:.1} s]",
            g.name,
            g.frames.len(),
            tracks.len(),
            nraw,
            t.elapsed().as_secs_f64()
        ));
        if tracks.is_empty() {
            res.error = Some("no seedling was found in every frame".into());
            return res;
        }

        let t = Instant::now();
        let segs = match self.segment(g, &raw, &tracks) {
            Ok(s) => s,
            Err(e) => {
                res.error = Some(format!("{e:#}"));
                return res;
            }
        };
        steps.add("Segmentation", t);
        log(&format!(
            "| {} | segmented {} hypocotyls [{:.1} s]",
            g.name,
            segs.len() * g.frames.len(),
            t.elapsed().as_secs_f64()
        ));

        let t = Instant::now();
        for (si, mut frames) in segs.into_iter().enumerate() {
            let fixed = match self.fix_flips(&mut frames) {
                Ok(n) => n,
                Err(e) => {
                    log(&format!(
                        "| {} | seedling {} | flip fix failed: {e:#}",
                        g.name,
                        si + 1
                    ));
                    0
                }
            };
            if fixed > 0 {
                log(&format!(
                    "| {} | seedling {} | flipped {} frame(s) to the majority direction",
                    g.name,
                    si + 1,
                    fixed
                ));
            }
            frames.iter_mut().for_each(|f| self.remap(f));
            res.seedlings.push(SeedlingResult {
                number: si + 1,
                frames,
                tracking: None,
                error: None,
            });
        }
        steps.add("Remapping", t);

        let t = Instant::now();
        for s in &mut res.seedlings {
            match self.track(g, s) {
                Ok(o) => s.tracking = Some(o),
                Err(e) => {
                    log(&format!(
                        "| {} | seedling {} failed: {e:#}",
                        g.name, s.number
                    ));
                    s.error = Some(format!("{e:#}"));
                }
            }
        }

        // Average over the seedlings that worked and are not excluded
        let excl = &self.cfg.data.exclude;
        let use_: Vec<&SeedlingResult> = res
            .seedlings
            .iter()
            .filter(|s| !excl.contains(&s.number) && s.kinematics().is_some())
            .collect();
        res.averaged = use_.iter().map(|s| s.number).collect();
        let ks: Vec<_> = use_.iter().filter_map(|s| s.kinematics()).collect();
        if ks.is_empty() {
            res.error = Some("no seedling could be tracked [errors above]".into());
        } else {
            match average(&ks, &self.cfg.kinematics, None) {
                Ok(st) => res.stats = Some(st),
                Err(e) => res.error = Some(format!("averaging: {e:#}")),
            }
        }
        steps.add("Tracking, velocity, REGR", t);

        // Bending: every seedling with midlines, whether tracked or not
        let bp = &self.cfg.bending;
        if bp.any() && !res.seedlings.is_empty() {
            let t = Instant::now();
            let mids: Vec<Vec<Vec<[f64; 2]>>> = res
                .seedlings
                .iter()
                .map(|s| s.frames.iter().map(|f| f.midline.clone()).collect())
                .collect();
            let avg: Vec<bool> = res
                .seedlings
                .iter()
                .map(|s| !excl.contains(&s.number))
                .collect();
            match analyse_bending(&mids, &avg, bp, self.cfg.units.pix_per_mm) {
                Ok(b) => {
                    if let Some(ta) = &b.tip_angle {
                        let n = ta.mean.iter().filter(|v| !v.is_nan()).count();
                        log(&format!(
                            "| {} | tip angle in {} of {} frames",
                            g.name,
                            n,
                            g.frames.len()
                        ));
                    }
                    res.bending = Some(b);
                }
                Err(e) => log(&format!("| {} | bending failed: {e:#}", g.name)),
            }
            steps.add("Bending", t);
        }
        res
    }
}
