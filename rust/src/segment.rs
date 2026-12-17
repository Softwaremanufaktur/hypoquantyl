//! `hq segment`: upper and lower hypocotyl segmentation of many frames, as
//! `segmentFullHypocotyl` does it for each frame.
//!
//! The job JSON names the model export, the settings and a binary file of
//! float64 values [column-major] holding the upper images and lower masks.

use crate::image::Image;
use crate::lower::{mask2clipped_with, LowerParams};
use crate::matrix::Mat;
use crate::models::Store;
use crate::upper::{Prediction, UpperModels};
use anyhow::{bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Where one image sits in the data file.
#[derive(Clone, Debug, Deserialize)]
pub struct Slot {
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub rows: usize,
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub cols: usize,
    /// Position of the first value, counted in float64 values.
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub offset: usize,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SegmentParams {
    /// Keep the prediction of the other direction too.
    #[serde(default)]
    pub keep_both: bool,
    /// Force a direction [true: flipped]; none to compare both.
    #[serde(default)]
    pub flp: Option<bool>,
    /// Optimizer iterations: only 0 is ported.
    #[serde(default)]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub nopts: usize,
    #[serde(default = "d5")]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub dsz: usize,
    #[serde(default = "d5")]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub smth: usize,
    #[serde(default = "d151")]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub npts: usize,
}

fn d5() -> usize {
    5
}
fn d151() -> usize {
    151
}

#[derive(Clone, Debug, Deserialize)]
pub struct SegmentFrame {
    pub upper: Option<Slot>,
    pub lower: Option<Slot>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct SegmentJob {
    /// Folder with models.json and models.bin.
    pub models: PathBuf,
    /// Binary file with the images.
    pub data: PathBuf,
    pub params: SegmentParams,
    pub frames: Vec<SegmentFrame>,
}

#[derive(Clone, Debug, Serialize)]
pub struct UpperOut {
    pub to_flip: Option<bool>,
    pub init: Option<Prediction>,
    pub opt: Option<Prediction>,
    pub flp: Option<Prediction>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LowerOut {
    pub c: Vec<[f64; 2]>,
    pub m: Vec<[f64; 2]>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FrameOut {
    pub upper: UpperOut,
    pub lower: LowerOut,
}

#[derive(Clone, Debug, Serialize)]
pub struct SegmentResult {
    pub frames: Vec<FrameOut>,
}

pub fn read_segment_job(path: &Path) -> Result<SegmentJob> {
    let txt = std::fs::read_to_string(path)
        .with_context(|| format!("could not read {}", path.display()))?;
    let mut job: SegmentJob = serde_json::from_str(&txt)
        .with_context(|| format!("{} is not a segmentation job", path.display()))?;
    // Relative paths are relative to the job file
    let base = path.parent().unwrap_or(Path::new("."));
    if job.models.is_relative() {
        job.models = base.join(&job.models);
    }
    if job.data.is_relative() {
        job.data = base.join(&job.data);
    }
    Ok(job)
}

fn read_f64s(path: &Path) -> Result<Vec<f64>> {
    let raw = std::fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
    Ok(raw
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

fn slot(data: &[f64], s: &Slot) -> Result<Vec<f64>> {
    let n = s.rows * s.cols;
    if s.offset + n > data.len() {
        bail!("image data out of range [data file incomplete?]");
    }
    Ok(data[s.offset..s.offset + n].to_vec())
}

fn segment_frame(
    um: &UpperModels,
    lp: &LowerParams,
    p: &SegmentParams,
    data: &[f64],
    f: &SegmentFrame,
) -> FrameOut {
    let upper = match &f.upper {
        None => Err(anyhow::anyhow!("no upper image")),
        Some(s) => slot(data, s).and_then(|d| {
            um.segment(
                &Image::from_col_major(s.rows, s.cols, d),
                p.flp,
                p.keep_both,
            )
        }),
    };
    let upper = match upper {
        Ok(r) => UpperOut {
            to_flip: Some(r.to_flip),
            init: Some(r.init),
            opt: Some(r.opt),
            flp: r.flp,
            error: None,
        },
        Err(e) => UpperOut {
            to_flip: None,
            init: None,
            opt: None,
            flp: None,
            error: Some(format!("{e:#}")),
        },
    };
    let lower = match &f.lower {
        None => Err(anyhow::anyhow!("Lower mask empty")),
        Some(s) => slot(data, s).and_then(|d| {
            mask2clipped_with(
                &Mat {
                    rows: s.rows,
                    cols: s.cols,
                    data: d,
                },
                lp,
                &um.mline,
            )
        }),
    };
    let lower = match lower {
        Ok(r) => LowerOut {
            c: r.contour,
            m: r.midline,
            error: None,
        },
        Err(e) => LowerOut {
            c: Vec::new(),
            m: Vec::new(),
            error: Some(format!("{e:#}")),
        },
    };
    FrameOut { upper, lower }
}

/// Segment every frame of the job, in parallel. `log` gets progress lines.
pub fn run_segment_job(job: &SegmentJob, log: &(dyn Fn(&str) + Sync)) -> Result<SegmentResult> {
    if job.params.nopts > 0 {
        bail!(
            "the segmentation optimizer [nopts = {}] is not ported: set nopts = 0",
            job.params.nopts
        );
    }
    let st = Store::open(&job.models)?;
    let um = UpperModels::load(&st).context("loading the segmentation models")?;
    drop(st);
    let lp = LowerParams {
        dsz: job.params.dsz,
        smth: job.params.smth,
        npts: job.params.npts,
        seg_lengths: um.seg_lengths.clone(),
        ..LowerParams::default()
    };
    let data = read_f64s(&job.data)?;
    let n = job.frames.len();
    let done = std::sync::atomic::AtomicUsize::new(0);
    let frames = job
        .frames
        .par_iter()
        .map(|f| {
            let r = segment_frame(&um, &lp, &job.params, &data, f);
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k % 10 == 0 || k == n {
                log(&format!("Segmented {k} of {n} frames"));
            }
            r
        })
        .collect();
    Ok(SegmentResult { frames })
}
