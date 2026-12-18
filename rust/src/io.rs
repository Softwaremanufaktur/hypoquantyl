//! Files exchanged with MATLAB or other tools.
//!
//! Tracking input [`TrackJob`] lists, for each seedling, its frame image files
//! and the midline of each frame. MATLAB's `jsonencode` writes it directly.
//! Tracking output [`TrackOutput`] gives, for each seedling, the tracked
//! points of every frame pair as a flat list, which MATLAB reshapes.

use crate::curve::Curve;
use crate::image::Image;
use crate::kinematics::{process_seedling, KinematicsParams, SeedlingKinematics};
use crate::tracking::{track_seedling, TrackParams, Tracked};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Deserialize, Serialize)]
pub struct TrackJob {
    #[serde(default)]
    pub params: TrackParams,
    /// Also compute velocity and REGR [`trackingProcessor`] with these settings
    #[serde(default)]
    pub kinematics: Option<KinematicsParams>,
    pub seedlings: Vec<SeedlingInput>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct SeedlingInput {
    #[serde(default)]
    pub name: String,
    /// Image file of each frame [absolute, or relative to the job file]
    pub images: Vec<PathBuf>,
    /// Midline of each frame: a list of [x , y] points
    pub midlines: Vec<Vec<[f64; 2]>>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct TrackOutput {
    pub version: u32,
    pub params: TrackParams,
    pub seedlings: Vec<SeedlingOutput>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeedlingOutput {
    pub name: String,
    /// Number of frame pairs and of points per pair
    pub pairs: usize,
    pub points: usize,
    /// [pct , stretch , x , y] of each point, point by point, pair by pair
    pub data: Vec<f64>,
    pub seconds: f64,
    /// Velocity and REGR, when the job asked for them
    pub kinematics: Option<SeedlingKinematics>,
    /// Set when this seedling failed; the others still run
    pub error: Option<String>,
}

impl SeedlingOutput {
    pub fn tracked(&self) -> Vec<Vec<Tracked>> {
        self.data
            .chunks(4 * self.points.max(1))
            .map(|pair| {
                pair.chunks(4)
                    .map(|v| Tracked {
                        pct: v[0],
                        stretch: v[1],
                        x: v[2],
                        y: v[3],
                    })
                    .collect()
            })
            .collect()
    }
}

pub fn read_job(path: &Path) -> Result<TrackJob> {
    let txt = std::fs::read_to_string(path)
        .with_context(|| format!("could not read {}", path.display()))?;
    let mut job: TrackJob = serde_json::from_str(&txt)
        .with_context(|| format!("{} is not a valid tracking job", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    for s in &mut job.seedlings {
        for f in &mut s.images {
            if f.is_relative() {
                *f = base.join(&*f);
            }
        }
    }
    Ok(job)
}

/// Track one seedling; `log` gets progress lines.
pub fn run_seedling(
    s: &SeedlingInput,
    params: &TrackParams,
    kin: Option<&KinematicsParams>,
    log: &(dyn Fn(String) + Sync),
) -> SeedlingOutput {
    let t0 = Instant::now();
    let res = (|| -> Result<Vec<Vec<Tracked>>> {
        if s.midlines.len() > s.images.len() {
            bail!(
                "{} midlines but only {} images",
                s.midlines.len(),
                s.images.len()
            );
        }
        let npairs = s.midlines.len().saturating_sub(1);
        let ndone = std::sync::atomic::AtomicUsize::new(0);
        track_seedling(
            |i| Image::load(&s.images[i]),
            &s.midlines,
            params,
            |i| {
                let k = ndone.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                log(format!(
                    "| {} | Frame {} to {} of {:02} | {:02} points | [{} of {} done] [{:.1} s]",
                    s.name,
                    i + 1,
                    i + 2,
                    npairs,
                    params.npcts,
                    k,
                    npairs,
                    t0.elapsed().as_secs_f64()
                ));
            },
        )
    })();
    // Velocity and REGR from the tracked points
    let res = res.and_then(|f| {
        let k = match kin {
            Some(kp) => {
                let curves: Vec<Curve> = s.midlines[..f.len() + 1]
                    .iter()
                    .map(|m| Curve::new(m))
                    .collect::<Result<_>>()?;
                let k = process_seedling(&f, &curves, kp).context("velocity and REGR")?;
                log(format!(
                    "| {} | velocity and REGR: {} windows [{:.1} s]",
                    s.name,
                    k.fits.len(),
                    t0.elapsed().as_secs_f64()
                ));
                Some(k)
            }
            None => None,
        };
        Ok((f, k))
    });
    let seconds = t0.elapsed().as_secs_f64();
    match res {
        Ok((f, kinematics)) => SeedlingOutput {
            name: s.name.clone(),
            pairs: f.len(),
            points: params.npcts,
            data: f
                .iter()
                .flatten()
                .flat_map(|t| [t.pct, t.stretch, t.x, t.y])
                .collect(),
            seconds,
            kinematics,
            error: None,
        },
        Err(e) => SeedlingOutput {
            name: s.name.clone(),
            pairs: 0,
            points: params.npcts,
            data: Vec::new(),
            seconds,
            kinematics: None,
            error: Some(format!("{e:#}")),
        },
    }
}

/// Run a whole tracking job, seedling by seedling.
pub fn run_job(job: &TrackJob, log: &(dyn Fn(String) + Sync)) -> TrackOutput {
    let seedlings = job
        .seedlings
        .iter()
        .map(|s| run_seedling(s, &job.params, job.kinematics.as_ref(), log))
        .collect();
    TrackOutput {
        version: 1,
        params: job.params.clone(),
        seedlings,
    }
}
