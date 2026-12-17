//! Tracking points along the midline from one frame to the next.
//!
//! Replaces `trackingWholeCurve.m`, `trackMidline.m`, `domainFinder.m`,
//! `trackingContext.m` and the parts of `sampleAtDomain.m`, `tbSampler.m`,
//! `tb2affine.m`, `sampleDomain.m` and `makeOperations.m` they use.
//!
//! For each point, a disk-shaped patch around the point on the source frame's
//! midline is compared with a patch on the target frame's midline. The
//! position along the target midline and a stretch along the midline are
//! searched [pattern search] to make the patches match best.

use crate::curve::Curve;
use crate::domain::disk;
use crate::image::Image;
use crate::matlab::colon;
use crate::optim::{patternsearch, PatternOptions};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Tracking settings. Names and defaults as in `hypoquantyl_parameters_script.m`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackParams {
    /// Number of points tracked along each midline
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub npcts: usize,
    /// Patch disk radius [pixels]
    pub dsk: f64,
    /// Patch disk resolution [points per radius and per angle]
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub dres: usize,
    /// Smallest and largest stretch along the midline
    pub symin: f64,
    pub symax: f64,
    /// Pattern search: iterations, function and step tolerance
    #[serde(deserialize_with = "crate::matlab::de_count")]
    pub itrs: usize,
    pub tolf: f64,
    pub tolx: f64,
    /// Search distance along the midline [pixels]
    pub dlt: f64,
    /// Eulerian [true: same points every frame] or Lagrangian [false: follow
    /// the tracked points]
    pub eul: bool,
}

impl Default for TrackParams {
    fn default() -> Self {
        TrackParams {
            npcts: 61,
            dsk: 12.0,
            dres: 130,
            symin: 1.0,
            symax: 1.3,
            itrs: 500,
            tolf: 1e-8,
            tolx: 1e-8,
            dlt: 20.0,
            eul: true,
        }
    }
}

/// One tracked point: `[fa , tpt]` in MATLAB.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct Tracked {
    /// Fraction along the target midline [0 = base, 1 = apex end]
    pub pct: f64,
    /// Stretch of the patch along the midline
    pub stretch: f64,
    /// Position on the target image [x = column, y = row]
    pub x: f64,
    pub y: f64,
}

/// Set-up shared by every point of one frame pair [`trackingContext`].
pub struct PairContext<'a> {
    pub isrc: &'a Image,
    pub itrg: &'a Image,
    pub src: &'a Curve,
    pub trg: &'a Curve,
    pub disk: &'a [[f64; 2]],
    pub params: &'a TrackParams,
}

fn unit(v: [f64; 2]) -> [f64; 2] {
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    [v[0] / l, v[1] / l]
}

/// Track one point at fraction `psrc` of the source midline [`domainFinder`].
pub fn track_point(ctx: &PairContext, psrc: f64) -> Result<Tracked> {
    let p = ctx.params;
    let zs = ctx
        .src
        .frame(psrc)
        .ok_or_else(|| anyhow!("source fraction {psrc} is outside the midline"))?;

    // Patch offsets around the source point, in image coordinates: the disk
    // scaled to the patch radius and turned to the midline's direction
    // [tb2affine + tbSampler, which use unit tangent and normal]
    let (tn, nn) = (unit(zs.t), unit(zs.n));
    let pad = ctx.isrc.rows as f64;
    let offs: Vec<[f64; 2]> = ctx
        .disk
        .iter()
        .map(|d| {
            let mut o = [0.0; 2];
            for i in 0..2 {
                let a = tn[i] * p.dsk * d[0] + nn[i] * p.dsk * d[1] + zs.p[i];
                o[i] = ((a + pad) - pad) - zs.p[i];
            }
            o
        })
        .collect();

    // Patch on the target midline at fraction v[0] with stretch v[1]. The
    // offsets are laid along the curve's own [interpolated] tangent and normal.
    let place = |f: &crate::curve::Frame, s: f64, o: &[f64; 2]| {
        let a = o[0] * s;
        [
            f.t[0] * a + f.n[0] * o[1] + f.p[0],
            f.t[1] * a + f.n[1] * o[1] + f.p[1],
        ]
    };

    // The source patch is fixed, so sample it once
    let psmpl: Vec<f64> = offs
        .iter()
        .map(|o| {
            let q = place(&zs, 1.0, o);
            ctx.isrc.interp(q[0], q[1])
        })
        .collect();

    // Largest offsets along and across the midline, to tell when a whole
    // target patch is inside the image
    let r0 = offs.iter().fold(0f64, |m, o| m.max(o[0].abs()));
    let r1 = offs.iter().fold(0f64, |m, o| m.max(o[1].abs()));
    let (cols, rows) = (ctx.itrg.cols as f64, ctx.itrg.rows as f64);

    let grade_at = |v: &[f64]| -> f64 {
        let Some(f) = ctx.trg.frame(v[0]) else {
            return f64::INFINITY;
        };
        let s = v[1];
        // Distance of any patch point from f.p, with a pixel to spare
        let reach = |i: usize| r0 * (s * f.t[i]).abs() + r1 * f.n[i].abs() + 1.0;
        let (rx, ry) = (reach(0), reach(1));
        let inside =
            f.p[0] - rx >= 1.0 && f.p[0] + rx < cols && f.p[1] - ry >= 1.0 && f.p[1] + ry < rows;
        let mut ss = 0.0;
        if inside {
            for (o, &s0) in offs.iter().zip(&psmpl) {
                let q = place(&f, s, o);
                let d = s0 - ctx.itrg.interp_inside(q[0], q[1]);
                ss += d * d;
            }
        } else {
            for (o, &s0) in offs.iter().zip(&psmpl) {
                let q = place(&f, s, o);
                let d = s0 - ctx.itrg.interp(q[0], q[1]);
                ss += d * d;
            }
        }
        ss.sqrt()
    };
    // The search polls some points more than once: grade each only once
    let mut seen: Vec<([u64; 2], f64)> = Vec::new();
    let grade = |v: &[f64]| -> f64 {
        let key = [v[0].to_bits(), v[1].to_bits()];
        if let Some(&(_, g)) = seen.iter().rev().find(|(k, _)| *k == key) {
            return g;
        }
        let g = grade_at(v);
        seen.push((key, g));
        g
    };

    // Search at most dlt pixels up or down the midline from the source point
    let alen = ctx.src.length(psrc, 1.0, 1000);
    let lb = [ctx.trg.apex_length(alen + p.dlt), p.symin];
    let ub = [ctx.trg.apex_length(alen - p.dlt), p.symax];

    let opts = PatternOptions {
        max_iter: p.itrs,
        tol_fun: p.tolf,
        tol_x: p.tolx,
        ..Default::default()
    };
    let r = patternsearch(grade, &[psrc, p.symin], &lb, &ub, &opts);
    let tpt = ctx
        .trg
        .point(r.x[0])
        .ok_or_else(|| anyhow!("tracked fraction {} is outside the midline", r.x[0]))?;
    Ok(Tracked {
        pct: r.x[0],
        stretch: r.x[1],
        x: tpt[0],
        y: tpt[1],
    })
}

/// Track every point from one frame to the next [`trackFramePair`].
pub fn track_pair(
    isrc: &Image,
    itrg: &Image,
    src: &Curve,
    trg: &Curve,
    pcts: &[f64],
    disk: &[[f64; 2]],
    params: &TrackParams,
) -> Result<Vec<Tracked>> {
    let ctx = PairContext {
        isrc,
        itrg,
        src,
        trg,
        disk,
        params,
    };
    pcts.par_iter().map(|&q| track_point(&ctx, q)).collect()
}

/// Fractions of the first points to track: `0 : 1/(npcts-1) : 1`.
pub fn initial_pcts(npcts: usize) -> Vec<f64> {
    if npcts < 2 {
        return vec![0.0; npcts];
    }
    colon(0.0, 1.0 / (npcts - 1) as f64, 1.0)
}

/// Track all points through all frames of one seedling [`trackingWholeCurve`].
///
/// `load(i)` gives frame i [from 0]. Frame pairs (i, i+1) for i in
/// `0 .. midlines.len() - 1` are tracked. Eulerian pairs run in parallel;
/// Lagrangian pairs run in order, since each uses the previous result. Points
/// of a pair always run in parallel. `done(i)` is called when pair i is done.
///
/// Returns, for each pair, the tracked points.
pub fn track_seedling<L, D>(
    load: L,
    midlines: &[Vec<[f64; 2]>],
    params: &TrackParams,
    done: D,
) -> Result<Vec<Vec<Tracked>>>
where
    L: Fn(usize) -> Result<Image> + Sync,
    D: Fn(usize) + Sync,
{
    if midlines.len() < 2 {
        bail!("tracking needs at least 2 frames");
    }
    let curves: Vec<Curve> = midlines
        .iter()
        .enumerate()
        .map(|(i, m)| Curve::new(m).with_context(|| format!("midline of frame {}", i + 1)))
        .collect::<Result<_>>()?;
    let disk = disk(params.dres);
    let pcts0 = initial_pcts(params.npcts);
    let npairs = curves.len() - 1;

    if params.eul {
        (0..npairs)
            .into_par_iter()
            .map(|i| {
                let isrc = load(i)?;
                let itrg = load(i + 1)?;
                let r = track_pair(
                    &isrc,
                    &itrg,
                    &curves[i],
                    &curves[i + 1],
                    &pcts0,
                    &disk,
                    params,
                )
                .with_context(|| format!("frames {} to {}", i + 1, i + 2))?;
                done(i);
                Ok(r)
            })
            .collect()
    } else {
        let mut out = Vec::with_capacity(npairs);
        let mut pcts = pcts0;
        let mut isrc = load(0)?;
        for i in 0..npairs {
            let itrg = load(i + 1)?;
            let r = track_pair(
                &isrc,
                &itrg,
                &curves[i],
                &curves[i + 1],
                &pcts,
                &disk,
                params,
            )
            .with_context(|| format!("frames {} to {}", i + 1, i + 2))?;
            pcts = r.iter().map(|t| t.pct).collect();
            out.push(r);
            isrc = itrg;
            done(i);
        }
        Ok(out)
    }
}
