//! Upper hypocotyl segmentation: contour and midline predicted from the
//! image by the neural nets, as `segmentUpperHypocotyl` does it with
//! `evaluateDirection` and `predictFromImage` [without the optimizer: nopts
//! must be 0].

use crate::contour::*;
use crate::image::Image;
use crate::midline::{Midline, MidlineParams, PcaMidline};
use crate::models::Store;
use crate::nets::{Cnn, Fitnet};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::Value;

/// Histogram normalization of `normalizeImageWithHistogram` with HQ.mat's
/// href.
#[derive(Clone, Debug)]
pub enum HistNorm {
    None,
    /// `simpleHistCorrect(img, thresh, nbins)`
    Simple {
        thresh: Vec<f64>,
        nbins: usize,
    },
}

impl HistNorm {
    pub fn apply(&self, img: &Image) -> Image {
        match self {
            HistNorm::None => img.clone(),
            HistNorm::Simple { thresh, nbins } => simple_hist_correct(img, thresh, *nbins),
        }
    }
}

/// `simpleHistCorrect`: stretch the grey levels so the largest run of
/// histogram bins holding more than thresh percent of the pixels spans 0 to
/// nbins - 1.
pub fn simple_hist_correct(img: &Image, thresh: &[f64], nbins: usize) -> Image {
    let top = (nbins - 1) as f64;
    let v: Vec<f64> = img
        .data
        .iter()
        .map(|&x| if x > top { top } else { x })
        .collect();
    let mut h = vec![0f64; nbins];
    for &x in &v {
        let b = ((x / top) * top + 0.5).floor().clamp(0.0, top) as usize;
        h[b] += 1.0;
    }
    let tot: f64 = h.iter().sum();
    let on: Vec<bool> = h
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let t = if thresh.len() == nbins {
                thresh[i]
            } else {
                thresh[0]
            };
            c / tot > t / 100.0
        })
        .collect();
    // bwlarge: the longest run [the first if tied]
    let (mut best, mut cur) = ((0usize, 0usize), (0usize, 0usize));
    for (i, &b) in on.iter().enumerate() {
        if b {
            if cur.1 == 0 {
                cur.0 = i;
            }
            cur.1 += 1;
            if cur.1 > best.1 {
                best = cur;
            }
        } else {
            cur.1 = 0;
        }
    }
    if best.1 == 0 {
        return Image::from_col_major(img.rows, img.cols, v.iter().map(|_| f64::NAN).collect());
    }
    // find() gives 1-based bin numbers, which the formula then uses as levels
    let (f0, f1) = ((best.0 + 1) as f64, (best.0 + best.1) as f64);
    Image::from_col_major(
        img.rows,
        img.cols,
        v.iter().map(|x| top * (x - f0) / (f1 - f0)).collect(),
    )
}

/// Score of a midline: kernel density of the PCA scores of the straightened
/// strip along it [`mscore`].
#[derive(Clone, Debug)]
pub struct MidlineScore {
    pub pca: Pca,
    pub ks: KsDensity,
    pub psz: usize,
}

impl MidlineScore {
    pub fn score(&self, img: &Image, m: &[[f64; 2]]) -> Result<f64> {
        let p = straightened_patch(img, m, self.psz);
        // pcaProject projects row by row when a row fits the eigenvectors,
        // and reads scores when a row is as long as the number of PCs
        if p.cols == self.pca.eig.rows || p.cols == self.pca.eig.cols {
            bail!(
                "midline strip rows have {} values, which pcaProject would not flatten",
                p.cols
            );
        }
        if p.data.len() != self.pca.mean.len() {
            bail!(
                "midline strip has {} values but the score model expects {}",
                p.data.len(),
                self.pca.mean.len()
            );
        }
        let s = self.pca.scores(&p.data, self.pca.eig.cols);
        Ok(self.ks.score(&s))
    }
}

pub struct UpperModels {
    pub nb: Cnn,
    pub nz: Vec<Cnn>,
    pub pz: Pca,
    pub nz_pcs: usize,
    pub nsegs: usize,
    pub nd: Vec<Fitnet>,
    pub pdp: Vec<Pca>,
    pub pdx: Pca,
    pub pdy: Pca,
    pub pdw: Pca,
    pub npx: usize,
    pub npy: usize,
    pub npw: usize,
    pub nsplt: usize,
    pub shapes: Vec<Shape>,
    /// Segment lengths of the contour [HQ.mat's slens]
    pub seg_lengths: Vec<usize>,
    /// Straighten the top and bottom after each iteration [toFix], with
    /// these segment lengths
    pub fix: Option<Vec<usize>>,
    /// HQ.mat's `mline`, also used for the lower hypocotyl
    pub mline: Midline,
    pub score: MidlineScore,
    pub hist: HistNorm,
}

fn struct_fields(v: &Value) -> Vec<(&String, &Value)> {
    v.as_object()
        .map(|o| o.iter().filter(|(k, _)| k.as_str() != "type").collect())
        .unwrap_or_default()
}

/// HQ.mat's `mline`: `nateMidline` or `pcaMidline` with the settings the
/// function handle captured.
pub fn load_midline(st: &Store) -> Result<Midline> {
    let ml = ["mline"];
    let text = st
        .hq("mline")
        .and_then(|h| h.get("text"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let num =
        |n: &str, d: f64| -> Result<f64> { Ok(st.opt_vec(st.var(&ml, n))?.map_or(d, |v| v[0])) };
    let seg_lengths: Vec<usize> = st
        .opt_vec(st.var(&ml, "seg_lengths"))?
        .unwrap_or_else(|| vec![53.0, 52.0, 53.0, 51.0])
        .iter()
        .map(|&x| x as usize)
        .collect();
    let mpts = num("mpts", 50.0)? as usize;
    if text.contains("nateMidline") {
        Ok(Midline::Nate {
            seg_lengths,
            params: MidlineParams {
                rho: num("rho", 5.0)?,
                edg: num("edg", 3.0)? as usize,
                res: num("res", 0.1)?,
                mpts,
            },
        })
    } else if text.contains("pcaMidline") {
        let load = |n: &str| -> Result<(Pca, usize, crate::matrix::Mat)> {
            let v = st.need(&ml, n)?;
            let (p, k, _) = st.pca(v).with_context(|| format!("midline model {n}"))?;
            let s = st.pca_scores(v)?.with_context(|| {
                format!(
                    "the model export has no training scores for the midline model {n}: \
                     run export_for_rust.m again [it saves them since Dec 2026]"
                )
            })?;
            Ok((p, k, s))
        };
        let (pcv, kc, cs) = load("pcv")?;
        let (pmv, km, ms) = load("pmv")?;
        let ncv = num("ncv", kc as f64)? as usize;
        let nmv = num("nmv", km as f64)? as usize;
        Ok(Midline::Pca(PcaMidline::new(
            pcv,
            &cs,
            pmv,
            &ms,
            ncv,
            nmv,
            seg_lengths,
            mpts,
        )?))
    } else {
        bail!("midline method '{text}' is not ported [nateMidline and pcaMidline are]")
    }
}

impl UpperModels {
    pub fn load(st: &Store) -> Result<UpperModels> {
        UpperModels::load_with_midline(st, None)
    }

    /// Load with another midline method than HQ.mat's [for checking the
    /// other steps].
    pub fn load_with_midline(st: &Store, mline: Option<Midline>) -> Result<UpperModels> {
        let cp = ["cpredict"];
        let nb = st
            .cnn(st.need(&["bpredict"], "Nb")?)
            .context("B-vector network Nb")?;
        let nzv = st.need(&["zpredict"], "Nz")?;
        let mut nz = Vec::new();
        for (k, v) in struct_fields(nzv) {
            nz.push(
                st.cnn(v)
                    .with_context(|| format!("Z-vector network Nz.{k}"))?,
            );
        }
        let (pz, nz_pcs, pzs) = st.pca(st.need(&["zpredict"], "pz")?).context("pz")?;
        let nsegs = pzs.get(1).copied().unwrap_or(0) / 4;

        let ndv = st.need(&cp, "Nd")?;
        let nitrs = struct_fields(ndv).len();
        let mut nd = Vec::new();
        for i in 1..=nitrs {
            let v = ndv
                .get(format!("N{i}"))
                .with_context(|| format!("Nd.N{i} missing"))?;
            nd.push(
                st.fitnet(v)
                    .with_context(|| format!("D-vector network Nd.N{i}"))?,
            );
        }
        let pdpv = st.need(&cp, "pdp")?;
        let ev = st.cell(pdpv.get("EigVecs").context("pdp.EigVecs")?)?;
        let mv = st.cell(pdpv.get("MeanVals").context("pdp.MeanVals")?)?;
        let mut pdp = Vec::new();
        for i in 0..nitrs {
            pdp.push(Pca {
                eig: st.mat(ev.get(i).context("pdp.EigVecs too short")?)?,
                mean: st.vec(mv.get(i).context("pdp.MeanVals too short")?)?,
            });
        }
        let (pdx, kx, _) = st.pca(st.need(&cp, "pdx")?).context("pdx")?;
        let (pdy, ky, _) = st.pca(st.need(&cp, "pdy")?).context("pdy")?;
        let pdwv = st.need(&cp, "pdw")?;
        let (pdw, kw, _) = st.pca(pdwv).context("pdw")?;
        let nsplt = (st.input_width(pdwv).context("pdw size")? as f64 / 2.0).round() as usize;
        let (npx, npy) = match st.opt_vec(st.var(&cp, "npxy"))? {
            None => (kx, ky),
            Some(v) if v.len() == 2 => (v[0] as usize, v[1] as usize),
            Some(v) => (v[0] as usize, v[0] as usize),
        };
        let npw = st
            .opt_vec(st.var(&cp, "npw"))?
            .map_or(kw, |v| v[0] as usize);
        let usz = |v: Vec<f64>| -> Vec<usize> { v.iter().map(|&x| x as usize).collect() };
        let fix = if st
            .opt_vec(st.var(&cp, "toFix"))?
            .is_some_and(|v| v[0] != 0.0)
        {
            Some(usz(st
                .opt_vec(st.var(&cp, "seg_lengths"))?
                .unwrap_or_else(|| vec![53.0, 52.0, 53.0, 51.0])))
        } else {
            None
        };
        let num_list = |name: &str, d: &[f64]| -> Result<Vec<f64>> {
            Ok(st.opt_vec(st.var(&cp, name))?.unwrap_or_else(|| d.to_vec()))
        };
        let shps: Vec<usize> = num_list("myShps", &[2.0, 3.0, 4.0])?
            .iter()
            .map(|&x| x as usize)
            .collect();
        let shapes = setup_shapes(&shps, &num_list("zoomLvl", &[0.5, 1.5])?)?;

        let mline = match mline {
            Some(m) => m,
            None => load_midline(st)?,
        };
        let seg_lengths = match st.opt_vec(st.hq("slens"))? {
            Some(v) => usz(v),
            None => mline.seg_lengths().to_vec(),
        };

        // Score: mgrade(mcnv(msample(img, m)))
        let score = MidlineScore {
            pca: Pca {
                eig: st.mat(st.need(&["mscore", "mcnv"], "mvecs")?)?,
                mean: st.vec(st.need(&["mscore", "mcnv"], "mmns")?)?,
            },
            ks: KsDensity::new(
                st.mat(st.need(&["mscore", "mgrade"], "z")?)?,
                st.vec(st.need(&["mscore", "mgrade"], "zs")?)?,
                &st.vec(st.need(&["mscore", "mgrade"], "bwid")?)?,
            )?,
            psz: st
                .opt_vec(st.var(&["mscore", "msample"], "psz"))?
                .map_or(20, |v| v[0] as usize),
        };

        // Histogram reference
        let hist = match st.hq("href") {
            Some(h) if h.get("type").and_then(Value::as_str) == Some("struct") => {
                let tag = st.text(h.get("Tag").context("href.Tag")?)?;
                let nbins = st.num(h.get("NumBins").context("href.NumBins")?)? as usize;
                match tag.as_str() {
                    "" => HistNorm::None,
                    "simple" => HistNorm::Simple {
                        thresh: st.vec(h.get("Data").context("href.Data")?)?,
                        nbins,
                    },
                    t => bail!("histogram matching method '{t}' is not ported yet"),
                }
            }
            _ => HistNorm::None,
        };

        Ok(UpperModels {
            nb,
            nz,
            pz,
            nz_pcs,
            nsegs,
            nd,
            pdp,
            pdx,
            pdy,
            pdw,
            npx,
            npy,
            npw,
            nsplt,
            shapes,
            seg_lengths,
            fix,
            mline,
            score,
            hist,
        })
    }
}

/// Intermediate values of one contour iteration [for checking].
#[derive(Clone, Debug)]
pub struct Step {
    pub zvec: Vec<ZRow>,
    pub projected: Vec<Vec<f64>>,
    pub dvec: Vec<[f64; 3]>,
    pub targets: Vec<[f64; 3]>,
    pub whole: Vec<[f64; 3]>,
    pub local: Vec<[f64; 3]>,
}

/// One prediction [the fields of segmentUpperHypocotyl's init, opt and flp].
#[derive(Clone, Debug, Serialize)]
pub struct Prediction {
    pub z: Vec<ZRow>,
    pub c: Vec<[f64; 2]>,
    pub m: Vec<[f64; 2]>,
    pub b: Vec<[f64; 2]>,
    pub g: f64,
}

impl Prediction {
    /// What evaluateDirection keeps when a direction fails.
    fn failed() -> Prediction {
        Prediction {
            z: Vec::new(),
            c: vec![[0.0, 0.0]],
            m: vec![[0.0, 0.0]],
            b: vec![[0.0, 0.0]],
            g: f64::INFINITY,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct UpperResult {
    pub to_flip: bool,
    pub init: Prediction,
    pub opt: Prediction,
    pub flp: Option<Prediction>,
}

/// Rows a..b [0-based, b excluded] of a column-major image.
fn rows_of(img: &Image, a: usize, b: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity((b - a) * img.cols);
    for c in 0..img.cols {
        out.extend_from_slice(&img.data[c * img.rows + a..c * img.rows + b]);
    }
    out
}

impl UpperModels {
    /// `predictFromImage(img, bpredict, zpredict, cpredict, mline, mscore)`
    pub fn predict(&self, img: &Image) -> Result<Prediction> {
        let bvec = self.bvec(img)?;
        let z = self.zvec(img, bvec)?;
        let c = self.contour(img, &z)?;
        let m = self.mline.trace(&c)?;
        let g = self.score.score(img, &m)?;
        Ok(Prediction {
            z,
            b: vec![m[0]],
            c,
            m,
            g,
        })
    }

    /// `predictBvectorFromImage`: x of the hypocotyl's base from the bottom
    /// 11 rows; y is 5 rows above the bottom.
    pub fn bvec(&self, img: &Image) -> Result<[f64; 2]> {
        let isz = img.rows;
        if isz < 11 {
            bail!("upper image has only {isz} rows");
        }
        let w = rows_of(img, isz - 11, isz);
        let bx = *self
            .nb
            .predict(&w, 11, img.cols)?
            .first()
            .context("Nb gave no output")?;
        Ok([bx, isz as f64 - 5.0])
    }

    /// `predictZvectorFromImage` moved by the B-vector: PC scores from the
    /// networks, back to [mid , tangent], with normals added.
    pub fn zvec(&self, img: &Image, bvec: [f64; 2]) -> Result<Vec<ZRow>> {
        let mut scores = Vec::new();
        for n in &self.nz {
            scores.extend(n.predict(&img.data, img.rows, img.cols)?);
        }
        if scores.len() != self.nz_pcs {
            bail!(
                "Z-vector networks gave {} scores for {} PCs",
                scores.len(),
                self.nz_pcs
            );
        }
        let k = self.nz_pcs.min(self.pz.eig.cols);
        let zp = Pca {
            eig: crate::matrix::Mat {
                rows: self.pz.eig.rows,
                cols: k,
                data: self.pz.eig.data[..self.pz.eig.rows * k].to_vec(),
            },
            mean: self.pz.mean.clone(),
        }
        .simulate(&scores[..k]);
        let n = self.nsegs;
        if zp.len() != 4 * n {
            bail!("Z-vector PCA gives {} values for {n} segments", zp.len());
        }
        let mm: Vec<[f64; 2]> = (0..n).map(|i| [zp[i], zp[2 * n + i]]).collect();
        let tt: Vec<[f64; 2]> = (0..n).map(|i| [zp[n + i], zp[3 * n + i]]).collect();
        let mut z = add_normal_vector(&mm, &tt);
        for r in &mut z {
            r[0] += bvec[0];
            r[1] += bvec[1];
        }
        Ok(z)
    }

    pub fn contour(&self, img: &Image, z0: &[ZRow]) -> Result<Vec<[f64; 2]>> {
        self.contour_traced(img, z0, None)
    }

    /// `displacementWindowPredictor(img, 'z', z, ...)`: contour from a
    /// Z-vector, refined once per D-vector network.
    /// The same, keeping every step of every iteration in `trace`.
    pub fn contour_traced(
        &self,
        img: &Image,
        z0: &[ZRow],
        mut trace: Option<&mut Vec<Step>>,
    ) -> Result<Vec<[f64; 2]>> {
        let pimg = PaddedImage::new(img);
        let mut z = z0.to_vec();
        let mut cpre: Vec<[f64; 3]> = Vec::new();
        for (itr, (net, pp)) in self.nd.iter().zip(&self.pdp).enumerate() {
            if itr > 0 {
                cpre = prepare_targets(&cpre, self.nsplt);
                let xy: Vec<[f64; 2]> = cpre.iter().map(|p| [p[0], p[1]]).collect();
                z = curve2framebundle(&xy);
            }
            let ptch = sample_core_patches(&pimg, &z, &self.shapes);
            if ptch.cols != pp.mean.len() {
                bail!(
                    "patches have {} values but the PCA of iteration {} expects {}",
                    ptch.cols,
                    itr + 1,
                    pp.mean.len()
                );
            }
            let mut d = Vec::with_capacity(z.len());
            let mut prj = Vec::with_capacity(z.len());
            let mut row = vec![0.0; ptch.cols];
            for e in 0..ptch.rows {
                for (j, r) in row.iter_mut().enumerate() {
                    *r = ptch.get(e, j);
                }
                let s = pp.scores(&row, pp.eig.cols);
                let o = net.predict(&s)?;
                if trace.is_some() {
                    prj.push(s);
                }
                d.push(match o.len() {
                    2 => [o[0], o[1], 1.0],
                    3 => [o[0], o[1], o[2]],
                    k => bail!("D-vector network gave {k} outputs"),
                });
            }
            let targets = compute_targets(&d, &z);
            let whole = whole_smoothing(&targets, &self.pdx, &self.pdy, self.npx, self.npy);
            let local = local_smoothing(&whole, self.nsplt, &self.pdw, self.npw);
            cpre = match &self.fix {
                Some(sl) => straighten_segment(&local, sl)?,
                None => local.clone(),
            };
            if let Some(t) = trace.as_deref_mut() {
                t.push(Step {
                    zvec: z.clone(),
                    projected: prj,
                    dvec: d,
                    targets,
                    whole,
                    local,
                });
            }
        }
        let mut c: Vec<[f64; 2]> = cpre.iter().map(|p| [p[0], p[1]]).collect();
        if let (Some(a), Some(b)) = (c.first().copied(), c.last().copied()) {
            if a != b {
                c.push(a);
            }
        }
        Ok(c)
    }

    /// `segmentUpperHypocotyl(img, ...)` with nopts = 0: histogram
    /// normalization, direction [unless forced], and the results moved back
    /// onto the original image when the flipped one was used.
    pub fn segment(
        &self,
        img: &Image,
        force_flip: Option<bool>,
        keep_both: bool,
    ) -> Result<UpperResult> {
        let img = self.hist.apply(img);
        let (to_flip, init, other) = match force_flip {
            None => {
                let org = self.predict(&img).unwrap_or_else(|_| Prediction::failed());
                let flp = self
                    .predict(&fliplr(&img))
                    .unwrap_or_else(|_| Prediction::failed());
                if org.g.is_infinite() && flp.g.is_infinite() {
                    // Surface the real error
                    self.predict(&img)?;
                }
                let to_flip = org.g >= flp.g;
                if to_flip {
                    (true, flp, Some(org))
                } else {
                    (false, org, Some(flp))
                }
            }
            Some(f) => {
                let im = if f { fliplr(&img) } else { img.clone() };
                (f, self.predict(&im)?, None)
            }
        };
        let isz = img.rows;
        let fix = |p: &Prediction| -> Result<Prediction> {
            if !to_flip {
                return Ok(p.clone());
            }
            let c = flip_and_slide(&p.c, &self.seg_lengths, isz)?;
            Ok(Prediction {
                z: contour2corestructure(&c, 25),
                m: flip_line(&p.m, isz),
                b: flip_line(&p.b, isz),
                c,
                g: p.g,
            })
        };
        let init = fix(&init)?;
        let flp = match (keep_both, other) {
            (true, Some(o)) => Some(fix(&o)?),
            _ => None,
        };
        Ok(UpperResult {
            to_flip,
            opt: init.clone(),
            init,
            flp,
        })
    }
}
