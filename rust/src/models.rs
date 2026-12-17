//! Reading the models export_for_rust.m writes [rust/export/models.json and
//! models.bin].
//!
//! The JSON mirrors HQ.mat: every value is an object with a "type". Numbers
//! live in the binary file [float64, column-major] and the JSON gives their
//! size and offset. Function handles keep the variables they captured, so
//! the settings a handle really uses are read from there; "ref" entries
//! point back to a top-level model of the same name.

use crate::contour::Pca;
use crate::matrix::Mat;
use crate::nets::{Cnn, FitLayer, Fitnet, Layer, Process, Transfer};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::path::Path;

pub struct Store {
    pub root: Value,
    bin: Vec<f64>,
}

fn ty(v: &Value) -> &str {
    v.get("type").and_then(Value::as_str).unwrap_or("")
}

fn usizes(v: &Value) -> Vec<usize> {
    match v {
        Value::Array(a) => a
            .iter()
            .filter_map(Value::as_f64)
            .map(|x| x as usize)
            .collect(),
        Value::Number(n) => n.as_f64().map(|x| vec![x as usize]).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// Plain JSON array of up to 4 numbers [layer settings], padded with `fill`.
fn arr<const N: usize>(v: Option<&Value>, fill: usize) -> [usize; N] {
    let u = v.map(usizes).unwrap_or_default();
    std::array::from_fn(|i| {
        u.get(i)
            .copied()
            .unwrap_or_else(|| if u.len() == 1 { u[0] } else { fill })
    })
}

impl Store {
    pub fn open(dir: &Path) -> Result<Store> {
        Store::open_named(dir, "models")
    }

    /// A store from JSON and numbers already in memory.
    pub fn from_parts(root: Value, bin: Vec<f64>) -> Store {
        Store { root, bin }
    }

    /// `<stem>.json` and `<stem>.bin` [models or reference].
    pub fn open_named(dir: &Path, stem: &str) -> Result<Store> {
        let jf = dir.join(format!("{stem}.json"));
        let bf = dir.join(format!("{stem}.bin"));
        let text = std::fs::read_to_string(&jf).with_context(|| {
            format!(
                "could not read {} [run export_for_rust.m in MATLAB once]",
                jf.display()
            )
        })?;
        let root: Value = serde_json::from_str(&text).context("models.json")?;
        let raw = std::fs::read(&bf).with_context(|| format!("could not read {}", bf.display()))?;
        let bin = raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(Store { root, bin })
    }

    /// Top-level variable of HQ.mat.
    pub fn hq(&self, name: &str) -> Option<&Value> {
        self.root.get("hq")?.get(name)
    }

    /// Follow a "ref" to the top-level variable.
    pub fn resolve<'a>(&'a self, v: &'a Value) -> &'a Value {
        if ty(v) == "ref" {
            if let Some(t) = v
                .get("name")
                .and_then(Value::as_str)
                .and_then(|n| self.hq(n))
            {
                return t;
            }
        }
        v
    }

    /// A variable captured by a function handle [`handle` may be a path of
    /// nested handles], else the top-level variable of the same name.
    pub fn var(&self, handles: &[&str], name: &str) -> Option<&Value> {
        if !handles.is_empty() {
            let mut h = self.hq(handles[0]);
            for n in &handles[1..] {
                h = h
                    .and_then(|x| x.get("workspace"))
                    .and_then(|w| w.get(*n))
                    .map(|x| self.resolve(x));
            }
            if let Some(v) = h.and_then(|x| x.get("workspace")).and_then(|w| w.get(name)) {
                return Some(self.resolve(v));
            }
        }
        self.hq(name)
    }

    pub fn need(&self, handles: &[&str], name: &str) -> Result<&Value> {
        self.var(handles, name).ok_or_else(|| {
            anyhow!(
                "{name} not found in the model export{}",
                if handles.is_empty() {
                    String::new()
                } else {
                    format!(" [looked in {}]", handles.join("/"))
                }
            )
        })
    }

    /// Size and values of a numeric array.
    pub fn nd(&self, v: &Value) -> Result<(Vec<usize>, Vec<f64>)> {
        let v = self.resolve(v);
        match ty(v) {
            "mat" => {
                let size = usizes(v.get("size").unwrap_or(&Value::Null));
                let n: usize = size.iter().product();
                let off = v.get("offset").and_then(Value::as_f64).unwrap_or(-1.0);
                if off < 0.0 || off as usize + n > self.bin.len() {
                    bail!("model data out of range [models.bin incomplete?]");
                }
                let o = off as usize;
                Ok((size, self.bin[o..o + n].to_vec()))
            }
            t => bail!("expected numbers, found {t}"),
        }
    }

    pub fn vec(&self, v: &Value) -> Result<Vec<f64>> {
        Ok(self.nd(v)?.1)
    }

    pub fn num(&self, v: &Value) -> Result<f64> {
        self.vec(v)?
            .first()
            .copied()
            .ok_or_else(|| anyhow!("empty value"))
    }

    /// Numbers, or None if the value is empty.
    pub fn opt_vec(&self, v: Option<&Value>) -> Result<Option<Vec<f64>>> {
        match v {
            None => Ok(None),
            Some(v) => {
                let x = self.vec(v)?;
                Ok(if x.is_empty() { None } else { Some(x) })
            }
        }
    }

    /// 2-D matrix [higher dimensions folded into the columns].
    pub fn mat(&self, v: &Value) -> Result<Mat> {
        let (size, data) = self.nd(v)?;
        let rows = size.first().copied().unwrap_or(0);
        let cols = if rows == 0 { 0 } else { data.len() / rows };
        Ok(Mat { rows, cols, data })
    }

    pub fn text(&self, v: &Value) -> Result<String> {
        let v = self.resolve(v);
        match ty(v) {
            "text" => Ok(v
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()),
            t => bail!("expected text, found {t}"),
        }
    }

    pub fn cnn(&self, v: &Value) -> Result<Cnn> {
        let v = self.resolve(v);
        if ty(v) != "cnn" {
            bail!("expected a convolutional network, found {}", ty(v));
        }
        if v.get("connections").is_some() {
            bail!("DAG networks are not supported");
        }
        let f32s = |x: &Value| -> Result<Vec<f32>> {
            Ok(self.vec(x)?.into_iter().map(|a| a as f32).collect())
        };
        let mut layers = Vec::new();
        for l in v
            .get("layers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let g = |k: &str| l.get(k).ok_or_else(|| anyhow!("layer field {k} missing"));
            let lt = l.get("type").and_then(Value::as_str).unwrap_or("");
            layers.push(match lt {
                "input" => {
                    let norm = l
                        .get("normalization")
                        .and_then(Value::as_str)
                        .unwrap_or("none");
                    let mean = match norm {
                        "none" => None,
                        "zerocenter" => Some(f32s(g("mean")?)?),
                        _ => bail!("image input normalization '{norm}' is not supported"),
                    };
                    Layer::Input {
                        size: arr::<3>(l.get("inputSize"), 1),
                        mean,
                    }
                }
                "conv" => Layer::Conv {
                    wsize: arr::<4>(l.get("wsize"), 1),
                    weights: f32s(g("weights")?)?,
                    bias: f32s(g("bias")?)?,
                    stride: arr::<2>(l.get("stride"), 1),
                    dilation: arr::<2>(l.get("dilation"), 1),
                    padding: arr::<4>(l.get("padding"), 0),
                },
                "batchnorm" => Layer::BatchNorm {
                    mean: f32s(g("mean")?)?,
                    variance: f32s(g("variance")?)?,
                    offset: f32s(g("offset")?)?,
                    scale: f32s(g("scale")?)?,
                    epsilon: g("epsilon")?.as_f64().unwrap_or(1e-5) as f32,
                },
                "relu" => Layer::Relu,
                "leakyrelu" => Layer::LeakyRelu(g("scale")?.as_f64().unwrap_or(0.01) as f32),
                "maxpool" => Layer::MaxPool {
                    pool: arr::<2>(l.get("poolSize"), 1),
                    stride: arr::<2>(l.get("stride"), 1),
                    padding: arr::<4>(l.get("padding"), 0),
                },
                "avgpool" => Layer::AvgPool {
                    pool: arr::<2>(l.get("poolSize"), 1),
                    stride: arr::<2>(l.get("stride"), 1),
                    padding: arr::<4>(l.get("padding"), 0),
                },
                "fc" => {
                    let (size, w) = self.nd(g("weights")?)?;
                    Layer::FullyConnected {
                        weights: w.into_iter().map(|a| a as f32).collect(),
                        bias: f32s(g("bias")?)?,
                        out: size.first().copied().unwrap_or(1),
                    }
                }
                "dropout" | "regression" => Layer::Identity,
                _ => bail!(
                    "network layer {} is not supported",
                    l.get("class").and_then(Value::as_str).unwrap_or(lt)
                ),
            });
        }
        Ok(Cnn { layers })
    }

    pub fn fitnet(&self, v: &Value) -> Result<Fitnet> {
        let v = self.resolve(v);
        if ty(v) != "fitnet" {
            bail!(
                "expected a shallow network, found {} [export with path2subs = 2 so HQ.mat keeps network objects]",
                ty(v)
            );
        }
        if v.get("chain").and_then(Value::as_bool) == Some(false) {
            bail!("only shallow networks with layers in a chain are supported");
        }
        let procs = |k: &str| -> Result<Vec<Process>> {
            let mut out = Vec::new();
            for p in v.get(k).and_then(Value::as_array).into_iter().flatten() {
                let g = |n: &str| p.get(n).ok_or_else(|| anyhow!("{n} missing"));
                let f = p.get("fcn").and_then(Value::as_str).unwrap_or("");
                out.push(match f {
                    "mapminmax" => Process::MapMinMax {
                        xoffset: self.vec(g("xoffset")?)?,
                        gain: self.vec(g("gain")?)?,
                        ymin: g("ymin")?.as_f64().unwrap_or(-1.0),
                    },
                    "mapstd" => Process::MapStd {
                        xoffset: self.vec(g("xoffset")?)?,
                        gain: self.vec(g("gain")?)?,
                        yoffset: g("yoffset")?.as_f64().unwrap_or(0.0),
                    },
                    "removeconstantrows" => Process::RemoveConstantRows {
                        keep: self
                            .vec(g("keep")?)?
                            .into_iter()
                            .map(|x| x as usize)
                            .collect(),
                        remove: self
                            .vec(g("remove")?)?
                            .into_iter()
                            .map(|x| x as usize)
                            .collect(),
                        value: self.vec(g("value")?)?,
                        xrows: g("xrows")?.as_f64().unwrap_or(0.0) as usize,
                    },
                    _ => bail!("network processing function {f} is not supported"),
                });
            }
            Ok(out)
        };
        let mut layers = Vec::new();
        for l in v
            .get("layers")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let (size, w) = self.nd(l.get("weights").context("weights")?)?;
            layers.push(FitLayer {
                weights: w,
                rows: size.first().copied().unwrap_or(0),
                bias: self.vec(l.get("bias").context("bias")?)?,
                transfer: Transfer::from_name(
                    l.get("transfer").and_then(Value::as_str).unwrap_or(""),
                )?,
            });
        }
        Ok(Fitnet {
            input: procs("input")?,
            layers,
            output: procs("output")?,
        })
    }

    /// PCA model: eigenvectors, means, NumberOfPCs and the size of the data
    /// it was built from.
    pub fn pca(&self, v: &Value) -> Result<(Pca, usize, Vec<usize>)> {
        let v = self.resolve(v);
        if ty(v) != "pca" {
            bail!("expected a PCA model, found {}", ty(v));
        }
        let p = Pca {
            eig: self.mat(v.get("eigVecs").context("eigVecs")?)?,
            mean: self.vec(v.get("meanVals").context("meanVals")?)?,
        };
        let k = v
            .get("numberOfPCs")
            .and_then(Value::as_f64)
            .unwrap_or(p.eig.cols as f64) as usize;
        let size = usizes(v.get("inputSize").unwrap_or(&Value::Null));
        Ok((p, k, size))
    }

    /// Training scores of a PCA [`PCAScores`], if the export has them.
    pub fn pca_scores(&self, v: &Value) -> Result<Option<Mat>> {
        match self.resolve(v).get("scores") {
            Some(s) => Ok(Some(self.mat(s)?)),
            None => Ok(None),
        }
    }

    /// Number of entries [the data size] of an `InputData` field or a PCA.
    pub fn input_width(&self, v: &Value) -> Option<usize> {
        let v = self.resolve(v);
        match ty(v) {
            "pca" => usizes(v.get("inputSize")?).get(1).copied(),
            "struct" => {
                let d = v.get("InputData")?;
                usizes(d.get("size")?).get(1).copied()
            }
            _ => None,
        }
    }

    /// Items of a cell array.
    pub fn cell<'a>(&'a self, v: &'a Value) -> Result<Vec<&'a Value>> {
        let v = self.resolve(v);
        if ty(v) != "cell" {
            bail!("expected a cell array, found {}", ty(v));
        }
        Ok(v.get("items")
            .and_then(Value::as_array)
            .map(|a| a.iter().collect())
            .unwrap_or_default())
    }
}
