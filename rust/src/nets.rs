//! Prediction with the networks stored in HQ.mat, from the layer data that
//! export_for_rust.m writes.
//!
//! - `Cnn`: a `SeriesNetwork` of image input, convolution, batch
//!   normalization, ReLU, pooling, dropout and fully connected layers, as
//!   `predict` runs it [in single precision, like MATLAB].
//! - `Fitnet`: a shallow `network` [fitnet], as calling `net(x)` runs it,
//!   with its input and output processing.
//!
//! Arrays are column-major like MATLAB: an activation of height h, width w
//! and c channels has element (y, x, k) at y + h (x + w k).

use anyhow::{bail, Result};

/// h x w x c activation.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub h: usize,
    pub w: usize,
    pub c: usize,
    pub data: Vec<f32>,
}

impl Tensor {
    #[inline]
    fn at(&self, y: usize, x: usize, k: usize) -> f32 {
        self.data[y + self.h * (x + self.w * k)]
    }
}

#[derive(Clone, Debug)]
pub enum Layer {
    Input {
        size: [usize; 3],
        /// Mean image to subtract ['zerocenter']
        mean: Option<Vec<f32>>,
    },
    Conv {
        /// [fh , fw , cin , cout]
        wsize: [usize; 4],
        weights: Vec<f32>,
        bias: Vec<f32>,
        stride: [usize; 2],
        dilation: [usize; 2],
        /// [top , bottom , left , right]
        padding: [usize; 4],
    },
    BatchNorm {
        mean: Vec<f32>,
        variance: Vec<f32>,
        offset: Vec<f32>,
        scale: Vec<f32>,
        epsilon: f32,
    },
    Relu,
    LeakyRelu(f32),
    MaxPool {
        pool: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 4],
    },
    AvgPool {
        pool: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 4],
    },
    FullyConnected {
        /// [out x in], column-major
        weights: Vec<f32>,
        bias: Vec<f32>,
        out: usize,
    },
    /// Dropout and regression output: nothing to do at prediction
    Identity,
}

#[derive(Clone, Debug)]
pub struct Cnn {
    pub layers: Vec<Layer>,
}

impl Cnn {
    /// `double(net.predict(img))` for a single-channel image given
    /// column-major as rows x cols.
    pub fn predict(&self, img: &[f64], rows: usize, cols: usize) -> Result<Vec<f64>> {
        let mut t = Tensor {
            h: rows,
            w: cols,
            c: 1,
            data: img.iter().map(|&v| v as f32).collect(),
        };
        for l in &self.layers {
            t = apply(l, t)?;
        }
        Ok(t.data.iter().map(|&v| v as f64).collect())
    }
}

fn out_size(n: usize, pad: usize, k: usize, s: usize) -> Result<usize> {
    let n = n + pad;
    if n < k {
        bail!("layer input is smaller than its filter");
    }
    Ok((n - k) / s + 1)
}

/// Convolution with stride and dilation 1: the input is padded once, then
/// each filter weight adds a shifted copy of a whole input column to the
/// output column [contiguous, so it vectorizes]. Output channels run in
/// parallel. Sums are kept in f64.
fn conv_fast(
    t: &Tensor,
    wsize: [usize; 4],
    weights: &[f32],
    bias: &[f32],
    padding: [usize; 4],
    oh: usize,
    ow: usize,
) -> Tensor {
    use rayon::prelude::*;
    let [fh, fw, cin, cout] = wsize;
    let (ph, pw) = (t.h + padding[0] + padding[1], t.w + padding[2] + padding[3]);
    let mut pin = vec![0f64; ph * pw * cin];
    for c in 0..cin {
        for x in 0..t.w {
            let dst = padding[0] + ph * (x + padding[2] + pw * c);
            for y in 0..t.h {
                pin[dst + y] = t.at(y, x, c) as f64;
            }
        }
    }
    let chans: Vec<Vec<f32>> = (0..cout)
        .into_par_iter()
        .map(|k| {
            let mut acc = vec![bias[k] as f64; oh * ow];
            for c in 0..cin {
                for j in 0..fw {
                    for i in 0..fh {
                        let w = weights[i + fh * (j + fw * (c + cin * k))] as f64;
                        if w == 0.0 {
                            continue;
                        }
                        for ox in 0..ow {
                            let src = &pin[i + ph * (ox + j + pw * c)..][..oh];
                            let dst = &mut acc[oh * ox..][..oh];
                            for (d, s) in dst.iter_mut().zip(src) {
                                *d += w * s;
                            }
                        }
                    }
                }
            }
            acc.into_iter().map(|v| v as f32).collect()
        })
        .collect();
    Tensor {
        h: oh,
        w: ow,
        c: cout,
        data: chans.concat(),
    }
}

fn apply(l: &Layer, t: Tensor) -> Result<Tensor> {
    Ok(match l {
        Layer::Input { size, mean } => {
            if [t.h, t.w, t.c] != *size {
                bail!(
                    "network expects a {}x{}x{} image, got {}x{}x{}",
                    size[0],
                    size[1],
                    size[2],
                    t.h,
                    t.w,
                    t.c
                );
            }
            match mean {
                // Mean of the training images: whole image, per channel or one value
                Some(m) if m.len() == t.data.len() => Tensor {
                    data: t.data.iter().zip(m).map(|(a, b)| a - b).collect(),
                    ..t
                },
                Some(m) if m.len() == t.c || m.len() == 1 => {
                    let hw = t.h * t.w;
                    Tensor {
                        data: t
                            .data
                            .iter()
                            .enumerate()
                            .map(|(i, a)| a - m[if m.len() == 1 { 0 } else { i / hw }])
                            .collect(),
                        ..t
                    }
                }
                Some(m) => bail!(
                    "input mean has {} values for a {}x{}x{} image",
                    m.len(),
                    t.h,
                    t.w,
                    t.c
                ),
                None => t,
            }
        }
        Layer::Conv {
            wsize,
            weights,
            bias,
            stride,
            dilation,
            padding,
        } => {
            let [fh, fw, cin, cout] = *wsize;
            if cin != t.c {
                bail!("convolution expects {cin} channels, got {}", t.c);
            }
            let (eh, ew) = ((fh - 1) * dilation[0] + 1, (fw - 1) * dilation[1] + 1);
            let oh = out_size(t.h, padding[0] + padding[1], eh, stride[0])?;
            let ow = out_size(t.w, padding[2] + padding[3], ew, stride[1])?;
            if *stride == [1, 1] && *dilation == [1, 1] {
                return Ok(conv_fast(&t, *wsize, weights, bias, *padding, oh, ow));
            }
            let mut out = vec![0f32; oh * ow * cout];
            for k in 0..cout {
                for ox in 0..ow {
                    for oy in 0..oh {
                        let mut s = bias[k] as f64;
                        for c in 0..cin {
                            for j in 0..fw {
                                let x = (ox * stride[1] + j * dilation[1]) as isize
                                    - padding[2] as isize;
                                if x < 0 || x >= t.w as isize {
                                    continue;
                                }
                                for i in 0..fh {
                                    let y = (oy * stride[0] + i * dilation[0]) as isize
                                        - padding[0] as isize;
                                    if y < 0 || y >= t.h as isize {
                                        continue;
                                    }
                                    let wv = weights[i + fh * (j + fw * (c + cin * k))];
                                    s += wv as f64 * t.at(y as usize, x as usize, c) as f64;
                                }
                            }
                        }
                        out[oy + oh * (ox + ow * k)] = s as f32;
                    }
                }
            }
            Tensor {
                h: oh,
                w: ow,
                c: cout,
                data: out,
            }
        }
        Layer::BatchNorm {
            mean,
            variance,
            offset,
            scale,
            epsilon,
        } => {
            let n = t.h * t.w;
            let mut d = t.data;
            for k in 0..t.c {
                let a = scale[k] / (variance[k] + epsilon).sqrt();
                for v in &mut d[k * n..(k + 1) * n] {
                    *v = (*v - mean[k]) * a + offset[k];
                }
            }
            Tensor { data: d, ..t }
        }
        Layer::Relu => Tensor {
            data: t.data.iter().map(|&v| v.max(0.0)).collect(),
            ..t
        },
        Layer::LeakyRelu(a) => Tensor {
            data: t
                .data
                .iter()
                .map(|&v| if v < 0.0 { v * a } else { v })
                .collect(),
            ..t
        },
        Layer::MaxPool {
            pool,
            stride,
            padding,
        }
        | Layer::AvgPool {
            pool,
            stride,
            padding,
        } => {
            let is_max = matches!(l, Layer::MaxPool { .. });
            let oh = out_size(t.h, padding[0] + padding[1], pool[0], stride[0])?;
            let ow = out_size(t.w, padding[2] + padding[3], pool[1], stride[1])?;
            let mut out = vec![0f32; oh * ow * t.c];
            for k in 0..t.c {
                for ox in 0..ow {
                    for oy in 0..oh {
                        let mut m = f32::NEG_INFINITY;
                        let mut s = 0f64;
                        for j in 0..pool[1] {
                            let x = (ox * stride[1] + j) as isize - padding[2] as isize;
                            for i in 0..pool[0] {
                                let y = (oy * stride[0] + i) as isize - padding[0] as isize;
                                if x < 0 || y < 0 || x >= t.w as isize || y >= t.h as isize {
                                    continue;
                                }
                                let v = t.at(y as usize, x as usize, k);
                                m = m.max(v);
                                s += v as f64;
                            }
                        }
                        out[oy + oh * (ox + ow * k)] = if is_max {
                            m
                        } else {
                            (s / (pool[0] * pool[1]) as f64) as f32
                        };
                    }
                }
            }
            Tensor {
                h: oh,
                w: ow,
                c: t.c,
                data: out,
            }
        }
        Layer::FullyConnected { weights, bias, out } => {
            let n = t.data.len();
            if weights.len() != out * n {
                bail!(
                    "fully connected layer expects {} inputs, got {n}",
                    weights.len() / out.max(&1)
                );
            }
            let mut y: Vec<f64> = bias.iter().map(|&b| b as f64).collect();
            for (i, &x) in t.data.iter().enumerate() {
                let col = &weights[i * out..(i + 1) * out];
                for (o, w) in y.iter_mut().zip(col) {
                    *o += *w as f64 * x as f64;
                }
            }
            Tensor {
                h: 1,
                w: 1,
                c: *out,
                data: y.into_iter().map(|v| v as f32).collect(),
            }
        }
        Layer::Identity => t,
    })
}

/// One step of a shallow network's input or output processing.
#[derive(Clone, Debug)]
pub enum Process {
    /// y = (x - xoffset) .* gain + ymin
    MapMinMax {
        xoffset: Vec<f64>,
        gain: Vec<f64>,
        ymin: f64,
    },
    /// y = (x - xoffset) .* gain + yoffset
    MapStd {
        xoffset: Vec<f64>,
        gain: Vec<f64>,
        yoffset: f64,
    },
    /// Keep the rows that vary [1-based indices]
    RemoveConstantRows {
        keep: Vec<usize>,
        remove: Vec<usize>,
        value: Vec<f64>,
        xrows: usize,
    },
}

impl Process {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Process::MapMinMax {
                xoffset,
                gain,
                ymin,
            } => x
                .iter()
                .zip(xoffset.iter().zip(gain))
                .map(|(v, (o, g))| (v - o) * g + ymin)
                .collect(),
            Process::MapStd {
                xoffset,
                gain,
                yoffset,
            } => x
                .iter()
                .zip(xoffset.iter().zip(gain))
                .map(|(v, (o, g))| (v - o) * g + yoffset)
                .collect(),
            Process::RemoveConstantRows { keep, .. } => keep.iter().map(|&i| x[i - 1]).collect(),
        }
    }

    fn reverse(&self, y: &[f64]) -> Vec<f64> {
        match self {
            Process::MapMinMax {
                xoffset,
                gain,
                ymin,
            } => y
                .iter()
                .zip(xoffset.iter().zip(gain))
                .map(|(v, (o, g))| (v - ymin) / g + o)
                .collect(),
            Process::MapStd {
                xoffset,
                gain,
                yoffset,
            } => y
                .iter()
                .zip(xoffset.iter().zip(gain))
                .map(|(v, (o, g))| (v - yoffset) / g + o)
                .collect(),
            Process::RemoveConstantRows {
                keep,
                remove,
                value,
                xrows,
            } => {
                let mut x = vec![0.0; *xrows];
                for (k, &i) in keep.iter().enumerate() {
                    x[i - 1] = y[k];
                }
                for (k, &i) in remove.iter().enumerate() {
                    x[i - 1] = value.get(k).copied().unwrap_or(0.0);
                }
                x
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Transfer {
    Tansig,
    Logsig,
    Purelin,
    Poslin,
    Satlin,
}

impl Transfer {
    pub fn from_name(n: &str) -> Result<Transfer> {
        Ok(match n {
            "tansig" => Transfer::Tansig,
            "logsig" => Transfer::Logsig,
            "purelin" => Transfer::Purelin,
            "poslin" => Transfer::Poslin,
            "satlin" => Transfer::Satlin,
            _ => bail!("transfer function {n} is not supported"),
        })
    }

    #[inline]
    fn f(self, n: f64) -> f64 {
        match self {
            // As MATLAB's tansig_apply
            Transfer::Tansig => 2.0 / (1.0 + (-2.0 * n).exp()) - 1.0,
            Transfer::Logsig => 1.0 / (1.0 + (-n).exp()),
            Transfer::Purelin => n,
            Transfer::Poslin => n.max(0.0),
            Transfer::Satlin => n.clamp(0.0, 1.0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitLayer {
    /// [out x in], column-major
    pub weights: Vec<f64>,
    pub rows: usize,
    pub bias: Vec<f64>,
    pub transfer: Transfer,
}

#[derive(Clone, Debug)]
pub struct Fitnet {
    pub input: Vec<Process>,
    pub layers: Vec<FitLayer>,
    pub output: Vec<Process>,
}

impl Fitnet {
    /// `net(x)` for one input column.
    pub fn predict(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut a = x.to_vec();
        for p in &self.input {
            a = p.apply(&a);
        }
        for l in &self.layers {
            let cols = l.weights.len() / l.rows.max(1);
            if cols != a.len() {
                bail!("network layer expects {cols} inputs, got {}", a.len());
            }
            let mut y = l.bias.clone();
            for (j, &v) in a.iter().enumerate() {
                for (i, o) in y.iter_mut().enumerate() {
                    *o += l.weights[j * l.rows + i] * v;
                }
            }
            a = y.into_iter().map(|v| l.transfer.f(v)).collect();
        }
        for p in self.output.iter().rev() {
            a = p.reverse(&a);
        }
        Ok(a)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conv_same_padding_is_correlation() {
        // 3x3 image, 2x2 filter [MATLAB 'same' pads bottom/right for even sizes]
        let img = [1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]; // [1 2 3; 4 5 6; 7 8 9]
        let net = Cnn {
            layers: vec![
                Layer::Input {
                    size: [3, 3, 1],
                    mean: None,
                },
                Layer::Conv {
                    wsize: [2, 2, 1, 1],
                    // [1 0 ; 0 2] column-major
                    weights: vec![1.0, 0.0, 0.0, 2.0],
                    bias: vec![0.5],
                    stride: [1, 1],
                    dilation: [1, 1],
                    padding: [0, 1, 0, 1],
                },
            ],
        };
        let y = net.predict(&img, 3, 3).unwrap();
        // out(1,1) = 1*1 + 2*5 + 0.5
        assert_eq!(y[0], 11.5);
        // out(3,3) = 1*9 + 0.5 [rest is padding]
        assert_eq!(y[8], 9.5);
        // out(1,2) = 2 + 2*6 + 0.5, at index 0 + 3*1
        assert_eq!(y[3], 14.5);
    }

    #[test]
    fn pool_and_fc() {
        let img: Vec<f64> = (1..=16).map(|v| v as f64).collect();
        let net = Cnn {
            layers: vec![
                Layer::Input {
                    size: [4, 4, 1],
                    mean: None,
                },
                Layer::MaxPool {
                    pool: [2, 2],
                    stride: [2, 2],
                    padding: [0; 4],
                },
                Layer::FullyConnected {
                    weights: vec![1.0, 0.0, 0.0, 0.0],
                    bias: vec![0.0],
                    out: 1,
                },
            ],
        };
        // column-major 4x4 of 1..16: max of the top-left 2x2 is 6
        assert_eq!(net.predict(&img, 4, 4).unwrap(), vec![6.0]);
    }

    #[test]
    fn fitnet_with_processing() {
        let net = Fitnet {
            input: vec![
                Process::RemoveConstantRows {
                    keep: vec![1, 3],
                    remove: vec![2],
                    value: vec![7.0],
                    xrows: 3,
                },
                Process::MapMinMax {
                    xoffset: vec![0.0, 0.0],
                    gain: vec![1.0, 2.0],
                    ymin: -1.0,
                },
            ],
            layers: vec![FitLayer {
                weights: vec![1.0, 1.0],
                rows: 1,
                bias: vec![0.0],
                transfer: Transfer::Purelin,
            }],
            output: vec![Process::MapMinMax {
                xoffset: vec![10.0],
                gain: vec![0.5],
                ymin: -1.0,
            }],
        };
        // inputs [1 , 7 , 2] -> [1 , 2] -> [0 , 3] -> 3 -> (3 + 1) / 0.5 + 10
        assert_eq!(net.predict(&[1.0, 7.0, 2.0]).unwrap(), vec![18.0]);
    }
}
