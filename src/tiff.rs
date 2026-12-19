//! Reader for single-channel TIFF images [gray or palette], returning the raw
//! stored values as MATLAB's `imread` does.
//!
//! The `image` library refuses palette [indexed colour] TIFFs. For those,
//! `imread` returns the palette index of each pixel, not the colour, and
//! HypoQuantyl works on those numbers. This reader covers the common
//! variants: 8 or 16 bits, uncompressed, LZW, Deflate or PackBits, with or
//! without the horizontal predictor, in strips or tiles.

use crate::image::Image;
use anyhow::{bail, ensure, Context, Result};
use std::io::Read;

struct Reader<'a> {
    b: &'a [u8],
    le: bool,
}

impl Reader<'_> {
    fn u16(&self, at: usize) -> Result<u16> {
        let s = self.b.get(at..at + 2).context("TIFF file is cut short")?;
        Ok(if self.le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    }

    fn u32(&self, at: usize) -> Result<u32> {
        let s = self.b.get(at..at + 4).context("TIFF file is cut short")?;
        let a = [s[0], s[1], s[2], s[3]];
        Ok(if self.le {
            u32::from_le_bytes(a)
        } else {
            u32::from_be_bytes(a)
        })
    }
}

/// One IFD entry's values as numbers [BYTE, SHORT or LONG].
fn values(r: &Reader, entry: usize) -> Result<Vec<u64>> {
    let typ = r.u16(entry + 2)?;
    let n = r.u32(entry + 4)? as usize;
    let size = match typ {
        1 => 1,
        3 => 2,
        4 => 4,
        _ => return Ok(Vec::new()), // not needed here
    };
    let at = if n * size <= 4 {
        entry + 8
    } else {
        r.u32(entry + 8)? as usize
    };
    (0..n)
        .map(|i| {
            let p = at + i * size;
            Ok(match size {
                1 => *r.b.get(p).context("TIFF file is cut short")? as u64,
                2 => r.u16(p)? as u64,
                _ => r.u32(p)? as u64,
            })
        })
        .collect()
}

/// Read a single-channel TIFF. Errors name the unsupported feature.
pub fn read(bytes: &[u8]) -> Result<Image> {
    ensure!(bytes.len() >= 8, "not a TIFF file");
    let le = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => bail!("not a TIFF file"),
    };
    let r = Reader { b: bytes, le };
    ensure!(r.u16(2)? == 42, "BigTIFF files are not supported");
    let ifd = r.u32(4)? as usize;
    let n = r.u16(ifd)? as usize;

    let mut tag = std::collections::HashMap::new();
    for i in 0..n {
        let e = ifd + 2 + 12 * i;
        tag.insert(r.u16(e)?, values(&r, e)?);
    }
    let one = |t: u16, default: u64| {
        tag.get(&t)
            .and_then(|v| v.first().copied())
            .unwrap_or(default)
    };

    let width = one(256, 0) as usize;
    let height = one(257, 0) as usize;
    let bps = one(258, 1);
    let compression = one(259, 1);
    let photometric = one(262, 1);
    let spp = one(277, 1);
    let planar = one(284, 1);
    let predictor = one(317, 1);
    let format = one(339, 1);
    ensure!(width > 0 && height > 0, "TIFF has no image size");
    ensure!(
        spp == 1,
        "only single-channel TIFFs are read here [{spp} channels]"
    );
    ensure!(bps == 8 || bps == 16, "{bps}-bit TIFFs are not supported");
    ensure!(format == 1, "only unsigned integer TIFFs are supported");
    ensure!(
        matches!(photometric, 0 | 1 | 3),
        "TIFF colour type {photometric} is not supported"
    );
    ensure!(planar == 1 || spp == 1, "planar TIFFs are not supported");
    let bpp = (bps / 8) as usize;

    // Blocks: strips [full width] or tiles
    let (bw, bh, offs, lens) = if let (Some(o), Some(l)) = (tag.get(&324), tag.get(&325)) {
        (
            one(322, 0) as usize,
            one(323, 0) as usize,
            o.clone(),
            l.clone(),
        )
    } else {
        let rps = (one(278, height as u64) as usize).min(height);
        let o = tag.get(&273).context("TIFF has no image data")?.clone();
        let l = tag.get(&279).context("TIFF has no strip sizes")?.clone();
        (width, rps, o, l)
    };
    ensure!(
        bw > 0 && bh > 0 && offs.len() == lens.len(),
        "TIFF block layout is broken"
    );
    let across = width.div_ceil(bw);

    let mut data = vec![0.0; width * height];
    for (k, (&o, &l)) in offs.iter().zip(&lens).enumerate() {
        let raw = bytes
            .get(o as usize..(o + l) as usize)
            .context("TIFF file is cut short")?;
        let mut blk = decompress(raw, compression).with_context(|| format!("TIFF block {k}"))?;
        let need = bw * bh * bpp;
        if blk.len() < need {
            blk.resize(need, 0); // last strip may be short
        }
        if predictor == 2 {
            undo_predictor(&mut blk, bw, bpp, le);
        }
        let (x0, y0) = ((k % across) * bw, (k / across) * bh);
        for y in 0..bh {
            for x in 0..bw {
                let (xx, yy) = (x0 + x, y0 + y);
                if xx >= width || yy >= height {
                    continue;
                }
                let p = (y * bw + x) * bpp;
                let v = if bpp == 1 {
                    blk[p] as f64
                } else if le {
                    u16::from_le_bytes([blk[p], blk[p + 1]]) as f64
                } else {
                    u16::from_be_bytes([blk[p], blk[p + 1]]) as f64
                };
                data[xx * height + yy] = v;
            }
        }
    }
    Ok(Image::from_col_major(height, width, data))
}

fn decompress(raw: &[u8], method: u64) -> Result<Vec<u8>> {
    Ok(match method {
        1 => raw.to_vec(),
        5 => weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .decode(raw)
            .map_err(|e| anyhow::anyhow!("LZW data is broken: {e}"))?,
        8 | 32946 => {
            let mut out = Vec::new();
            flate2::read::ZlibDecoder::new(raw)
                .read_to_end(&mut out)
                .context("Deflate data is broken")?;
            out
        }
        32773 => packbits(raw),
        m => bail!("TIFF compression {m} is not supported"),
    })
}

fn packbits(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let n = raw[i] as i8;
        i += 1;
        if n >= 0 {
            let end = (i + n as usize + 1).min(raw.len());
            out.extend_from_slice(&raw[i..end]);
            i = end;
        } else if n != -128 {
            if let Some(&v) = raw.get(i) {
                out.extend(std::iter::repeat_n(v, 1 + (-(n as i16)) as usize));
            }
            i += 1;
        }
    }
    out
}

/// Horizontal differencing: each sample was stored as the difference to the
/// one on its left.
fn undo_predictor(blk: &mut [u8], w: usize, bpp: usize, le: bool) {
    for row in blk.chunks_mut(w * bpp) {
        if bpp == 1 {
            for x in 1..row.len() {
                row[x] = row[x].wrapping_add(row[x - 1]);
            }
        } else {
            let get = |r: &[u8], x: usize| {
                let b = [r[2 * x], r[2 * x + 1]];
                if le {
                    u16::from_le_bytes(b)
                } else {
                    u16::from_be_bytes(b)
                }
            };
            for x in 1..row.len() / 2 {
                let v = get(row, x).wrapping_add(get(row, x - 1));
                let b = if le { v.to_le_bytes() } else { v.to_be_bytes() };
                row[2 * x] = b[0];
                row[2 * x + 1] = b[1];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Minimal TIFF writer for tests: one strip per `rps` rows
    fn tiff(
        le: bool,
        w: u32,
        h: u32,
        bps: u16,
        photometric: u16,
        compression: u16,
        predictor: u16,
        strips: &[Vec<u8>],
        rps: u32,
    ) -> Vec<u8> {
        let p16 = |v: u16| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let p32 = |v: u32| if le { v.to_le_bytes() } else { v.to_be_bytes() };
        let mut out = Vec::new();
        out.extend_from_slice(if le { b"II" } else { b"MM" });
        out.extend_from_slice(&p16(42));
        out.extend_from_slice(&p32(0)); // IFD offset, set below
        let mut offs = Vec::new();
        for s in strips {
            offs.push(out.len() as u32);
            out.extend_from_slice(s);
        }
        // offset and size arrays
        let off_at = out.len() as u32;
        for &o in &offs {
            out.extend_from_slice(&p32(o));
        }
        let len_at = out.len() as u32;
        for s in strips {
            out.extend_from_slice(&p32(s.len() as u32));
        }
        let ifd = out.len() as u32;
        out[4..8].copy_from_slice(&p32(ifd));
        let ns = strips.len() as u32;
        let many = |v: u32, at: u32| if ns == 1 { v } else { at };
        let entries: Vec<(u16, u16, u32, u32)> = vec![
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 1, bps as u32),
            (259, 3, 1, compression as u32),
            (262, 3, 1, photometric as u32),
            (273, 4, ns, many(offs[0], off_at)),
            (277, 3, 1, 1),
            (278, 4, 1, rps),
            (279, 4, ns, many(strips[0].len() as u32, len_at)),
            (317, 3, 1, predictor as u32),
        ];
        out.extend_from_slice(&p16(entries.len() as u16));
        for (t, typ, n, v) in entries {
            out.extend_from_slice(&p16(t));
            out.extend_from_slice(&p16(typ));
            out.extend_from_slice(&p32(n));
            if typ == 3 && n == 1 {
                out.extend_from_slice(&p16(v as u16));
                out.extend_from_slice(&[0, 0]);
            } else {
                out.extend_from_slice(&p32(v));
            }
        }
        out.extend_from_slice(&p32(0));
        out
    }

    fn pixels(w: usize, h: usize) -> Vec<u8> {
        (0..w * h).map(|i| ((i * 37) % 251) as u8).collect()
    }

    fn check(img: &Image, w: usize, h: usize, px: &[u8]) {
        assert_eq!((img.rows, img.cols), (h, w));
        for y in 0..h {
            for x in 0..w {
                assert_eq!(img.data[x * h + y], px[y * w + x] as f64, "pixel ({x},{y})");
            }
        }
    }

    #[test]
    fn palette_uncompressed_two_strips() {
        let (w, h) = (7, 5);
        let px = pixels(w, h);
        let strips = vec![px[..3 * w].to_vec(), px[3 * w..].to_vec()];
        let img = read(&tiff(true, w as u32, h as u32, 8, 3, 1, 1, &strips, 3)).unwrap();
        check(&img, w, h, &px);
    }

    #[test]
    fn palette_lzw_big_endian() {
        let (w, h) = (9, 4);
        let px = pixels(w, h);
        let enc = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
            .encode(&px)
            .unwrap();
        let img = read(&tiff(
            false,
            w as u32,
            h as u32,
            8,
            3,
            5,
            1,
            &[enc],
            h as u32,
        ))
        .unwrap();
        check(&img, w, h, &px);
    }

    #[test]
    fn deflate_with_predictor() {
        let (w, h) = (6, 3);
        let px = pixels(w, h);
        let mut diff = px.clone();
        for y in 0..h {
            for x in (1..w).rev() {
                diff[y * w + x] = px[y * w + x].wrapping_sub(px[y * w + x - 1]);
            }
        }
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&diff).unwrap();
        let img = read(&tiff(
            true,
            w as u32,
            h as u32,
            8,
            1,
            8,
            2,
            &[z.finish().unwrap()],
            h as u32,
        ))
        .unwrap();
        check(&img, w, h, &px);
    }

    #[test]
    fn sixteen_bit_packbits() {
        let (w, h) = (4usize, 2usize);
        let vals: Vec<u16> = (0..8).map(|i| 1000 + 997 * i as u16).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        // PackBits literal run of all bytes
        let mut pb = vec![(raw.len() - 1) as u8];
        pb.extend_from_slice(&raw);
        let img = read(&tiff(
            true,
            w as u32,
            h as u32,
            16,
            1,
            32773,
            1,
            &[pb],
            h as u32,
        ))
        .unwrap();
        for y in 0..h {
            for x in 0..w {
                assert_eq!(img.data[x * h + y], vals[y * w + x] as f64);
            }
        }
    }

    #[test]
    fn packbits_runs() {
        assert_eq!(packbits(&[0xFE, 7, 1, 1, 2]), vec![7, 7, 7, 1, 2]);
    }
}
