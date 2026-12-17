//! Grayscale images as MATLAB holds them, and bilinear sampling.
//!
//! Replaces `double(imread(...))` [`loadFrame.m`] and the linear mode of
//! `ba_interp2`.

use anyhow::{Context, Result};
use std::path::Path;

/// A grayscale image of `rows x cols` pixels, stored column by column like a
/// MATLAB matrix. Values are the raw pixel values [0-255 for 8-bit images],
/// as `double(imread(...))` gives them.
#[derive(Clone, Debug)]
pub struct Image {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Image {
    /// Image from values listed column by column.
    pub fn from_col_major(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "image size does not match data");
        Image { rows, cols, data }
    }

    /// Image from a function of (row, col), both counted from 1 like MATLAB.
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for c in 1..=cols {
            for r in 1..=rows {
                data.push(f(r, c));
            }
        }
        Image { rows, cols, data }
    }

    /// Read an image file. Gray and palette images give their stored values,
    /// as `imread` does [palette images: the palette index, not the colour].
    /// Colour images are turned into gray with MATLAB's `rgb2gray` weights.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let img = match ::image::open(path) {
            Ok(img) => img,
            Err(e) => {
                // Palette TIFFs and some others: read the raw values ourselves
                let is_tiff = path.extension().and_then(|x| x.to_str()).is_some_and(|x| {
                    x.eq_ignore_ascii_case("tif") || x.eq_ignore_ascii_case("tiff")
                });
                if is_tiff {
                    let bytes = std::fs::read(path)
                        .with_context(|| format!("could not read image {}", path.display()))?;
                    return crate::tiff::read(&bytes)
                        .with_context(|| format!("could not read image {} [{e}]", path.display()));
                }
                return Err(e).with_context(|| format!("could not read image {}", path.display()));
            }
        };
        let (cols, rows) = (img.width() as usize, img.height() as usize);
        let mut data = vec![0.0; rows * cols];
        let mut put = |x: u32, y: u32, v: f64| data[x as usize * rows + y as usize] = v;
        use ::image::DynamicImage as D;
        match img {
            D::ImageLuma8(b) => b
                .enumerate_pixels()
                .for_each(|(x, y, p)| put(x, y, p[0] as f64)),
            D::ImageLuma16(b) => b
                .enumerate_pixels()
                .for_each(|(x, y, p)| put(x, y, p[0] as f64)),
            D::ImageLumaA8(b) => b
                .enumerate_pixels()
                .for_each(|(x, y, p)| put(x, y, p[0] as f64)),
            D::ImageLumaA16(b) => b
                .enumerate_pixels()
                .for_each(|(x, y, p)| put(x, y, p[0] as f64)),
            other => {
                let wide = matches!(other, D::ImageRgb16(_) | D::ImageRgba16(_));
                let rgb = other.to_rgb32f();
                let scale = if wide { 65535.0 } else { 255.0 };
                for (x, y, p) in rgb.enumerate_pixels() {
                    let g = 0.298936021293775 * p[0] as f64
                        + 0.587043074451121 * p[1] as f64
                        + 0.114020904255103 * p[2] as f64;
                    put(x, y, (g * scale).round());
                }
            }
        }
        Ok(Image { rows, cols, data })
    }

    /// Pixel value at (row, col), both counted from 0, with coordinates
    /// clamped to the image [border pixels repeat outwards].
    #[inline(always)]
    fn at(&self, r: isize, c: isize) -> f64 {
        let r = r.clamp(0, self.rows as isize - 1) as usize;
        let c = c.clamp(0, self.cols as isize - 1) as usize;
        // SAFETY: r < rows and c < cols after clamping
        unsafe { *self.data.get_unchecked(c * self.rows + r) }
    }

    /// Bilinear value at x [column] and y [row], both counted from 1 like
    /// MATLAB. Outside the image the border pixels repeat, as in `ba_interp2`.
    /// NaN coordinates give NaN.
    #[inline(always)]
    pub fn interp(&self, x: f64, y: f64) -> f64 {
        if !(x.is_finite() && y.is_finite()) {
            return f64::NAN;
        }
        let xf = x.floor();
        let yf = y.floor();
        let dx = x - xf;
        let dy = y - yf;
        let c = xf as isize - 1;
        let r = yf as isize - 1;
        let (f00, f10, f01, f11) =
            if c >= 0 && r >= 0 && (c as usize) + 1 < self.cols && (r as usize) + 1 < self.rows {
                // All four pixels inside: read them directly
                let i = c as usize * self.rows + r as usize;
                // SAFETY: i + rows + 1 is in range by the check above
                unsafe {
                    (
                        *self.data.get_unchecked(i),
                        *self.data.get_unchecked(i + self.rows),
                        *self.data.get_unchecked(i + 1),
                        *self.data.get_unchecked(i + self.rows + 1),
                    )
                }
            } else {
                (
                    self.at(r, c),
                    self.at(r, c + 1),
                    self.at(r + 1, c),
                    self.at(r + 1, c + 1),
                )
            };
        (1.0 - dy) * ((1.0 - dx) * f00 + dx * f10) + dy * ((1.0 - dx) * f01 + dx * f11)
    }
}

impl Image {
    /// `interp` for points known to be inside: 1 <= x < cols and
    /// 1 <= y < rows [the caller checks a bounding box], where truncation
    /// is floor. Same value as `interp`.
    #[inline(always)]
    pub fn interp_inside(&self, x: f64, y: f64) -> f64 {
        debug_assert!(x >= 1.0 && y >= 1.0 && x < self.cols as f64 && y < self.rows as f64);
        // Signed conversions: one instruction each, unsigned ones are not
        let (ci, ri) = (x as i64, y as i64);
        let (dx, dy) = (x - ci as f64, y - ri as f64);
        // Column ci - 1 and row ri - 1 [0-based] and their right and lower
        // neighbours are all inside: the direct case of `interp`
        let i = (ci as usize - 1) * self.rows + ri as usize - 1;
        let (f00, f10, f01, f11) = (
            self.data[i],
            self.data[i + self.rows],
            self.data[i + 1],
            self.data[i + self.rows + 1],
        );
        (1.0 - dy) * ((1.0 - dx) * f00 + dx * f10) + dy * ((1.0 - dx) * f01 + dx * f11)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn magic3() -> Image {
        // MATLAB magic(3) = [8 1 6; 3 5 7; 4 9 2]
        Image::from_col_major(3, 3, vec![8., 3., 4., 1., 5., 9., 6., 7., 2.])
    }

    #[test]
    fn pixel_centres_give_pixel_values() {
        let m = magic3();
        assert_eq!(m.interp(1.0, 1.0), 8.0);
        assert_eq!(m.interp(2.0, 1.0), 1.0); // x is the column
        assert_eq!(m.interp(1.0, 3.0), 4.0);
        assert_eq!(m.interp(3.0, 3.0), 2.0);
    }

    #[test]
    fn inside_matches_interp() {
        let m = Image::from_fn(7, 5, |r, c| (r * 13 + c * 7) as f64 % 11.0);
        for k in 0..200 {
            let x = 1.0 + (k as f64 * 0.37) % 3.999;
            let y = 1.0 + (k as f64 * 0.53) % 5.999;
            assert_eq!(m.interp_inside(x, y), m.interp(x, y));
        }
    }

    #[test]
    fn halfway_is_the_mean() {
        let m = magic3();
        assert_eq!(m.interp(1.5, 1.0), 4.5);
        assert_eq!(m.interp(1.5, 1.5), (8. + 1. + 3. + 5.) / 4.);
    }

    #[test]
    fn border_repeats() {
        let m = magic3();
        assert_eq!(m.interp(-10.0, 1.0), 8.0);
        assert_eq!(m.interp(10.0, 10.0), 2.0);
        assert_eq!(m.interp(3.5, 1.0), 6.0);
        assert!(m.interp(f64::NAN, 1.0).is_nan());
    }
}
