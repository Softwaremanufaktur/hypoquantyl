//! The velocity and REGR figure of show_results.m [showTrackingProcessing]
//! as a PNG: two maps side by side, distance from the apex down, time
//! across, jet colours.

use crate::matrix::Mat;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use anyhow::{Context, Result};
use std::path::Path;

static FONT: &[u8] = include_bytes!("../assets/DejaVuSans-Bold-subset.ttf");

type Rgb = [u8; 3];
const BLACK: Rgb = [0, 0, 0];
const WHITE: Rgb = [255, 255, 255];
const RED: Rgb = [230, 0, 0];

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<Rgb>,
    font: FontRef<'static>,
}

#[derive(Clone, Copy)]
enum Align {
    Start,
    Middle,
    End,
}

impl Canvas {
    fn new(w: usize, h: usize) -> Result<Self> {
        Ok(Canvas {
            w,
            h,
            px: vec![WHITE; w * h],
            font: FontRef::try_from_slice(FONT).context("plot font")?,
        })
    }

    fn put(&mut self, x: i64, y: i64, c: Rgb) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            self.px[y as usize * self.w + x as usize] = c;
        }
    }

    fn blend(&mut self, x: i64, y: i64, c: Rgb, a: f32) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let p = &mut self.px[y as usize * self.w + x as usize];
            for k in 0..3 {
                p[k] = (p[k] as f32 * (1.0 - a) + c[k] as f32 * a).round() as u8;
            }
        }
    }

    fn rect(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, c: Rgb) {
        for y in y0..y1 {
            for x in x0..x1 {
                self.put(x, y, c);
            }
        }
    }

    /// Outline of a box, `t` pixels thick, drawn inside it.
    fn frame(&mut self, x0: i64, y0: i64, x1: i64, y1: i64, t: i64, c: Rgb) {
        self.rect(x0, y0, x1, y0 + t, c);
        self.rect(x0, y1 - t, x1, y1, c);
        self.rect(x0, y0, x0 + t, y1, c);
        self.rect(x1 - t, y0, x1, y1, c);
    }

    fn text_width(&self, s: &str, size: f32) -> f32 {
        let f = self.font.as_scaled(PxScale::from(size));
        let mut w = 0.0;
        let mut prev = None;
        for ch in s.chars() {
            let id = f.glyph_id(ch);
            if let Some(p) = prev {
                w += f.kern(p, id);
            }
            w += f.h_advance(id);
            prev = Some(id);
        }
        w
    }

    /// Text placed by `ax` along x and `ay` along y [Middle: centred on the
    /// letters' height]. `up`: turned 90 degrees, reading upwards.
    fn text(&mut self, s: &str, x: f32, y: f32, size: f32, ax: Align, ay: Align, up: bool) {
        let scale = PxScale::from(size);
        let f = self.font.as_scaled(scale);
        let w = self.text_width(s, size);
        let cap = f.ascent() * 0.72; // about the height of capitals
        let along = match ax {
            Align::Start => 0.0,
            Align::Middle => -w / 2.0,
            Align::End => -w,
        };
        let base = match ay {
            Align::Start => cap,
            Align::Middle => cap / 2.0,
            Align::End => 0.0,
        };
        // Glyphs laid out on a line from (0, base); mapped onto the canvas
        let mut pen = along;
        let mut prev = None;
        let mut dots: Vec<(f32, f32, f32)> = Vec::new();
        for ch in s.chars() {
            let id = f.glyph_id(ch);
            if let Some(p) = prev {
                pen += f.kern(p, id);
            }
            let g = id.with_scale_and_position(scale, ab_glyph::point(pen, base));
            if let Some(o) = self.font.outline_glyph(g) {
                let b = o.px_bounds();
                o.draw(|gx, gy, cov| dots.push((b.min.x + gx as f32, b.min.y + gy as f32, cov)));
            }
            pen += f.h_advance(id);
            prev = Some(id);
        }
        for (lx, ly, cov) in dots {
            let (cx, cy) = if up {
                (x + ly, y - lx)
            } else {
                (x + lx, y + ly)
            };
            self.blend(cx.round() as i64, cy.round() as i64, BLACK, cov.min(1.0));
        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        let raw: Vec<u8> = self.px.iter().flatten().copied().collect();
        image::save_buffer(
            path,
            &raw,
            self.w as u32,
            self.h as u32,
            image::ColorType::Rgb8,
        )
        .with_context(|| format!("could not write {}", path.display()))
    }
}

/// MATLAB's `jet` at t in [0, 1].
pub fn jet(t: f64) -> Rgb {
    let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
    let ch = |c: f64| ((1.5 - (4.0 * t - c).abs()).clamp(0.0, 1.0) * 255.0).round() as u8;
    [ch(3.0), ch(2.0), ch(1.0)]
}

/// Tick values: `n` values from lo to hi.
fn ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1).max(1) as f64)
        .collect()
}

/// Shortest label of a tick value.
fn label(v: f64) -> String {
    let s = format!("{:.2}", v);
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".into()
    } else {
        s.into()
    }
}

/// One map of the figure.
pub struct Panel<'a> {
    /// Values [distance from the apex x time]
    pub map: &'a Mat,
    pub title: String,
    /// Colour range and number of colour bar ticks
    pub range: [f64; 2],
    pub nticks: usize,
}

/// Axes of the figure: length of the maps' first row to last [mm], hours
/// per map column, and the frame [column, from 1] to mark [0: none].
pub struct Axes {
    pub length_mm: f64,
    pub hours_per_column: f64,
    pub mark_column: usize,
}

/// Hours between ticks: a round step giving 3 to 8 ticks.
fn hour_step(total: f64) -> f64 {
    for s in [
        0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 12.0, 24.0, 48.0,
    ] {
        if total / s <= 8.0 {
            return s;
        }
    }
    96.0
}

pub fn figure(panels: &[Panel], ax: &Axes, path: &Path) -> Result<()> {
    // One square map per panel with its colour bar, as `axis square`
    let (side, top, left, gap, bar) = (560i64, 120i64, 120i64, 230i64, 28i64);
    let w = left + panels.len() as i64 * (side + gap) - 40;
    let h = top + side + 110;
    let mut cv = Canvas::new(w as usize, h as usize)?;
    let fs = 22.0;
    for (pi, p) in panels.iter().enumerate() {
        let x0 = left + pi as i64 * (side + gap);
        let y0 = top;
        let (rows, cols) = (p.map.rows, p.map.cols);
        let [lo, hi] = p.range;
        // Map: pixel (x, y) shows the nearest matrix cell
        for py in 0..side {
            let r = ((py as f64 + 0.5) / side as f64 * rows as f64) as usize;
            for px in 0..side {
                let c = ((px as f64 + 0.5) / side as f64 * cols as f64) as usize;
                let v = p.map.get(r.min(rows - 1), c.min(cols - 1));
                cv.put(x0 + px, y0 + py, jet((v - lo) / (hi - lo)));
            }
        }
        // Frame marker [fblu]
        if ax.mark_column > 0 && ax.mark_column <= cols {
            let mx = x0 + ((ax.mark_column as f64 - 0.5) / cols as f64 * side as f64) as i64;
            cv.rect(mx - 2, y0 + 4, mx + 2, y0 + side - 4, RED);
        }
        cv.frame(x0 - 2, y0 - 2, x0 + side + 2, y0 + side + 2, 2, BLACK);

        // Time ticks [h]: column j [from 1] is at j * hours_per_column
        let total = cols as f64 * ax.hours_per_column;
        let step = hour_step(total);
        let mut t = step;
        while t <= total + 1e-9 {
            let c = t / ax.hours_per_column; // column, from 1
            let x = x0 as f64 + (c - 0.5) / cols as f64 * side as f64;
            cv.rect(x as i64 - 1, y0 + side - 10, x as i64 + 1, y0 + side, BLACK);
            cv.text(
                &label(t),
                x as f32,
                (y0 + side + 12) as f32,
                fs,
                Align::Middle,
                Align::Start,
                false,
            );
            t += step;
        }
        // Length ticks [mm]: row 1 at the apex
        for v in ticks(0.0, ax.length_mm, 5) {
            let y = y0 as f64 + v / ax.length_mm.max(1e-12) * side as f64;
            let y = y.clamp(y0 as f64, (y0 + side) as f64);
            cv.rect(x0, y as i64 - 1, x0 + 10, y as i64 + 1, BLACK);
            cv.text(
                &label(v),
                (x0 - 10) as f32,
                y as f32,
                fs,
                Align::End,
                Align::Middle,
                false,
            );
        }
        cv.text(
            "t (h)",
            (x0 + side / 2) as f32,
            (y0 + side + 50) as f32,
            fs,
            Align::Middle,
            Align::Start,
            false,
        );
        cv.text(
            "L (mm)",
            (x0 - 75) as f32,
            (y0 + side / 2) as f32,
            fs,
            Align::Middle,
            Align::Middle,
            true,
        );
        let mut ty = 20.0;
        for line in p.title.lines() {
            cv.text(
                line,
                (x0 + side / 2) as f32,
                ty,
                fs,
                Align::Middle,
                Align::Start,
                false,
            );
            ty += 32.0;
        }

        // Colour bar
        let bx = x0 + side + 24;
        for py in 0..side {
            let t = 1.0 - (py as f64 + 0.5) / side as f64;
            cv.rect(bx, y0 + py, bx + bar, y0 + py + 1, jet(t));
        }
        cv.frame(bx - 1, y0 - 1, bx + bar + 1, y0 + side + 1, 1, BLACK);
        for v in ticks(lo, hi, p.nticks) {
            let y = y0 as f64 + (1.0 - (v - lo) / (hi - lo)) * side as f64;
            let y = y.clamp(y0 as f64, (y0 + side) as f64);
            cv.rect(bx + bar - 6, y as i64 - 1, bx + bar, y as i64 + 1, BLACK);
            cv.text(
                &label(v),
                (bx + bar + 8) as f32,
                y as f32,
                fs,
                Align::Start,
                Align::Middle,
                false,
            );
        }
    }
    cv.save(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jet_ends() {
        assert_eq!(jet(0.0), [0, 0, 128]);
        assert_eq!(jet(0.5), [128, 255, 128]);
        assert_eq!(jet(1.0), [128, 0, 0]);
        assert_eq!(label(0.30000000000000004), "0.3");
        assert_eq!(label(8.0), "8");
    }
}
