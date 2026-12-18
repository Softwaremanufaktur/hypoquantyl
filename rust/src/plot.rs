//! Figures as PNGs: maps [the velocity and REGR figure of show_results.m,
//! showTrackingProcessing: distance from the apex down, time across, a
//! colour bar each] and line charts over time [tip angles].

use crate::matrix::Mat;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use anyhow::{Context, Result};
use std::path::Path;

static FONT: &[u8] = include_bytes!("../assets/DejaVuSans-Bold-subset.ttf");

type Rgb = [u8; 3];
const BLACK: Rgb = [0, 0, 0];
const WHITE: Rgb = [255, 255, 255];
const RED: Rgb = [230, 0, 0];
const GREY: Rgb = [190, 190, 190];
const BLUE: Rgb = [0, 90, 200];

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
        self.text_rgb(s, x, y, size, ax, ay, up, BLACK);
    }

    #[allow(clippy::too_many_arguments)]
    fn text_rgb(
        &mut self,
        s: &str,
        x: f32,
        y: f32,
        size: f32,
        ax: Align,
        ay: Align,
        up: bool,
        c: Rgb,
    ) {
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
            self.blend(cx.round() as i64, cy.round() as i64, c, cov.min(1.0));
        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        use image::ImageEncoder;
        let raw: Vec<u8> = self.px.iter().flatten().copied().collect();
        let f = std::fs::File::create(path)
            .with_context(|| format!("could not write {}", path.display()))?;
        PngEncoder::new_with_quality(
            std::io::BufWriter::new(f),
            CompressionType::Best,
            FilterType::Adaptive,
        )
        .write_image(
            &raw,
            self.w as u32,
            self.h as u32,
            image::ExtendedColorType::Rgb8,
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

/// Blue - white - red at t in [0, 1] [negative - zero - positive].
pub fn diverging(t: f64) -> Rgb {
    let t = if t.is_nan() { 0.5 } else { t.clamp(0.0, 1.0) };
    let (a, b): (Rgb, Rgb) = if t < 0.5 {
        ([33, 102, 172], WHITE)
    } else {
        (WHITE, [178, 24, 43])
    };
    let u = if t < 0.5 { t * 2.0 } else { t * 2.0 - 1.0 };
    let mix = |k: usize| (a[k] as f64 + (b[k] as f64 - a[k] as f64) * u).round() as u8;
    [mix(0), mix(1), mix(2)]
}

/// Colours of a map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Colors {
    /// MATLAB's jet
    Jet,
    /// Blue - white - red, for signed values
    Diverging,
}

impl Colors {
    fn at(self, t: f64) -> Rgb {
        match self {
            Colors::Jet => jet(t),
            Colors::Diverging => diverging(t),
        }
    }
}

/// Tick values: `n` values from lo to hi.
fn ticks(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1).max(1) as f64)
        .collect()
}

/// Shortest label of a tick value.
pub fn label(v: f64) -> String {
    let s = format!("{:.4}", v);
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
    pub colors: Colors,
}

/// Axes of the figure: length of the maps' first row to last [mm], hours
/// per map column and at the first column, and the frame [column, from 1]
/// to mark [0: none].
pub struct Axes {
    pub length_mm: f64,
    pub hours_per_column: f64,
    pub first_column_hours: f64,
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
                let col = if v.is_nan() {
                    GREY
                } else {
                    p.colors.at((v - lo) / (hi - lo))
                };
                cv.put(x0 + px, y0 + py, col);
            }
        }
        // Frame marker [fblu]
        if ax.mark_column > 0 && ax.mark_column <= cols {
            let mx = x0 + ((ax.mark_column as f64 - 0.5) / cols as f64 * side as f64) as i64;
            cv.rect(mx - 2, y0 + 4, mx + 2, y0 + side - 4, RED);
        }
        cv.frame(x0 - 2, y0 - 2, x0 + side + 2, y0 + side + 2, 2, BLACK);

        // Time ticks [h]: column j [from 0] is at h0 + j * hours_per_column
        let (h0, hpc) = (ax.first_column_hours, ax.hours_per_column);
        let last = h0 + (cols as f64 - 1.0) * hpc;
        let step = hour_step(last);
        let mut t = ((h0 - hpc / 2.0) / step).ceil().max(0.0) * step;
        while t <= last + 1e-9 {
            let c = (t - h0) / hpc; // column, from 0
            let x = x0 as f64 + (c + 0.5) / cols as f64 * side as f64;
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
            cv.rect(bx, y0 + py, bx + bar, y0 + py + 1, p.colors.at(t));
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

/// A round tick step giving 4 to 8 ticks over `span`.
fn nice_step(span: f64) -> f64 {
    if !(span > 0.0) {
        return 1.0;
    }
    let p = 10f64.powf((span / 8.0).log10().floor());
    for m in [1.0, 2.0, 2.5, 5.0, 10.0, 20.0] {
        if span / (m * p) <= 8.0 {
            return m * p;
        }
    }
    20.0 * p
}

/// One line chart of the figure: values over time.
pub struct LinePanel<'a> {
    pub title: String,
    pub ylabel: String,
    /// Hours of each value
    pub hours: &'a [f64],
    /// Mean and its standard error [drawn as a band]; NaN: no value
    pub mean: &'a [f64],
    pub sem: &'a [f64],
    /// Thin grey lines [one per seedling]
    pub others: Vec<&'a [f64]>,
    /// y range [lo == hi: from the values]
    pub range: [f64; 2],
    /// Label of the x axis [values in `hours`; "" : "t (h)"]
    pub xlabel: String,
    /// A fitted curve [drawn red, over the rest]
    pub fit: Option<&'a [f64]>,
}

impl Canvas {
    /// Line `w` pixels wide, anti-aliased by covering it with discs.
    fn line(&mut self, a: (f64, f64), b: (f64, f64), w: f64, c: Rgb) {
        let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
        let n = (len * 2.0).ceil().max(1.0) as usize;
        let r = w / 2.0;
        let ri = r.ceil() as i64 + 1;
        let mut done = std::collections::HashSet::new();
        for i in 0..=n {
            let t = i as f64 / n as f64;
            let (x, y) = (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
            for py in (y.floor() as i64 - ri)..=(y.ceil() as i64 + ri) {
                for px in (x.floor() as i64 - ri)..=(x.ceil() as i64 + ri) {
                    let d = ((px as f64 + 0.5 - x).powi(2) + (py as f64 + 0.5 - y).powi(2)).sqrt();
                    let cov = (r + 0.5 - d).clamp(0.0, 1.0) as f32;
                    if cov > 0.0 && (cov >= 1.0 || !done.contains(&(px, py))) {
                        if cov >= 1.0 {
                            done.insert((px, py));
                        }
                        self.blend(px, py, c, cov);
                    }
                }
            }
        }
    }
}

/// Line charts side by side, sharing the time axis; `mark_hours`: a red
/// line at that time [blue light].
pub fn line_figure(panels: &[LinePanel], mark_hours: Option<f64>, path: &Path) -> Result<()> {
    let (wd, ht, top, left, gap) = (640i64, 480i64, 110i64, 130i64, 140i64);
    let w = left + panels.len() as i64 * (wd + gap) - 60;
    let h = top + ht + 110;
    let mut cv = Canvas::new(w as usize, h as usize)?;
    let fs = 22.0;
    for (pi, p) in panels.iter().enumerate() {
        let x0 = left + pi as i64 * (wd + gap);
        let y0 = top;
        let fin = |v: &f64| v.is_finite();
        let tmin = p
            .hours
            .iter()
            .copied()
            .filter(fin)
            .fold(f64::INFINITY, f64::min);
        let tmax = p
            .hours
            .iter()
            .copied()
            .filter(fin)
            .fold(f64::NEG_INFINITY, f64::max);
        let (tmin, tmax) = if tmax > tmin {
            (tmin, tmax)
        } else {
            (0.0, 1.0)
        };
        let [mut lo, mut hi] = p.range;
        if !(hi > lo) {
            let mut vals: Vec<f64> = p.others.iter().flat_map(|o| o.iter().copied()).collect();
            vals.extend(p.mean.iter().zip(p.sem).flat_map(|(m, e)| [m - e, m + e]));
            vals.extend(p.fit.unwrap_or(&[]).iter().copied());
            vals.push(0.0);
            lo = vals
                .iter()
                .copied()
                .filter(fin)
                .fold(f64::INFINITY, f64::min);
            hi = vals
                .iter()
                .copied()
                .filter(fin)
                .fold(f64::NEG_INFINITY, f64::max);
            if !(hi > lo) {
                lo -= 1.0;
                hi += 1.0;
            }
            let st = nice_step(hi - lo);
            lo = (lo / st).floor() * st;
            hi = (hi / st).ceil() * st;
        }
        let xs = |t: f64| x0 as f64 + (t - tmin) / (tmax - tmin) * wd as f64;
        let ys = |v: f64| y0 as f64 + (hi - v.clamp(lo, hi)) / (hi - lo) * ht as f64;

        // Zero line and marker
        if lo < 0.0 && hi > 0.0 {
            let y = ys(0.0).round() as i64;
            cv.rect(x0, y, x0 + wd, y + 1, GREY);
        }
        if let Some(m) = mark_hours.filter(|m| *m >= tmin && *m <= tmax) {
            let x = xs(m).round() as i64;
            cv.rect(x - 1, y0 + 2, x + 2, y0 + ht - 2, RED);
        }
        // Standard error band, column by column
        for i in 1..p.hours.len() {
            let (ta, tb) = (p.hours[i - 1], p.hours[i]);
            let (ma, mb, ea, eb) = (p.mean[i - 1], p.mean[i], p.sem[i - 1], p.sem[i]);
            if ![ta, tb, ma, mb, ea, eb].iter().all(|v| v.is_finite()) {
                continue;
            }
            let (xa, xb) = (xs(ta), xs(tb));
            for px in xa.round() as i64..xb.round() as i64 {
                let t = ((px as f64 + 0.5 - xa) / (xb - xa)).clamp(0.0, 1.0);
                let (m, e) = (ma + t * (mb - ma), ea + t * (eb - ea));
                let (ya, yb) = (ys(m + e).round() as i64, ys(m - e).round() as i64);
                for py in ya..=yb {
                    cv.blend(px, py, BLUE, 0.18);
                }
            }
        }
        // Lines: seedlings thin and grey, the mean thick and blue
        let draw = |cv: &mut Canvas, v: &[f64], wdt: f64, c: Rgb| {
            for i in 1..v.len().min(p.hours.len()) {
                let (a, b) = (v[i - 1], v[i]);
                if a.is_finite() && b.is_finite() {
                    cv.line((xs(p.hours[i - 1]), ys(a)), (xs(p.hours[i]), ys(b)), wdt, c);
                }
            }
        };
        for o in &p.others {
            draw(&mut cv, o, 1.5, [150, 150, 150]);
        }
        draw(&mut cv, p.mean, 3.5, BLUE);
        if let Some(f) = p.fit {
            draw(&mut cv, f, 3.0, RED);
        }
        cv.frame(x0 - 2, y0 - 2, x0 + wd + 2, y0 + ht + 2, 2, BLACK);

        // Ticks
        let step = hour_step(tmax - tmin);
        let mut t = (tmin / step).ceil() * step;
        while t <= tmax + 1e-9 {
            let x = xs(t);
            cv.rect(x as i64 - 1, y0 + ht - 10, x as i64 + 1, y0 + ht, BLACK);
            cv.text(
                &label(t),
                x as f32,
                (y0 + ht + 12) as f32,
                fs,
                Align::Middle,
                Align::Start,
                false,
            );
            t += step;
        }
        let st = nice_step(hi - lo);
        let mut v = (lo / st).ceil() * st;
        while v <= hi + 1e-9 * st {
            let y = ys(v);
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
            v += st;
        }
        cv.text(
            if p.xlabel.is_empty() {
                "t (h)"
            } else {
                &p.xlabel
            },
            (x0 + wd / 2) as f32,
            (y0 + ht + 50) as f32,
            fs,
            Align::Middle,
            Align::Start,
            false,
        );
        cv.text(
            &p.ylabel,
            (x0 - 85) as f32,
            (y0 + ht / 2) as f32,
            fs,
            Align::Middle,
            Align::Middle,
            true,
        );
        let mut ty = 20.0;
        for line in p.title.lines() {
            cv.text(
                line,
                (x0 + wd / 2) as f32,
                ty,
                fs,
                Align::Middle,
                Align::Start,
                false,
            );
            ty += 32.0;
        }
    }
    cv.save(path)
}

/// A photo to draw on: grey pictures placed side by side, lines and
/// labels on top.
pub struct Picture {
    cv: Canvas,
}

impl Picture {
    /// A black picture of `w` x `h`.
    pub fn new(w: usize, h: usize) -> Result<Self> {
        let mut cv = Canvas::new(w, h)?;
        cv.px.iter_mut().for_each(|p| *p = BLACK);
        Ok(Picture { cv })
    }

    /// Grey pixels [row by row, `w` x `h`] placed at (x0, y0).
    pub fn grey(&mut self, x0: usize, y0: usize, w: usize, h: usize, px: &[u8]) {
        for y in 0..h {
            for x in 0..w {
                let v = px[y * w + x];
                self.cv.put((x0 + x) as i64, (y0 + y) as i64, [v, v, v]);
            }
        }
    }

    /// Line through the points [x, y], `width` pixels wide.
    pub fn polyline(&mut self, pts: &[[f64; 2]], width: f64, c: [u8; 3]) {
        for w in pts.windows(2) {
            self.cv
                .line((w[0][0], w[0][1]), (w[1][0], w[1][1]), width, c);
        }
    }

    /// Text with its top left corner at (x, y), with a dark outline.
    /// A dashed line through `pts`: dashes and gaps `dash` pixels long.
    pub fn dashed(&mut self, pts: &[[f64; 2]], width: f64, c: [u8; 3], dash: f64) {
        let mut s = 0.0; // length along the line
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let l = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
            let mut t = 0.0;
            while t < l {
                // to the next dash boundary or the end of the segment
                let step = (dash - (s + t) % dash).min(l - t).max(1e-9);
                if ((s + t) / dash).floor() as i64 % 2 == 0 {
                    let p = |u: f64| (a[0] + (b[0] - a[0]) * u / l, a[1] + (b[1] - a[1]) * u / l);
                    self.cv.line(p(t), p(t + step), width, c);
                }
                t += step;
            }
            s += l;
        }
    }

    pub fn label(&mut self, s: &str, x: f64, y: f64, size: f32, c: [u8; 3]) {
        for (dx, dy) in [(-2.0, 0.0), (2.0, 0.0), (0.0, -2.0), (0.0, 2.0)] {
            self.cv.text_rgb(
                s,
                (x + dx) as f32,
                (y + dy) as f32,
                size,
                Align::Start,
                Align::Start,
                false,
                BLACK,
            );
        }
        self.cv.text_rgb(
            s,
            x as f32,
            y as f32,
            size,
            Align::Start,
            Align::Start,
            false,
            c,
        );
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.cv.save(path)
    }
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
        assert_eq!(diverging(0.5), WHITE);
        assert_eq!(nice_step(37.0), 5.0);
        assert_eq!(nice_step(0.8), 0.1);
    }
}
