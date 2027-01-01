//! Register individual text bands against both flanks of a fold.

use super::{Fold, text::agreement};
use opencv::{
    core::{BORDER_CONSTANT, Mat, Point, Size},
    imgproc,
    prelude::*,
};

pub(super) const PREVIEW_ROWS: usize = 108;

const STEP: f64 = 0.006;
const STRIPS: usize = 27;
const MIDDLE: usize = STRIPS / 2;

#[derive(Clone, Copy, Default)]
struct Fit {
    shift: f64,
    stretch: f64,
}

pub(super) struct Line {
    center: f64,
    baseline: f64,
    fits: [Fit; STRIPS],
    height: usize,
    near_edge: bool,
}

impl Line {
    pub(super) fn offset(&self, u: f64, v: f64) -> f64 {
        let strip = MIDDLE as f64 + (u - self.center) / STEP;
        if !(0.0..(STRIPS - 1) as f64).contains(&strip) {
            return 0.0;
        }
        let y = v * (self.height - 1) as f64;
        let distance = y - self.baseline;
        let k = strip as usize;
        let t = strip - k as f64;
        let offset = |f: Fit| f.shift + f.stretch * distance.clamp(-16.0, 3.0);
        let dv = (1.0 - t) * offset(self.fits[k]) + t * offset(self.fits[k + 1]);
        // Fade above the ascenders and below the baseline. Limit the slope
        // where the text nearly touches the fixed silhouette.
        let (above, below) = if self.near_edge {
            (
                23.0,
                (self.height as f64 - 1.0 - self.baseline - 1.0).clamp(3.0, 12.0),
            )
        } else {
            (18.0, 5.0)
        };
        let top = ((distance + above) / if self.near_edge { 8.0 } else { 6.0 }).clamp(0.0, 1.0);
        let bottom = (1.0 - (distance - 1.0).max(0.0) / below).clamp(0.0, 1.0);
        let margin = 0.52 * (self.height as f64 - 1.0 - y).max(0.0);
        (dv * top * bottom).clamp(-margin, margin) / (self.height - 1) as f64
    }
}

pub(super) fn measure(w: usize, h: usize, fold: &Fold, pixels: &[u8]) -> anyhow::Result<Vec<Line>> {
    measure_lines(w, h, fold, pixels, h.saturating_sub(PREVIEW_ROWS), |_| true)
}

pub(super) fn measure_body(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
    supported: impl Fn(f64) -> bool,
) -> anyhow::Result<Vec<Line>> {
    measure_lines(w, h, fold, pixels, 0, supported)
}

fn measure_lines(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
    start: usize,
    supported: impl Fn(f64) -> bool,
) -> anyhow::Result<Vec<Line>> {
    let near_edge = start != 0;
    let source = Mat::new_rows_cols_with_data((h - start) as i32, w as i32, pixels)?;
    // A vertical closing estimates the brightness across a glyph without
    // mixing the two differently lit faces of the fold.
    let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(1, 25))?;
    let mut ink = Mat::default();
    imgproc::morphology_ex(
        &source,
        &mut ink,
        imgproc::MORPH_BLACKHAT,
        &kernel,
        Point::new(-1, -1),
        1,
        BORDER_CONSTANT,
        imgproc::morphology_default_border_value()?,
    )?;
    let values = ink.data_typed::<u8>()?;
    let mut prefix = vec![0.0; (w + 1) * (h - start)];
    for (row, ink) in prefix.chunks_exact_mut(w + 1).zip(values.chunks_exact(w)) {
        for (x, &value) in ink.iter().enumerate() {
            row[x + 1] = row[x] + ((f64::from(value) - 9.0) / 35.0).clamp(0.0, 1.0);
        }
    }

    let center = fold.shape(0.98).0;
    if !(0.10..=0.90).contains(&center) {
        return Ok(Vec::new());
    }
    let profile = |u: f64, radius: f64| {
        let a = ((u - radius) * (w - 1) as f64).round() as usize;
        let b = ((u + radius) * (w - 1) as f64).round() as usize;
        let raw: Vec<_> = prefix
            .chunks_exact(w + 1)
            .map(|p| (p[b] - p[a]) / (b - a) as f64)
            .collect();
        raw.windows(3)
            .map(|p| 0.22 * p[0] + 0.56 * p[1] + 0.22 * p[2])
            .collect::<Vec<_>>()
    };
    let left = profile(center - 0.061, 0.015);
    let right = profile(center + if near_edge { 0.027 } else { 0.052 }, 0.012);
    let probes: [_; STRIPS] =
        std::array::from_fn(|i| profile(center + (i as f64 - MIDDLE as f64) * STEP, 0.006));
    let edge = |p: &[f64], y: usize| {
        p[y - 4..y].iter().sum::<f64>() - p[y..y + 3].iter().sum::<f64>() * (4.0 / 3.0)
    };
    let mut lines = Vec::new();
    for y in 46..left.len() - 3 {
        let v = (y + start + 1) as f64 / (h - 1) as f64;
        if !supported(v) || (!near_edge && (v > 0.952 || (center - fold.shape(v).0).abs() > 0.009))
        {
            continue;
        }
        let strength = edge(&left, y);
        if strength < 0.50
            || (y - 3..=y + 3)
                .filter(|&j| j != y && j + 3 <= left.len())
                .any(|j| strength <= edge(&left, j))
        {
            continue;
        }
        let Some(other) = (y - 3..=y + 3)
            .filter(|&j| j + 3 <= right.len())
            .max_by(|&a, &b| edge(&right, a).total_cmp(&edge(&right, b)))
        else {
            continue;
        };
        if edge(&right, other) < 0.38
            || lines.iter().any(|line: &Line| {
                line.baseline + if near_edge { 23.0 } else { 15.0 } > (y + start) as f64
            })
        {
            continue;
        }
        let height = (left.len() - y.max(other) - 1).min(3);
        let domain: Vec<_> = (0..=17 + height).map(|i| i as f64 - 17.0).collect();
        let a = &left[y - 17..=y + height];
        let b = &right[other - 17..=other + height];
        if agreement(a, b) < 0.75 {
            continue;
        }
        let baseline = 0.5 * (y + other) as f64;
        let mut fits = [Fit::default(); STRIPS];
        let found: [_; STRIPS] =
            std::array::from_fn(|i| register(&domain, a, b, &probes[i], baseline));
        for (i, dst) in fits.iter_mut().enumerate().skip(1).take(STRIPS - 2) {
            let Some(fit) = found[i] else { continue };
            let local = (i.abs_diff(MIDDLE) as f64 * STEP - 0.046).max(0.0);
            let weight = (1.0 - local / 0.028).max(0.0);
            let neighbors = [found[i - 1], found[i + 1]];
            let corroborates = |value: f64, other: f64, tolerance: f64| {
                value.signum() == other.signum() && (value - other).abs() <= tolerance
            };
            if neighbors
                .iter()
                .flatten()
                .any(|f| corroborates(fit.shift, f.shift, 1.45))
            {
                dst.shift = fit.shift * weight;
            }
            if neighbors
                .iter()
                .flatten()
                .any(|f| corroborates(fit.stretch, f.stretch, 0.08))
            {
                dst.stretch = fit.stretch * weight;
            }
        }
        if fits.iter().any(|f| f.shift != 0.0 || f.stretch != 0.0) {
            // Profile smoothing removes noise at individual letter boundaries.
            let fitted = fits;
            for (i, fit) in fits.iter_mut().enumerate().skip(1).take(STRIPS - 2) {
                let [a, b, c] = [fitted[i - 1], fitted[i], fitted[i + 1]];
                fit.shift = 0.18 * a.shift + 0.64 * b.shift + 0.18 * c.shift;
                fit.stretch = 0.18 * a.stretch + 0.64 * b.stretch + 0.18 * c.stretch;
            }
            lines.push(Line {
                center,
                baseline: baseline + (start + 1) as f64,
                fits,
                height: h,
                near_edge,
            });
        }
    }
    Ok(lines)
}

fn register(domain: &[f64], a: &[f64], b: &[f64], sample: &[f64], baseline: f64) -> Option<Fit> {
    let mut values = [0.0; 21];
    let values = &mut values[..domain.len()];
    let mut score = |shift: f64, stretch: f64| {
        for (v, &y) in values.iter_mut().zip(domain) {
            let at = (baseline + y * (1.0 + stretch) + shift).clamp(0.0, (sample.len() - 2) as f64);
            let i = at as usize;
            *v = sample[i] + (sample[i + 1] - sample[i]) * (at - i as f64);
        }
        [agreement(a, values), agreement(b, values)]
    };
    let quality = |[a, b]: [f64; 2]| a.min(b) * 0.5 + (a + b) * 0.25;
    let uncorrected = quality(score(0.0, 0.0));
    let mut translated = Fit::default();
    let mut accuracy = uncorrected;
    for k in -7..=7 {
        let shift = f64::from(k) * 0.5;
        let accuracy_at_shift = quality(score(shift, 0.0)) - 0.010 * shift.abs();
        if accuracy_at_shift > accuracy {
            accuracy = accuracy_at_shift;
            translated.shift = shift;
        }
    }

    // Stretching can confuse a taller letter with a distorted line. Require
    // both reference profiles to gain beyond what a translation can achieve.
    let [left, right] = score(translated.shift, 0.0);
    let mut fit = translated;
    for k in -7..=7 {
        let shift = f64::from(k) * 0.5;
        for l in [-2, -1, 1, 2, 3] {
            let stretch = f64::from(l) * 0.06;
            let matches = score(shift, stretch);
            let candidate = quality(matches) - 0.010 * shift.abs() - 0.14 * stretch.abs();
            if candidate > accuracy && matches[0] > left + 0.009 && matches[1] > right + 0.009 {
                accuracy = candidate;
                fit = Fit { shift, stretch };
            }
        }
    }
    (accuracy >= 0.79 && accuracy - uncorrected >= 0.020).then_some(fit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crease_geometry::{Kink, hat};

    #[test]
    fn aligns_edge_text_without_moving_the_silhouette() -> anyhow::Result<()> {
        let w = 1600;
        let h = 1260;
        let fold = Fold {
            guides: [0.2, 0.5, 0.8]
                .map(|row| Kink {
                    center: 0.5,
                    radius: 0.04,
                    row,
                    amplitude: 0.008,
                    score: 2.0,
                })
                .to_vec(),
        };
        let draw = |deformed| {
            let mut pixels: Vec<_> = (0..w * h)
                .map(|i| if i % w < 742 { 218_u8 } else { 145_u8 })
                .collect();
            for (i, x) in (663..913).step_by(9).enumerate() {
                let (shift, stretch) = if deformed {
                    (
                        -3.0 * hat((x as f64 - 748.0) / 29.0),
                        0.19 * hat((x as f64 - 802.0) / 33.0),
                    )
                } else {
                    (0.0, 0.0)
                };
                for baseline in [1223.0, 1253.0] {
                    let end = (baseline + shift).round() as usize;
                    let cap_height = if i % 4 == 1 { 15.0 } else { 11.0 };
                    let start = end - (cap_height * (1.0 + stretch)).round() as usize;
                    for y in start..end {
                        for dx in 0..6 {
                            if dx == 0 || dx == 5 || y == start || y == end - 1 {
                                pixels[y * w + x + dx] -= 50;
                            }
                        }
                    }
                }
            }
            pixels
        };
        let lines = measure(w, h, &fold, &draw(true)[(h - PREVIEW_ROWS) * w..])?;
        let offset = |x: f64, y: f64| {
            lines
                .iter()
                .map(|line| line.offset(x / (w - 1) as f64, y / (h - 1) as f64))
                .sum::<f64>()
                * (h - 1) as f64
        };
        assert_eq!(lines.len(), 2);
        assert!(offset(748.0, 1253.0) < -1.5);
        assert!(offset(802.0, 1241.0) < -0.5);
        assert_eq!(offset(748.0, 1259.0), 0.0);
        assert_eq!(offset(748.0, 1170.0), 0.0);
        assert_eq!(offset(600.0, 1253.0), 0.0);
        assert!(measure(w, h, &fold, &draw(false)[(h - PREVIEW_ROWS) * w..])?.is_empty());
        Ok(())
    }
}
