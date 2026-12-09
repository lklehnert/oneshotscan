//! Correct the lean of printed uprights on either side of a crease.

mod scale;

use super::{Fold, text::agreement};
use opencv::{
    core::{BORDER_CONSTANT, Mat, Point, Size},
    imgproc,
    prelude::*,
};

pub(super) const PREVIEW_EDGE: f64 = 2400.0;
const COLUMNS: usize = 23;
const CENTER: usize = COLUMNS / 2;
const X_STEP: f64 = 0.006;
const MAX_TILT: i32 = 12;
const TILT_STEP: f64 = 0.015;

pub(super) struct StemWarp {
    lines: Vec<f64>,
    columns: Vec<[f64; COLUMNS]>,
    contours: Vec<[Contour; COLUMNS]>,
    widths: [f64; COLUMNS],
    interval: f64,
    width: usize,
    height: usize,
    fold_x: f64,
}

impl StemWarp {
    pub(super) fn offset(&self, x: f64, y: f64) -> [f64; 2] {
        let c = (x - self.fold_x) / X_STEP + CENTER as f64;
        if !(0.0..(COLUMNS - 1) as f64).contains(&c) {
            return [0.0; 2];
        }
        let y = y * (self.height - 1) as f64;
        let i = self.lines.partition_point(|&row| row < y);
        let first = i.saturating_sub(1);
        let (index, phase) = self.lines[first..(i + 1).min(self.lines.len())]
            .iter()
            .enumerate()
            .map(|(index, &line)| (index + first, y - line))
            .min_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .expect("a measured paragraph has lines");
        let neighbor = if phase < 0.0 {
            index.checked_sub(1)
        } else {
            (index + 1 < self.lines.len()).then_some(index + 1)
        };
        let half = neighbor
            .map_or(self.interval, |other| {
                (self.lines[other] - self.lines[index]).abs()
            })
            .min(self.interval)
            * 0.49;
        let j = c as usize;
        let t = c - j as f64;
        let outside = (self.lines[0] - 0.7 * self.interval - y)
            .max(y - self.lines[self.lines.len() - 1] - 0.45 * self.interval)
            .max(0.0);
        let width = ((1.0 - t) * self.widths[j] + t * self.widths[j + 1])
            * (1.0 - outside / (1.60 * self.interval)).max(0.0);
        if phase.abs() > half {
            return [width, 0.0];
        }
        // Keep a constant shear throughout the body of the letters. Fade
        // through the gap between lines so the next row can use its own axis.
        let solid = 0.60 * half;
        let fade = ((half - phase.abs()) / (half - solid)).clamp(0.0, 1.0);
        let slopes = &self.columns[index];
        let slope = slopes[j] * (1.0 - t) + slopes[j + 1] * t;
        let guides = &self.contours[index];
        let blend = ((phase + 0.26 * self.interval) / (0.50 * self.interval)).clamp(0.0, 1.0);
        let at = |c: Contour| c.top * (1.0 - blend) + c.bottom * blend;
        let vertical = at(guides[j]) * (1.0 - t) + at(guides[j + 1]) * t;
        [
            width + slope * phase * fade / (self.width - 1) as f64,
            vertical * fade / (self.height - 1) as f64,
        ]
    }
}

pub(super) fn measure(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
    supported: impl Fn(f64) -> bool,
) -> anyhow::Result<Vec<StemWarp>> {
    if w < 350 || h < 350 {
        return Ok(Vec::new());
    }
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, pixels)?;
    let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(1, 41))?;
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
    let pixels: Vec<_> = ink
        .data_typed::<u8>()?
        .iter()
        .zip(pixels)
        .map(|(&d, &p)| (f32::from(d) / f32::from(p.saturating_add(d)).max(25.0)).min(0.80))
        .collect();
    let ink = Mat::new_rows_cols_with_data(h as i32, w as i32, &pixels)?;
    let mut blurred = Mat::default();
    imgproc::gaussian_blur_def(&ink, &mut blurred, Size::new(3, 3), 0.65)?;
    let pixels = blurred.data_typed::<f32>()?;
    let gradient: Vec<_> = pixels
        .chunks_exact(w)
        .flat_map(|row| {
            std::iter::once(0.0)
                .chain(row.windows(3).map(|p| p[2] - p[0]))
                .chain([0.0])
        })
        .collect();

    let fold_x = fold.shape(0.85).0;
    if !(0.10..=0.90).contains(&fold_x) {
        return Ok(Vec::new());
    }
    let profile = |center: f64, radius: f64| {
        let lo = ((center - radius) * (w - 1) as f64).round() as usize;
        let hi = ((center + radius) * (w - 1) as f64).round() as usize;
        pixels
            .chunks_exact(w)
            .map(|r| r[lo..hi].iter().map(|&p| f64::from(p)).sum::<f64>() / (hi - lo) as f64)
            .collect::<Vec<_>>()
    };
    let left = profile(fold_x - 0.063, 0.018);
    let right = profile(fold_x + 0.058, 0.018);
    let bottom = |p: &[f64], y: usize| {
        (p[y - 3..y].iter().sum::<f64>() - p[y + 1..=y + 3].iter().sum::<f64>()) / 3.0
    };
    let strips: [_; COLUMNS] =
        std::array::from_fn(|i| profile(fold_x + (i as f64 - CENTER as f64) * X_STEP, 0.0048));
    let peaks: Vec<_> = (34..h - 22)
        .filter_map(|y| {
            let v = y as f64 / (h - 1) as f64;
            if !supported(v) || (fold.shape(v).0 - fold_x).abs() >= 0.009 {
                return None;
            }
            let peak = bottom(&left, y);
            if peak < 0.052 || (y - 7..=y + 7).any(|j| j != y && bottom(&left, j) > peak) {
                return None;
            }
            let (other, strength) = (y - 4..=y + 4)
                .map(|j| (j, bottom(&right, j)))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            let agreement = agreement(&left[y - 13..y + 5], &right[other - 13..other + 5]);
            (strength >= 0.047 && agreement >= 0.65).then_some((y + other) as f64 * 0.5)
        })
        .collect();

    let mut warps = Vec::new();
    for run in peaks.chunk_by(|a, b| (21.0..=41.0).contains(&(b - a))) {
        if run.len() < 4 {
            continue;
        }
        let interval = (run[run.len() - 1] - run[0]) / (run.len() - 1) as f64;
        if run
            .windows(2)
            .any(|p| (p[1] - p[0] - interval).abs() > 0.19 * interval)
        {
            continue;
        }
        let slopes = |u: f64, radius: usize| {
            let x = (u * (w - 1) as f64).round() as usize;
            run.iter()
                .map(|&b| tilt(&gradient, w, x, b.round() as usize, radius, interval))
                .collect::<Vec<_>>()
        };
        let Some(left_slope) = consensus(&slopes(fold_x - 0.062, 25), false) else {
            continue;
        };
        let Some(right_slope) = consensus(&slopes(fold_x + 0.058, 25), false) else {
            continue;
        };
        if (left_slope - right_slope).abs() > 0.07 || left_slope.abs().max(right_slope.abs()) > 0.10
        {
            continue;
        }
        let reference = 0.5 * (left_slope + right_slope);
        let mut by_line = vec![[0.0; COLUMNS]; run.len()];
        let length = run.len().min(5);
        for col in 1..COLUMNS - 1 {
            let u = fold_x + (col as f64 - CENTER as f64) * X_STEP;
            let evidence = slopes(u, 13);
            let mut weight = vec![0.0; run.len()];
            for (i, neighborhood) in evidence.windows(length).enumerate() {
                let Some(slope) = consensus(neighborhood, true) else {
                    continue;
                };
                let difference = slope - reference;
                if difference.abs() < 0.051 {
                    continue;
                }
                for j in i..i + length {
                    let distance = (j as f64 - (i as f64 + (length - 1) as f64 * 0.5)).abs();
                    let contribution = 1.0 / (1.0 + 0.55 * distance);
                    weight[j] += contribution;
                    let local = evidence[j]
                        .filter(|vote| vote.gain >= 0.025 && (vote.slope - slope).abs() <= 0.055);
                    let difference = local.map_or(difference, |vote| {
                        (0.50 * difference + 0.50 * (vote.slope - reference)).clamp(-0.15, 0.15)
                    });
                    by_line[j][col] += difference * contribution;
                }
            }
            for (row, weight) in by_line.iter_mut().zip(weight) {
                row[col] /= weight.max(1.0);
            }
        }
        let columns: Vec<_> = by_line
            .into_iter()
            .map(|row| {
                std::array::from_fn(|i| {
                    let b = row[i];
                    if i == 0 || i + 1 == COLUMNS || b == 0.0 {
                        return 0.0;
                    }
                    let a = row[i - 1];
                    let c = row[i + 1];
                    if a * b <= 0.0 && b * c <= 0.0 {
                        return 0.0;
                    }
                    0.18 * a + 0.64 * b + 0.18 * c
                })
            })
            .collect();
        let contours: Vec<_> = run
            .iter()
            .map(|&line| measure_contours(&left, &right, &strips, line, interval))
            .collect();
        let widths = scale::measure(&gradient, w, fold_x, run, interval);
        if widths.iter().any(|&u| u != 0.0)
            || columns.iter().flatten().any(|&v| v != 0.0)
            || contours
                .iter()
                .flatten()
                .any(|c| c.top != 0.0 || c.bottom != 0.0)
        {
            warps.push(StemWarp {
                lines: run.iter().map(|&b| b - 0.24 * interval).collect(),
                columns,
                contours,
                widths,
                interval,
                width: w,
                height: h,
                fold_x,
            });
        }
    }
    Ok(warps)
}

#[derive(Clone, Copy, Default)]
struct Contour {
    top: f64,
    bottom: f64,
}

fn edge_peak(profile: &[f64], row: f64, radius: usize, polarity: f64) -> (f64, f64) {
    let edge = |y: usize| {
        polarity
            * (profile[y + 1..=y + 3].iter().sum::<f64>() - profile[y - 3..y].iter().sum::<f64>())
            / 3.0
    };
    let center = row.round() as usize;
    let index = (center - radius..=center + radius)
        .max_by(|&a, &b| edge(a).total_cmp(&edge(b)))
        .expect("nonempty search");
    let [a, b, c] = [edge(index - 1), edge(index), edge(index + 1)];
    let shift = (0.5 * (c - a) / (2.0 * b - a - c).max(0.001)).clamp(-0.5, 0.5);
    (index as f64 + shift, b)
}

fn measure_contours(
    left: &[f64],
    right: &[f64],
    strips: &[Vec<f64>; COLUMNS],
    baseline: f64,
    interval: f64,
) -> [Contour; COLUMNS] {
    let top = baseline - 0.51 * interval;
    let (a, a_strength) = edge_peak(left, top, 4, 1.0);
    let (b, b_strength) = edge_peak(right, top, 4, 1.0);
    if a_strength.min(b_strength) < 0.056 || (a - b).abs() > 2.4 {
        return [Contour::default(); COLUMNS];
    }
    let top = 0.5 * (a + b);
    let measure = |profile: &[f64]| {
        let (a, ink_top) = edge_peak(profile, top, 3, 1.0);
        let (b, ink_bottom) = edge_peak(profile, baseline, 3, -1.0);
        let ratio = (b - a) / (baseline - top);
        // Reject profiles dominated by a descender, capital or word space.
        (ink_top.min(ink_bottom) >= 0.043 && (0.80..=1.22).contains(&ratio)).then_some(Contour {
            top: a - top,
            bottom: b - baseline,
        })
    };
    let observations: [_; COLUMNS] = std::array::from_fn(|i| measure(&strips[i]));
    std::array::from_fn(|i| {
        if i == 0 || i + 1 >= COLUMNS {
            return Contour::default();
        }
        let Some(main) = observations[i] else {
            return Contour::default();
        };
        let apply = |at: fn(Contour) -> f64| {
            let value = at(main);
            let mut agreeing = [observations[i - 1], observations[i + 1]]
                .into_iter()
                .flatten()
                .map(at)
                .filter(|&v| v * value > 0.0 && (v - value).abs() < 1.65)
                .peekable();
            if value.abs() < 0.57 || agreeing.peek().is_none() {
                0.0
            } else {
                let (sum, n) = agreeing.fold((value, 1.0), |(sum, n), v| (sum + v, n + 1.0));
                (sum / n).clamp(-2.7, 2.7)
            }
        };
        Contour {
            top: apply(|c| c.top),
            bottom: apply(|c| c.bottom),
        }
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Tilt {
    pub(crate) slope: f64,
    pub(crate) gain: f64,
}

fn consensus(votes: &[Option<Tilt>], require_gain: bool) -> Option<f64> {
    let mut values: Vec<_> = votes.iter().flatten().map(|vote| vote.slope).collect();
    if values.len() < votes.len().div_ceil(2).max(3) {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let median = values[values.len() / 2];
    let needed = (votes.len() * 3).div_ceil(5);
    if require_gain
        && votes
            .iter()
            .flatten()
            .filter(|vote| {
                (vote.slope - median).abs() <= 0.055
                    && vote.slope * median > 0.0
                    && vote.gain >= 0.021
            })
            .count()
            < needed
    {
        return None;
    }
    Some(median)
}

pub(crate) fn tilt(
    image: &[f32],
    width: usize,
    x: usize,
    baseline: usize,
    radius: usize,
    interval: f64,
) -> Option<Tilt> {
    if x < radius + 3 || x + radius + 4 >= width {
        return None;
    }
    let body = (0.50 * interval).round() as usize;
    let score = |slope: f64| {
        let mut data = [[0.0_f64; 3]; 2];
        for y in baseline - body..baseline - body / 2 {
            for gap in [body / 3, body / 2, 2 * body / 3] {
                if y + gap >= baseline - 1 {
                    continue;
                }
                let d = slope * gap as f64;
                let shift = d.floor() as isize;
                let fraction = (d - shift as f64) as f32;
                for u in x - radius..=x + radius {
                    let a = image[y * width + u];
                    let j = (y + gap) * width + (u as isize + shift) as usize;
                    let b = image[j] + fraction * (image[j + 1] - image[j]);
                    // Accumulate the two polarities separately, so a curved
                    // serif or one edge of a shadow cannot establish a slant.
                    for (sign, stats) in [1.0, -1.0].into_iter().zip(&mut data) {
                        let a = f64::from((sign * a).max(0.0));
                        let b = f64::from((sign * b).max(0.0));
                        stats[0] += a * b;
                        stats[1] += a * a;
                        stats[2] += b * b;
                    }
                }
            }
        }
        data.map(|[xy, xx, yy]| xy / (xx * yy).sqrt().max(1.0e-8))
    };
    let quality = |[a, b]: [f64; 2]| 0.5 * (a + b);
    let flat = score(0.0);
    let (slope, measured) = (-MAX_TILT..=MAX_TILT)
        .map(|i| {
            let slope = f64::from(i) * TILT_STEP;
            (slope, score(slope))
        })
        .max_by(|a, b| quality(a.1).total_cmp(&quality(b.1)))?;
    let gain = quality(measured) - quality(flat);
    (measured[0].min(measured[1]) >= 0.53
        && measured[0] >= flat[0] - 0.014
        && measured[1] >= flat[1] - 0.014)
        .then_some(Tilt { slope, gain })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_measured_body_height_and_ignores_single_ambiguous_strips() {
        let signal = |top: f64, bottom: f64| {
            (0..130)
                .map(|row| {
                    let y = f64::from(row);
                    (y - top).clamp(0.0, 1.0) * (bottom - y).clamp(0.0, 1.0) * 0.30
                })
                .collect::<Vec<_>>()
        };
        let neutral = signal(47.0, 62.0);
        let mut strips = std::array::from_fn(|_| neutral.clone());
        strips[6] = signal(45.0, 63.0);
        strips[7] = signal(45.0, 63.0);
        strips[12] = signal(45.0, 63.0);
        let fit = measure_contours(&neutral, &neutral, &strips, 61.5, 30.0);
        assert!(fit[6].top < -1.0 && fit[7].bottom > 0.5);
        assert_eq!(fit[12].top, 0.0);
        assert_eq!(fit[12].bottom, 0.0);
    }

    #[test]
    fn measures_lean_from_both_edges_of_uprights() {
        let w = 160;
        let h = 100;
        let baseline = 62;
        let estimate = |slope: f64| {
            let gradient: Vec<_> = (0..w * h)
                .map(|i| {
                    let x = (i % w) as f64;
                    let y = (i / w) as f64;
                    if !(42.0..64.0).contains(&y) {
                        return 0.0;
                    }
                    [56.0, 68.3, 82.4, 94.2]
                        .iter()
                        .map(|&start| {
                            let t = x - start - slope * (y - 50.0);
                            ((-t * t / 1.5).exp() - (-(t - 3.2).powi(2) / 1.5).exp()) as f32
                        })
                        .sum()
                })
                .collect();
            tilt(&gradient, w, 75, baseline, 24, 30.0).expect("coherent polarity pair")
        };
        for amount in [-0.12, 0.0, 0.12] {
            let measured = estimate(amount);
            assert!((measured.slope - amount).abs() <= 0.035);
            if amount != 0.0 {
                assert!(measured.gain > 0.022);
                assert!(consensus(&[Some(measured), None, Some(measured), None], true).is_none());
            }
        }
        let edge_noise = vec![0.0; w * h];
        assert!(tilt(&edge_noise, w, 7, baseline, 13, 30.0).is_none());
    }
}
