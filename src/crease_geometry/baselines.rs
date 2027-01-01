//! Correct the residual shear in body text spanning a confirmed fold.

use super::{Fold, text::agreement};
use opencv::prelude::*;
use std::ops::Range;

const STRIPS: usize = 19;
const MIDDLE: usize = STRIPS / 2;
const X_STEP: f64 = 0.0105;
const Y_STEP: usize = 12;
const SEARCH: usize = 6;
const SMOOTH: [f64; 7] = [0.12, 0.41, 0.80, 1.0, 0.80, 0.41, 0.12];

pub(super) struct Baselines {
    rows: Vec<[f64; STRIPS]>,
    height: usize,
}

impl Baselines {
    pub(super) fn offset(&self, u: f64, v: f64, fold: &Fold) -> f64 {
        let column = MIDDLE as f64 + (u - fold.shape(v).0) / X_STEP;
        if v <= 0.0 || v >= 1.0 || !(0.0..(STRIPS - 1) as f64).contains(&column) {
            return 0.0;
        }
        let row = v * (self.height - 1) as f64 / Y_STEP as f64;
        let (i, j) = (row as usize, column as usize);
        let dx = column - j as f64;
        let dy = row - i as f64;
        let interpolate = |values: &[f64; STRIPS]| (1.0 - dx) * values[j] + dx * values[j + 1];
        let dv = (1.0 - dy) * interpolate(&self.rows[i]) + dy * interpolate(&self.rows[i + 1]);
        let guide_distance = fold
            .guides
            .iter()
            .map(|guide| (guide.row - v).abs())
            .fold(1.0, f64::min);
        dv / (self.height - 1) as f64 * (guide_distance / 0.008).min(1.0)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.rows.iter().flatten().all(|shift| *shift == 0.0)
    }
}

pub(super) fn measure(w: usize, h: usize, fold: &Fold, pixels: &[u8]) -> anyhow::Result<Baselines> {
    let (_, stats) = super::components(w, h, pixels)?;
    let scale = w.max(h) as f64 / 1600.0;
    let mut bottoms = vec![Vec::new(); h];
    for s in stats.data_typed::<i32>()?.chunks_exact(5).skip(1) {
        let (width, height) = (f64::from(s[2]), f64::from(s[3]));
        if (7.0 * scale..=22.0 * scale).contains(&height)
            && width >= 2.5 * scale
            && width <= 1.35 * height
            && f64::from(s[4]) > 0.20 * width * height
        {
            bottoms[(s[1] + s[3] - 1) as usize]
                .push((f64::from(s[0]) + width * 0.5) / (w - 1) as f64);
        }
    }

    let mut rows = vec![[0.0; STRIPS]; (h - 1).div_ceil(Y_STEP) + 1];
    let mut weights = vec![0.0; rows.len()];
    let half_window = (55.0 * scale).round() as usize;
    for y in (half_window..h - half_window).step_by(Y_STEP) {
        let center = fold.shape(y as f64 / (h - 1) as f64).0;
        let band = &bottoms[y - half_window..y + half_window];
        let profile = |column: f64, radius: f64| {
            let counts = band.iter().map(|glyphs| {
                glyphs
                    .iter()
                    .filter(|&&u| (u - column).abs() <= radius)
                    .count() as f64
            });
            let mut profile = vec![0.0; band.len()];
            for (i, count) in counts.enumerate() {
                let start = i.saturating_sub(3);
                let end = (i + 4).min(profile.len());
                for (j, out) in profile.iter_mut().enumerate().take(end).skip(start) {
                    *out += count * SMOOTH[j + 3 - i];
                }
            }
            profile
        };

        // Using the bottoms of compact components gives a much sharper
        // signal than ink density on a reflective crease. Both sides must
        // contain the same rows, with a continuous chain of matches between.
        let reference = profile(center - 5.5 * X_STEP, 0.018);
        let Some(peaks) = text_rows(&reference) else {
            continue;
        };
        let measure = |sample: &[f64]| shift(&reference, sample, &peaks);
        let Some(right) = measure(&profile(center + 5.5 * X_STEP, 0.018)) else {
            continue;
        };
        let matches: [_; STRIPS] = std::array::from_fn(|j| {
            let u = center + (j as f64 - MIDDLE as f64) * X_STEP;
            measure(&profile(u, 0.011))
        });
        let Some((start, end)) = connected_strips(&matches) else {
            continue;
        };
        let target = 0.5 * right;
        let mut offsets = [0.0; STRIPS];
        for (j, offset) in offsets.iter_mut().enumerate().take(end + 1).skip(start) {
            let left = (start..=j).rev().find_map(|k| matches[k].map(|s| (k, s)));
            let right = (j..=end).find_map(|k| matches[k].map(|s| (k, s)));
            let shift = match (left, right) {
                (Some((a, s)), Some((b, t))) if a != b => {
                    s + (t - s) * (j - a) as f64 / (b - a) as f64
                }
                (Some((_, s)), _) | (_, Some((_, s))) => s,
                _ => target,
            };
            let weight = ((j - start + 1).min(end - j + 1) as f64 / 2.0).min(1.0);
            *offset = weight * (shift - target);
        }

        // Register each observation over the rows it actually saw. A window
        // straddling a paragraph edge can still straighten its first line.
        let first = y - half_window + peaks[0];
        let last = y - half_window + peaks[peaks.len() - 1];
        let lo = first.saturating_sub(2 * Y_STEP) / Y_STEP;
        let hi = ((last + 2 * Y_STEP) / Y_STEP).min(rows.len() - 1);
        for i in lo..=hi {
            let pos = i * Y_STEP;
            let outside = first.saturating_sub(pos).max(pos.saturating_sub(last));
            let edge = (1.0 - outside as f64 / (2 * Y_STEP) as f64).max(0.0);
            let weight =
                edge * (1.0 - (pos.abs_diff(y) as f64 / (half_window + Y_STEP) as f64).min(1.0));
            weights[i] += weight;
            for (dst, src) in rows[i].iter_mut().zip(offsets) {
                *dst += weight * src;
            }
        }
    }

    for (row, weight) in rows.iter_mut().zip(weights) {
        for value in row {
            // Downweight places where only the far edge of a window reached.
            *value /= weight.max(1.0);
        }
    }
    Ok(Baselines { rows, height: h })
}

fn connected_strips(matches: &[Option<f64>; STRIPS]) -> Option<(usize, usize)> {
    // Allow a weak strip at the crease. Stop when the displacement
    // jumps across a gutter into a neighboring paragraph.
    let extend = |dir: isize| {
        let mut end = MIDDLE;
        let mut prev = matches[MIDDLE];
        loop {
            let next = (end as isize + dir) as usize;
            if !(1..STRIPS - 1).contains(&next) {
                return end;
            }
            let farther = (end as isize + 2 * dir) as usize;
            let Some(shift) = matches[next].or(matches[farther]) else {
                return end;
            };
            if prev.is_some_and(|p| (p - shift).abs() > 2.1) {
                return end;
            }
            prev = Some(shift);
            end = next;
        }
    };
    let (start, end) = (extend(-1), extend(1));
    if start > MIDDLE - 4 || end < MIDDLE + 4 {
        return None;
    }
    let shifts = &matches[start..=end];
    let (min, max) = shifts
        .iter()
        .flatten()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &s| {
            (min.min(s), max.max(s))
        });
    (max - min >= 1.4 && shifts.iter().filter(|m| m.is_some()).count() + 2 >= shifts.len())
        .then_some((start, end))
}

fn text_rows(profile: &[f64]) -> Option<Vec<usize>> {
    let mean = profile.iter().sum::<f64>() / profile.len() as f64;
    let mut peaks = Vec::new();
    for i in SEARCH..profile.len() - SEARCH {
        if profile[i] > mean + 1.0
            && profile[i] >= profile[i - 4..i].iter().copied().fold(0.0, f64::max)
            && profile[i] > profile[i + 1..=i + 4].iter().copied().fold(0.0, f64::max)
            && peaks.last().is_none_or(|&j| i - j >= 8)
        {
            peaks.push(i);
        }
    }
    (peaks
        .windows(2)
        .filter(|p| (11..=27).contains(&(p[1] - p[0])))
        .count()
        >= 3)
        .then_some(peaks)
}

fn shift(reference: &[f64], sample: &[f64], peaks: &[usize]) -> Option<f64> {
    let score = |shift, range: Range<usize>| {
        agreement(
            &reference[range.clone()],
            &sample[range.start + shift - SEARCH..range.end + shift - SEARCH],
        )
    };
    let start = peaks[0].saturating_sub(4).max(SEARCH);
    let end = (peaks[peaks.len() - 1] + 5).min(reference.len() - SEARCH);
    let middle = (peaks[peaks.len() / 2 - 1] + peaks[peaks.len() / 2]) / 2;
    let scores: [_; 2 * SEARCH + 1] = std::array::from_fn(|s| score(s, start..end));
    let best = (0..scores.len()).max_by(|&a, &b| scores[a].total_cmp(&scores[b]))?;
    if best == 0 || best == 2 * SEARCH || scores[best] < 0.64 {
        return None;
    }
    if [start..middle, middle..end].into_iter().any(|range| {
        let aligned = score(best, range.clone());
        aligned < 0.47
            || (0..scores.len())
                .any(|s| s.abs_diff(best) > 2 && score(s, range.clone()) > aligned + 0.04)
    }) {
        return None;
    }
    let (a, b, c) = (scores[best - 1], scores[best], scores[best + 1]);
    let precise = 0.5 * (c - a) / (2.0 * b - a - c).max(1.0e-8);
    Some(best as f64 - SEARCH as f64 + precise)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crease_geometry::{Kink, hat};

    #[test]
    fn corrects_repeated_kinks_in_body_text_and_preserves_a_gutter() -> anyhow::Result<()> {
        let w = 1600;
        let h = 1260;
        let fold = Fold {
            guides: [0.2, 0.48, 0.9]
                .map(|row| Kink {
                    center: 0.5,
                    radius: 0.04,
                    row,
                    amplitude: 0.008,
                    score: 2.0,
                })
                .to_vec(),
        };
        let draw = |deformed: bool, gutter: bool| {
            let mut pixels = vec![218; w * h];
            for (row, baseline) in (710..940).step_by(20).enumerate() {
                for (i, x) in (634..970).step_by(13).enumerate() {
                    let u = (x + 3) as f64 / (w - 1) as f64;
                    if gutter && (0.46..0.54).contains(&u) {
                        continue;
                    }
                    let shift = if deformed {
                        -4.1 * hat((u - 0.495) / 0.035) + 2.7 * ((u - 0.50) / 0.05).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let end = (baseline as f64 + shift).round() as usize
                        + usize::from((i + row) % 7 == 0) * 2;
                    let height = 9 + (i + 2 * row) % 4;
                    for y in end - height..end {
                        for dx in 0..5 + i % 4 {
                            pixels[y * w + x + dx] = 62;
                        }
                    }
                }
            }
            pixels
        };
        let corrected = measure(w, h, &fold, &draw(true, false))?;
        let height = (h - 1) as f64;
        let y = 0.65;
        let rel = (corrected.offset(0.548, y, &fold) - corrected.offset(0.495, y, &fold)) * height;
        assert!(rel > 4.0, "relative correction {rel:.2} px");
        assert_eq!(corrected.offset(0.5, 0.9, &fold), 0.0);
        assert_eq!(corrected.offset(0.5, 1.0, &fold), 0.0);
        assert_eq!(corrected.offset(0.38, y, &fold), 0.0);
        for pixels in [draw(false, false), draw(true, true)] {
            assert!(measure(w, h, &fold, &pixels)?.is_empty());
        }
        Ok(())
    }
}
