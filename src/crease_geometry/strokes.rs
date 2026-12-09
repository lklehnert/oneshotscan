//! Estimate residual horizontal compression from the spacing of ink edges.

use super::{Fold, text::agreement};
use opencv::{
    core::{BORDER_CONSTANT, Mat, Point, Size},
    imgproc,
    prelude::*,
};

const STRIPS: usize = 25;
const MIDDLE: usize = STRIPS / 2;
const X_STEP: f64 = 0.008;
const ROW_STEP: usize = 20;
const LAGS: usize = 9;

pub(super) struct StrokeWarp {
    rows: Vec<[f64; STRIPS]>,
    height: usize,
}

impl StrokeWarp {
    pub(super) fn is_empty(&self) -> bool {
        self.rows.iter().flatten().all(|&x| x == 0.0)
    }

    pub(super) fn offset(&self, u: f64, v: f64, fold: &Fold) -> f64 {
        let column = MIDDLE as f64 + (u - fold.shape(v).0) / X_STEP;
        if v <= 0.0 || v >= 1.0 || !(0.0..(STRIPS - 1) as f64).contains(&column) {
            return 0.0;
        }
        let row = v * (self.height - 1) as f64 / ROW_STEP as f64;
        let (i, j) = (row as usize, column as usize);
        let (dy, dx) = (row - i as f64, column - j as f64);
        let at = |r: usize| (1.0 - dx) * self.rows[r][j] + dx * self.rows[r][j + 1];
        (1.0 - dy) * at(i) + dy * at(i + 1)
    }
}

pub(super) fn measure(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
) -> anyhow::Result<StrokeWarp> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, pixels)?;
    // Measure contrast down each column, so the step in paper brightness
    // across the fold contributes little to the horizontal derivative.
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
    let ink_values: Vec<_> = ink
        .data_typed::<u8>()?
        .iter()
        .map(|&v| ((f32::from(v) - 5.0) / 48.0).clamp(0.0, 1.0))
        .collect();
    let ink = Mat::new_rows_cols_with_data(h as i32, w as i32, &ink_values)?;
    let mut smooth = Mat::default();
    imgproc::gaussian_blur_def(&ink, &mut smooth, Size::new(3, 3), 0.55)?;
    let smooth = smooth.data_typed::<f32>()?;
    let gradient: Vec<_> = smooth
        .chunks_exact(w)
        .flat_map(|row| row.windows(2).map(|p| p[1] - p[0]).chain([0.0]))
        .collect();
    let half_height = 51;
    let mut rows = vec![[0.0; STRIPS]; (h - 1).div_ceil(ROW_STEP) + 1];
    let mut weights = vec![0.0; rows.len()];
    for y in (0..h).step_by(ROW_STEP) {
        if y < half_height || y + half_height >= h {
            continue;
        }
        let center = fold.shape(y as f64 / (h - 1) as f64).0;
        if !(0.13..=0.87).contains(&center) {
            continue;
        }
        let span = |u: f64, r: f64| {
            let start = ((u - r) * (w - 1) as f64).round() as usize;
            let end = ((u + r) * (w - 1) as f64).round() as usize;
            start..end
        };
        let band = &gradient[(y - half_height) * w..(y + half_height + 1) * w];
        let left = span(center - 0.067, 0.018);
        let right = span(center + 0.054, 0.016);
        if left.len().min(right.len()) <= LAGS {
            continue;
        }
        let (a, b) = (y - half_height, y + half_height + 1);
        let profile = |strip: std::ops::Range<usize>| {
            (a..b)
                .map(|y| {
                    let line = &smooth[y * w..(y + 1) * w];
                    line[strip.clone()]
                        .iter()
                        .map(|&v| f64::from(v))
                        .sum::<f64>()
                        / strip.len() as f64
                })
                .collect::<Vec<_>>()
        };
        let lp = profile(left.clone());
        let rp = profile(right.clone());
        let Some((l0, l1)) = text_span(&lp) else {
            continue;
        };
        let Some((r0, r1)) = text_span(&rp) else {
            continue;
        };
        if agreement(&lp, &rp) < 0.44 {
            continue;
        }
        let patterns = |strip: std::ops::Range<usize>| {
            std::array::from_fn::<_, 2, _>(|half| {
                stats(
                    band.chunks_exact(w)
                        .enumerate()
                        .filter(|(i, _)| (a + i) / 16 % 2 == half)
                        .map(|(_, row)| &row[strip.clone()]),
                )
            })
        };
        let left = patterns(left);
        let right = patterns(right);
        if !(0..2).all(|k| {
            left[k].energy.min(right[k].energy) > 0.001
                && squared_error(&left[k].lags[1..6], &right[k].lags[1..6]) < 0.33
        }) {
            continue;
        }
        let reference: [_; 2] = std::array::from_fn(|half| {
            std::array::from_fn(|lag| (left[half].lags[lag] + right[half].lags[lag]) * 0.5)
        });
        let mut scales = [1.0; STRIPS];
        for (j, scale) in scales.iter_mut().enumerate().skip(6).take(12) {
            let u = center + (j as f64 - MIDDLE as f64) * X_STEP;
            let strip = span(u, 0.008);
            if strip.len() <= LAGS {
                continue;
            }
            let sample = patterns(strip);
            if (0..2).any(|k| sample[k].energy < 0.25 * left[k].energy.min(right[k].energy)) {
                continue;
            }
            if let (Some(a), Some(b)) = (
                compression(&sample[0].lags, &reference[0]),
                compression(&sample[1].lags, &reference[1]),
            ) {
                if (a - b).abs() <= 0.095 {
                    *scale = (a + b) * 0.5;
                }
            }
        }
        let displacement = integrate(scales);
        // Use the range covered by matching lines, including where a
        // paragraph ends before the next analysis window can see four rows.
        let first = a + l0.max(r0);
        let last = a + l1.min(r1);
        let lo = first.saturating_sub(ROW_STEP) / ROW_STEP;
        let hi = ((last + ROW_STEP) / ROW_STEP).min(rows.len() - 1);
        for i in lo..=hi {
            let py = i * ROW_STEP;
            let outside = first.saturating_sub(py).max(py.saturating_sub(last));
            let fade = (1.0 - outside as f64 / ROW_STEP as f64).max(0.0);
            let weight = fade * (1.0 - py.abs_diff(y) as f64 / 68.0).max(0.0);
            weights[i] += weight;
            for (dst, src) in rows[i].iter_mut().zip(displacement) {
                *dst += weight * src;
            }
        }
    }

    for (row, weight) in rows.iter_mut().zip(weights) {
        for value in row {
            *value /= weight.max(1.0);
        }
    }
    Ok(StrokeWarp {
        rows: preserve_stem_directions(&rows, w),
        height: h,
    })
}

fn preserve_stem_directions(rows: &[[f64; STRIPS]], width: usize) -> Vec<[f64; STRIPS]> {
    let mut field = vec![[0.0; STRIPS]; rows.len()];
    let supported = |row: &[f64; STRIPS]| row.iter().any(|shift| shift.abs() > 0.00025);
    let mut first = 0;
    for run in rows.chunk_by(|a, b| supported(a) == supported(b)) {
        let end = first + run.len();
        if run.len() >= 3 && supported(&run[0]) {
            // Use one horizontal correction through the supported paragraph.
            // Rapid changes between rows would tilt otherwise vertical stems.
            let common: [_; STRIPS] = std::array::from_fn(|j| {
                run.iter().map(|row| row[j]).sum::<f64>() / run.len() as f64
            });
            let amplitude = common.iter().map(|x| x.abs()).fold(0.0, f64::max);
            let fade = (amplitude * (width - 1) as f64 / (0.075 * ROW_STEP as f64)).max(2.0);
            let pad = fade.ceil() as usize;
            let lo = first.saturating_sub(pad).max(1);
            let hi = (end + pad).min(rows.len() - 1);
            for (i, row) in field.iter_mut().enumerate().take(hi).skip(lo) {
                let outside = first.saturating_sub(i).max(i.saturating_sub(end - 1));
                let weight = (1.0 - outside as f64 / fade).max(0.0);
                for (out, shift) in row.iter_mut().zip(common) {
                    *out += weight * shift;
                }
            }
        }
        first = end;
    }
    field
}

fn text_span(profile: &[f64]) -> Option<(usize, usize)> {
    let mean = profile.iter().sum::<f64>() / profile.len() as f64;
    let mut peaks = Vec::new();
    for i in 5..profile.len() - 5 {
        if peaks.last().is_none_or(|&j| i >= j + 10)
            && profile[i] >= mean + 0.035
            && profile[i] >= profile[i - 5..i].iter().copied().fold(0.0, f64::max)
            && profile[i] > profile[i + 1..=i + 5].iter().copied().fold(0.0, f64::max)
        {
            peaks.push(i);
        }
    }
    (peaks.windows(2).filter(|p| p[1] - p[0] <= 29).count() >= 3)
        .then(|| (peaks[0], peaks[peaks.len() - 1]))
}

struct Pattern {
    lags: [f64; LAGS],
    energy: f64,
}

fn stats<'a>(rows: impl Iterator<Item = &'a [f32]>) -> Pattern {
    let mut sums = [0.0; LAGS];
    let mut counts = [0; LAGS];
    for row in rows {
        for (d, (sum, n)) in sums.iter_mut().zip(&mut counts).enumerate() {
            *sum += f64::from(row.iter().zip(&row[d..]).map(|(x, y)| x * y).sum::<f32>());
            *n += row.len() - d;
        }
    }
    let energy = sums[0] / (counts[0].max(1) as f64);
    let lags = std::array::from_fn(|i| sums[i] / (counts[i].max(1) as f64) / energy.max(1.0e-8));
    Pattern { lags, energy }
}

fn squared_error(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum()
}

fn compression(sample: &[f64; LAGS], reference: &[f64; LAGS]) -> Option<f64> {
    let loss = |ratio: f64| {
        let expected: [_; 5] = std::array::from_fn(|i| {
            let p = (i + 1) as f64 / ratio;
            let j = p as usize;
            reference[j] + (p - j as f64) * (reference[j + 1] - reference[j])
        });
        squared_error(&sample[1..6], &expected)
    };
    let unchanged = loss(1.0);
    // Search scales above one as well, so broader strokes cannot vote for
    // a local minimum on the compression side of the correlation curve.
    let (ratio, error) = (35..=56)
        .map(|i| f64::from(i) * 0.02)
        .map(|ratio| (ratio, loss(ratio)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    (ratio <= 0.91 && error < 0.10 && unchanged - error > 0.092).then_some(ratio)
}

fn integrate(scales: [f64; STRIPS]) -> [f64; STRIPS] {
    let mut extra = [0.0; STRIPS - 1];
    let adjacent = |j: usize| {
        let [a, b, c] = [scales[j - 1], scales[j], scales[j + 1]];
        if b < 1.0 && a.min(c) < 1.0 {
            (0.18 * a + 0.64 * b + 0.18 * c).recip() - 1.0
        } else {
            0.0
        }
    };
    for (i, growth) in extra.iter_mut().enumerate() {
        let left = if i == 0 { 0.0 } else { adjacent(i) };
        let right = if i + 1 == STRIPS - 1 {
            0.0
        } else {
            adjacent(i + 1)
        };
        *growth = (left + right) * 0.5;
    }

    let mut result = [0.0; STRIPS];
    for start in [0, MIDDLE] {
        let measurements = &extra[start..start + MIDDLE];
        let balance = measurements.iter().sum::<f64>() / 5.0;
        // The measured compression lives in the current scan. Integrate
        // its reciprocal in that coordinate system, then invert the map
        // to locate the compressed strokes from the new output pixels.
        let mut forward = [0.0; MIDDLE + 1];
        for (i, &growth) in measurements.iter().enumerate() {
            let shoulder = if start == 0 { i < 5 } else { i >= MIDDLE - 5 };
            forward[i + 1] = forward[i] + 1.0 + growth - if shoulder { balance } else { 0.0 };
        }
        for (i, out) in result[start + 1..start + MIDDLE].iter_mut().enumerate() {
            let target = (i + 1) as f64;
            let j = forward.partition_point(|&x| x <= target) - 1;
            let source = j as f64 + (target - forward[j]) / (forward[j + 1] - forward[j]);
            *out = (source - target) * X_STEP;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinguishes_compressed_stroke_spacing_from_wider_strokes() {
        let sample = |scale: f64| {
            std::array::from_fn(|i| {
                let x = i as f64 / scale;
                (x * 1.27).cos() * (-x * x / 25.0).exp()
            })
        };
        let reference = sample(1.0);
        let measured = compression(&sample(0.79), &reference).expect("compressed profile");
        assert!((0.72..0.86).contains(&measured));
        assert_eq!(compression(&reference, &reference), None);
        assert_eq!(compression(&sample(1.10), &reference), None);
    }

    #[test]
    fn expands_adjacent_strips_without_shearing_through_a_paragraph() {
        let mut scales = [1.0; STRIPS];
        scales[MIDDLE + 2..MIDDLE + 5].fill(0.78);
        let displacement = integrate(scales);
        assert!(displacement[MIDDLE + 4] - displacement[MIDDLE + 2] < -0.0025);
        assert_eq!(displacement[0], 0.0);
        assert_eq!(displacement[MIDDLE], 0.0);
        assert_eq!(displacement[STRIPS - 1], 0.0);

        let mut rows = vec![[0.0; STRIPS]; 24];
        rows[9] = displacement;
        rows[10] = displacement.map(|x| 0.8 * x);
        rows[11] = displacement.map(|x| 1.2 * x);
        let warp = preserve_stem_directions(&rows, 1600);
        assert_eq!(warp[9], warp[10]);
        assert_eq!(warp[10], warp[11]);
        assert_eq!(warp[0], [0.0; STRIPS]);
        assert_eq!(warp[23], [0.0; STRIPS]);
    }
}
