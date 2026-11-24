use anyhow::{Result, ensure};
use opencv::{
    core::{self, Mat, Point, Size, Vec3f},
    imgproc,
    prelude::*,
};

use crate::raster::Rgb;

pub struct Correction {
    pub image: Vec<Rgb>,
    pub gain: Vec<Rgb>,
    pub paper: Vec<bool>,
}

pub fn classical(raw: &[Rgb], support: &[bool], width: usize, height: usize) -> Result<Correction> {
    ensure!(
        width.min(height) >= 5,
        "classical correction requires at least 5 × 5 pixels"
    );

    let pixels = width * height;
    let mut result = Correction {
        image: raw.to_vec(),
        gain: vec![[1.0; 3]; pixels],
        paper: vec![false; pixels],
    };
    let count = support.iter().filter(|&&v| v).count();
    let minimum_seeds = 16.max(count / 100);
    if count < minimum_seeds {
        return Ok(result);
    }

    let short_edge = width.min(height);
    let window = envelope_window(short_edge, 0.018);
    let fine_window = envelope_window(short_edge, 0.009);
    let linear: Vec<_> = raw.iter().map(|rgb| rgb.map(srgb_to_linear)).collect();
    let envelope = estimate_envelope(&linear, support, width, height, window, fine_window)?;

    let eligible: Vec<_> = support
        .iter()
        .enumerate()
        .filter_map(|(i, &inside)| (inside && envelope[i].iter().all(|&v| v >= 0.025)).then_some(i))
        .collect();
    if eligible.len() < minimum_seeds {
        return Ok(result);
    }

    let chroma: Vec<_> = eligible.iter().map(|&i| log_chroma(envelope[i])).collect();
    let center: Rgb = std::array::from_fn(|c| median(chroma.iter().map(|rgb| rgb[c]).collect()));
    for (&i, chroma) in eligible.iter().zip(chroma) {
        let typical_color = (0..3).all(|c| (chroma[c] - center[c]).abs() <= 0.45);
        let bright = (0..3).all(|c| linear[i][c] / envelope[i][c].max(0.003) >= 0.8);
        result.paper[i] = typical_color && bright;
    }

    if result.paper.iter().filter(|&&v| v).count() < minimum_seeds {
        return Ok(result);
    }

    let nearest = nearest_seeds(&result.paper, width, height);
    let target = srgb_to_linear(0.97);
    for (i, &seed) in nearest.iter().enumerate() {
        if !support[i] {
            continue;
        }

        let dx = (i % width).abs_diff(seed % width) as f64;
        let dy = (i / width).abs_diff(seed / width) as f64;
        let radius = window as f64;
        let confidence =
            ((4.0 * radius - (dx * dx + dy * dy).sqrt()) / (2.0 * radius)).clamp(0.0, 1.0) as f32;
        if confidence == 0.0 {
            continue;
        }

        for (c, &value) in envelope[seed].iter().enumerate() {
            let gain = 1.0 + ((target / value.max(1e-6)).min(8.0) - 1.0) * confidence;
            result.gain[i][c] = gain;
            result.image[i][c] = linear_to_srgb(linear[i][c] * gain);
        }
    }

    Ok(result)
}

fn envelope_window(short_edge: usize, fraction: f64) -> usize {
    ((fraction * short_edge as f64).round_ties_even() as usize).max(7) | 1
}

fn estimate_envelope(
    linear: &[Rgb],
    support: &[bool],
    width: usize,
    height: usize,
    window: usize,
    fine_window: usize,
) -> Result<Vec<Rgb>> {
    // Out-of-bounds white fill must not participate in morphological closing.
    let filled: Vec<_> = if support.iter().all(|&v| v) {
        linear.iter().copied().map(Vec3f::from).collect()
    } else {
        nearest_seeds(support, width, height)
            .iter()
            .map(|&i| Vec3f::from(linear[i]))
            .collect()
    };

    let mat = Mat::new_rows_cols_with_data(height as i32, width as i32, &filled)?;
    let mut envelope = close_envelope(&mat, window)?;
    if fine_window >= window {
        return Ok(envelope);
    }

    // A broad window removes print reliably but bridges narrow shadow troughs.
    // Recover a finer estimate only on a contiguous area that already looks
    // like exposed paper and differs from the coarse estimate mainly in luma.
    let fine = close_envelope(&mat, fine_window)?;
    let candidates: Vec<u8> = envelope
        .iter()
        .zip(&fine)
        .zip(linear.iter().zip(support))
        .map(|((coarse, fine), (pixel, &inside))| {
            if !inside {
                return 0;
            }

            let ratio: Rgb = std::array::from_fn(|c| fine[c] / coarse[c].max(0.003));
            let min = ratio.into_iter().fold(f32::INFINITY, f32::min);
            let max = ratio.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let paper = (0..3).all(|c| pixel[c] / fine[c].max(0.003) > 0.88);
            let moderate_shadow = min > 0.62 && ratio.iter().sum::<f32>() / 3.0 < 0.97;
            let little_color_change = max - min < 0.10;

            u8::from(paper && moderate_shadow && little_color_change)
        })
        .collect();

    let mask = Mat::new_rows_cols_with_data(height as i32, width as i32, &candidates)?;
    let neighborhood =
        imgproc::get_structuring_element_def(imgproc::MORPH_ELLIPSE, Size::new(3, 3))?;
    let mut connected = Mat::default();
    imgproc::morphology_ex_def(&mask, &mut connected, imgproc::MORPH_OPEN, &neighborhood)?;

    for ((coarse, fine), &accepted) in envelope
        .iter_mut()
        .zip(fine)
        .zip(connected.data_typed::<u8>()?)
    {
        if accepted != 0 {
            *coarse = fine;
        }
    }

    Ok(envelope)
}

fn close_envelope(mat: &impl core::ToInputArray, window: usize) -> Result<Vec<Rgb>> {
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_ELLIPSE,
        Size::new(window as i32, window as i32),
    )?;
    let mut closed = Mat::default();
    imgproc::morphology_ex(
        mat,
        &mut closed,
        imgproc::MORPH_CLOSE,
        &kernel,
        Point::new(-1, -1),
        1,
        core::BORDER_CONSTANT,
        imgproc::morphology_default_border_value()?,
    )?;

    let mut filtered = Mat::default();
    imgproc::median_blur(&closed, &mut filtered, 5)?;
    Ok(filtered
        .data_typed::<Vec3f>()?
        .iter()
        .map(|v| v.0)
        .collect())
}

/// Exact squared Euclidean feature transform. On a tie use the first seed
/// in column-major order, matching SciPy's axis traversal in the reference.
fn nearest_seeds(mask: &[bool], width: usize, height: usize) -> Vec<usize> {
    let absent = usize::MAX;
    let mut columns = vec![absent; mask.len()];
    let mut previous = vec![absent; width];

    for y in 0..height {
        for (x, prior) in previous.iter_mut().enumerate() {
            let i = y * width + x;
            if mask[i] {
                *prior = i;
            }
            columns[i] = *prior;
        }
    }

    previous.fill(absent);
    for y in (0..height).rev() {
        for (x, prior) in previous.iter_mut().enumerate() {
            let i = y * width + x;
            if mask[i] {
                *prior = i;
            }

            let above = columns[i];
            let below = *prior;
            if below != absent && (above == absent || below - i < i - above) {
                columns[i] = below;
            }
        }
    }

    // Each column contributes one distance parabola to a row. Keep the
    // lower envelope and the first integer x where each new parabola wins.
    let mut hull: Vec<(usize, i64)> = Vec::with_capacity(width);
    for (y, row) in columns.chunks_exact_mut(width).enumerate() {
        hull.clear();
        let offset = |seed: usize, x: usize| {
            let dy = y.abs_diff(seed / width) as i64;
            let x = x as i64;
            dy * dy + x * x
        };

        for x in 0..width {
            if row[x] == absent {
                continue;
            }

            let mut first = i64::MIN;
            while let Some(&(p, start)) = hull.last() {
                let numerator = offset(row[x], x) - offset(row[p], p);
                first = numerator.div_euclid(2 * (x - p) as i64) + 1;
                if first > start {
                    break;
                }
                hull.pop();
            }

            if hull.is_empty() {
                first = i64::MIN;
            }
            hull.push((x, first));
        }

        let seeds: Vec<_> = hull.iter().map(|&(x, _)| row[x]).collect();
        let mut active = 0;
        for (x, value) in row.iter_mut().enumerate() {
            while hull
                .get(active + 1)
                .is_some_and(|&(_, start)| start <= x as i64)
            {
                active += 1;
            }
            *value = seeds[active];
        }
    }

    columns
}

pub fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    let value = value.min(1.0);
    if value <= 0.0031308 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn log_chroma(values: Rgb) -> Rgb {
    let logs = values.map(|v| v.max(0.003).ln());
    let mean = logs.iter().sum::<f32>() / 3.0;
    logs.map(|v| v - mean)
}

fn median(mut values: Vec<f32>) -> f32 {
    let middle = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lower, middle, _) = values.select_nth_unstable_by(middle, f32::total_cmp);
    if even {
        (lower.iter().copied().max_by(f32::total_cmp).unwrap() + *middle) / 2.0
    } else {
        *middle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_transform_matches_brute_force_with_reference_ties() {
        for bits in 1..(1 << 9) {
            let mask: Vec<_> = (0..9).map(|i| bits & (1 << i) != 0).collect();
            let got = nearest_seeds(&mask, 3, 3);
            for (i, &nearest) in got.iter().enumerate() {
                let expected = (0usize..9).filter(|&j| mask[j]).min_by_key(|&j| {
                    let dx = (i % 3).abs_diff(j % 3);
                    let dy = (i / 3).abs_diff(j / 3);
                    (dx * dx + dy * dy, j % 3, j / 3)
                });
                assert_eq!(Some(nearest), expected);
            }
        }
    }

    #[test]
    fn classical_uses_rgb_gains_and_preserves_unavailable_pixels() -> Result<()> {
        let mut raw = vec![[0.50, 0.45, 0.60]; 100];
        let mut support = vec![true; 100];
        raw[42] = [0.18, 0.2, 0.3];
        raw[0] = [1.0; 3];
        support[0] = false;

        let result = classical(&raw, &support, 10, 10)?;
        assert_eq!(result.image[0], raw[0]);
        assert_eq!(result.gain[0], [1.0; 3]);
        assert_ne!(result.gain[42][0], result.gain[42][1]);
        assert!(result.image[42].iter().all(|&v| v < 0.97));
        assert!(result.image[99].iter().all(|&v| (v - 0.97).abs() < 1e-6));
        assert!(!result.paper[42]);
        Ok(())
    }

    #[test]
    fn narrow_crease_does_not_turn_dark_print_into_paper() -> Result<()> {
        let (width, height) = (936, 160);
        let mut raw = vec![[0.0; 3]; width * height];

        // Use explicit envelope sizes below so the fixture can stay short.
        for y in 0..height {
            for x in 0..width {
                let dx = (x as f32 - 470.0 - 0.30 * y as f32) / 6.0;
                let light = 0.60 + 0.10 * y as f32 / height as f32 - 0.18 * (-0.5 * dx * dx).exp();
                let print = if (40..75).contains(&y) && (490..494).contains(&x) {
                    [0.12, 0.20, 0.30]
                } else {
                    [1.0; 3]
                };

                raw[y * width + x] = print.map(|value| value * light);
            }
        }

        let support = vec![true; raw.len()];
        let coarse = estimate_envelope(&raw, &support, width, height, 17, 17)?;
        let refined = estimate_envelope(&raw, &support, width, height, 17, 9)?;
        let center = 125 * width + 508;
        let ink = 55 * width + 492;
        let clean = 125 * width + 590;

        let error = |estimate: Rgb| (estimate[0] - raw[center][0]).abs();
        assert!(error(refined[center]) < 0.5 * error(coarse[center]));
        assert_eq!(refined[ink], coarse[ink]);
        assert_eq!(refined[clean], coarse[clean]);

        Ok(())
    }
}
