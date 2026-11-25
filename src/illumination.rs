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
    let grid = LightGrid::fit(&envelope, &result.paper, width, height, (window / 3).max(2));
    let target = srgb_to_linear(0.97);
    for (i, &seed) in nearest.iter().enumerate() {
        if !support[i] {
            continue;
        }

        let (x, y) = (i % width, i / width);
        let dx = x.abs_diff(seed % width) as f32;
        let dy = y.abs_diff(seed / width) as f32;
        let distance = (dx * dx + dy * dy).sqrt();

        // Keep the full-resolution estimate on paper and around fine print.
        // In wide gaps use the continuous field, not one seed's color or a
        // return to the uncorrected exposure in the center of the print.
        let blend = (distance / (0.75 * window as f32)).min(1.0);
        let blend = blend * blend * (3.0 - 2.0 * blend);
        let local = envelope[seed];
        let light = if blend > 0.0 {
            let smooth = grid.sample(x, y, width, height);
            std::array::from_fn(|c| local[c] + blend * (smooth[c] - local[c]))
        } else {
            local
        };

        for (c, value) in light.into_iter().enumerate() {
            let gain = (target / value.max(1e-6)).min(8.0);
            result.gain[i][c] = gain;
            result.image[i][c] = linear_to_srgb(linear[i][c] * gain);
        }
    }

    Ok(result)
}

struct LightGrid {
    width: usize,
    height: usize,
    values: Vec<Rgb>,
}

impl LightGrid {
    fn fit(envelope: &[Rgb], paper: &[bool], width: usize, height: usize, step: usize) -> Self {
        let cols = width.div_ceil(step);
        let rows = height.div_ceil(step);
        let mut values = vec![[0.0; 3]; cols * rows];
        let mut samples = vec![0; values.len()];
        let mut coverage = vec![0; values.len()];

        for (i, (&valid, &value)) in paper.iter().zip(envelope).enumerate() {
            let x = ((2 * (i % width) + 1) * cols) / (2 * width);
            let y = ((2 * (i / width) + 1) * rows) / (2 * height);
            let j = y * cols + x;
            coverage[j] += 1;
            if valid {
                samples[j] += 1;
                for (sum, v) in values[j].iter_mut().zip(value) {
                    *sum += v;
                }
            }
        }

        // Ignore isolated pixels in mostly print-covered cells. If all cells
        // are sparse, use the average of the available anchors instead.
        let fixed: Vec<_> = samples
            .iter()
            .zip(coverage)
            .map(|(&n, area)| n > 0 && n * 8 >= area)
            .collect();
        if !fixed.iter().any(|&known| known) {
            let mut mean = [0.0; 3];
            for value in &values {
                for (sum, v) in mean.iter_mut().zip(value) {
                    *sum += v;
                }
            }
            let total = samples.iter().sum::<usize>() as f32;
            values.fill(mean.map(|v| v / total));
        } else {
            for (value, n) in values.iter_mut().zip(samples) {
                if n > 0 {
                    *value = value.map(|v| v / n as f32);
                }
            }
            diffuse_light(&mut values, &fixed, cols, rows);
        }

        Self {
            width: cols,
            height: rows,
            values,
        }
    }

    fn sample(&self, x: usize, y: usize, width: usize, height: usize) -> Rgb {
        let coord = |pos, extent, cells| {
            ((pos as f32 + 0.5) * cells as f32 / extent as f32 - 0.5).clamp(0.0, (cells - 1) as f32)
        };
        let gx = coord(x, width, self.width);
        let gy = coord(y, height, self.height);
        let (x0, y0) = (gx as usize, gy as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let dx = gx - x0 as f32;
        let dy = gy - y0 as f32;
        let top = &self.values[y0 * self.width..];
        let bottom = &self.values[y1 * self.width..];

        std::array::from_fn(|c| {
            let a = top[x0][c] + dx * (top[x1][c] - top[x0][c]);
            let b = bottom[x0][c] + dx * (bottom[x1][c] - bottom[x0][c]);
            a + dy * (b - a)
        })
    }
}

fn diffuse_light(values: &mut [Rgb], fixed: &[bool], cols: usize, rows: usize) {
    let nearest = nearest_seeds(fixed, cols, rows);
    let mut free = [Vec::new(), Vec::new()];
    for (i, &known) in fixed.iter().enumerate() {
        if known {
            continue;
        }

        values[i] = values[nearest[i]];
        let (x, y) = (i % cols, i / cols);
        let mut neighbors = [i; 4];
        let mut count = 0;
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < cols).then_some(i + 1),
            (y > 0).then(|| i - cols),
            (y + 1 < rows).then_some(i + cols),
        ]
        .into_iter()
        .flatten()
        {
            neighbors[count] = j;
            count += 1;
        }
        free[(x + y) % 2].push((i, neighbors, count));
    }

    // Solve the discrete Laplace equation with the measured cells fixed and
    // no flux through the grid edges. The result has no nearest-seed seams
    // or new extrema in the unmeasured region (up to solver tolerance).
    for _ in 0..512 {
        let mut max_change = 0.0f32;
        for &(i, neighbors, count) in free.iter().flatten() {
            let mut mean = [0.0; 3];
            for &j in &neighbors[..count] {
                for (sum, v) in mean.iter_mut().zip(values[j]) {
                    *sum += v;
                }
            }
            for (v, sum) in values[i].iter_mut().zip(mean) {
                let change = 1.85 * (sum / count as f32 - *v);
                *v += change;
                max_change = max_change.max(change.abs());
            }
        }
        if max_change < 2e-5 {
            break;
        }
    }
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

    #[test]
    fn broad_color_print_uses_a_continuous_light_field() -> Result<()> {
        let (width, height) = (640, 720);
        let mut raw = Vec::with_capacity(width * height);
        let mut reference = Vec::with_capacity(width * height);
        let mut print = Vec::with_capacity(width * height);
        let mut crease = Vec::with_capacity(width * height);

        for y in 0..height {
            for x in 0..width {
                let u = x as f32 / width as f32;
                let v = y as f32 / height as f32;
                let offset = v - 0.51 + 0.18 * (u - 0.5);
                let trough = 0.19 * (-0.5 * (offset / 0.006).powi(2)).exp();
                let shadow = if offset > 0.0 {
                    0.20 * (-offset / 0.14).exp()
                } else {
                    0.0
                };
                let light = [0.50 + 0.16 * u, 0.54 + 0.08 * v, 0.62 - 0.10 * u];
                let is_print = (80..560).contains(&x) && (148..562).contains(&y);
                let reflectance = if is_print {
                    if (227..275).contains(&x) && (201..230).contains(&y) {
                        [0.79, 0.06, 0.08]
                    } else {
                        let tone = 0.8 + 0.2 * (9.0 * u - 4.0 * v).sin().powi(2);
                        [0.08, 0.37, 0.65].map(|c| c * tone)
                    }
                } else {
                    [1.0; 3]
                };

                raw.push(std::array::from_fn(|c| {
                    linear_to_srgb(reflectance[c] * light[c] * (1.0 - shadow - trough))
                }));
                reference.push(reflectance.map(|c| linear_to_srgb(c * srgb_to_linear(0.97))));
                print.push(is_print);
                crease.push(!is_print && offset.abs() < 0.012 && (16..624).contains(&x));
            }
        }

        let result = classical(&raw, &vec![true; raw.len()], width, height)?;
        let mean_error = |mask: &[bool]| {
            let (mut sum, mut n) = (0.0, 0);
            for (i, &inside) in mask.iter().enumerate() {
                if inside {
                    for (a, b) in result.image[i].into_iter().zip(reference[i]) {
                        sum += (a - b).abs();
                        n += 1;
                    }
                }
            }
            255.0 * sum / n as f32
        };
        let print_error = mean_error(&print);
        let crease_error = mean_error(&crease);
        assert!(print_error < 6.0, "colored print MAE: {print_error:.2}");
        assert!(crease_error < 6.0, "crease paper MAE: {crease_error:.2}");
        assert!(!result.paper.iter().zip(print).any(|(&a, b)| a && b));

        // Across the interior of the print, the light field must not acquire
        // either the printed red logo edge or a nearest-paper boundary.
        for y in 170..540 {
            for x in 100..540 {
                let i = y * width + x;
                for j in [i + 1, i + width] {
                    for (a, b) in result.gain[i].into_iter().zip(result.gain[j]) {
                        assert!((a / b).ln().abs() < 0.018, "gain jump at {x}, {y}");
                    }
                }
            }
        }

        Ok(())
    }
}
