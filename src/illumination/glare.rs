//! Recover local text contrast where bright paper reflects light into the ink.

use super::{Correction, Rgb, linear_to_srgb, smoothstep, srgb_to_linear};
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

#[derive(Clone, Copy)]
struct Stroke {
    x: usize,
    y: usize,
    height: usize,
    raw_paper: f32,
    ink: f32,
}

pub(super) fn restore(
    result: &mut Correction,
    raw: &[Rgb],
    support: &[bool],
    w: usize,
    h: usize,
) -> anyhow::Result<()> {
    let scale = (1200.0 / w.max(h) as f64).min(1.0);
    let pw = (w as f64 * scale).round() as usize;
    let ph = (h as f64 * scale).round() as usize;
    if pw.min(ph) < 280 {
        return Ok(());
    }

    let sample = |image: &[Rgb]| {
        let mut gray = Vec::with_capacity(pw * ph);
        for y in 0..ph {
            let lo = y * h / ph;
            let hi = (y + 1) * h / ph;
            for x in 0..pw {
                let left = x * w / pw;
                let right = (x + 1) * w / pw;
                let sum: f32 = (lo..hi)
                    .flat_map(|row| &image[row * w + left..row * w + right])
                    .copied()
                    .map(luma)
                    .sum();
                gray.push((255.0 * sum / ((hi - lo) * (right - left)) as f32).round() as u8);
            }
        }
        gray
    };
    let raw = sample(raw);
    let lit = sample(&result.image);
    let strokes = strokes(&raw, &lit, pw, ph)?;
    let (cols, rows) = (pw.div_ceil(12) + 1, ph.div_ceil(31) + 1);
    let nodes: Vec<_> = (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (x, y)))
        .map(|(x, y)| {
            estimate(
                &strokes,
                x * (pw - 1) / (cols - 1),
                y * (ph - 1) / (rows - 1),
                pw,
            )
        })
        .collect();
    if nodes.iter().all(|&v| v == 0.0) {
        return Ok(());
    }

    let strength = |i| {
        let x = (i % w) as f64 * (cols - 1) as f64 / (w - 1) as f64;
        let y = (i / w) as f64 * (rows - 1) as f64 / (h - 1) as f64;
        let taps = crate::raster::Bilinear::at([x, y], cols, rows);
        taps.sample(|j| f64::from(nodes[j])) as f32
    };
    for (i, rgb) in result.image.iter_mut().enumerate() {
        if !support[i] {
            continue;
        }
        let amount = strength(i);
        if amount <= 0.0 {
            continue;
        }
        let linear = rgb.map(srgb_to_linear);
        let value = luma(linear);
        if value <= 1.0e-8 {
            continue;
        }
        // Keep the paper and highlights in place. Apply a common multiplier
        // in linear RGB to preserve the color of the original strokes.
        let paper = srgb_to_linear(0.95);
        let amount = amount * smoothstep((0.91 - value / paper) / 0.38);
        let darker = ((value - amount * paper) / (1.0 - amount)).max(0.52 * value);
        let scale = darker / value;
        *rgb = linear.map(|channel| linear_to_srgb(channel * scale));
        if let Some(gain) = &mut result.gain {
            gain[i] = gain[i].map(|channel| channel * scale);
        }
    }

    restore_ink_detail(result, support, w, h, strength)
}

fn restore_ink_detail(
    result: &mut Correction,
    support: &[bool],
    w: usize,
    h: usize,
    strength: impl Fn(usize) -> f32,
) -> anyhow::Result<()> {
    let lightness: Vec<_> = result.image.iter().copied().map(luma).collect();
    let input = Mat::new_rows_cols_with_data(h as i32, w as i32, &lightness)?;
    let scale = w.max(h) as f64 / 2400.0;
    let mut fine = Mat::default();
    let mut surround = Mat::default();
    imgproc::gaussian_blur_def(&input, &mut fine, Size::default(), 1.25 * scale)?;
    imgproc::gaussian_blur_def(&input, &mut surround, Size::default(), 3.7 * scale)?;
    let fine = fine.data_typed::<f32>()?;
    let surround = surround.data_typed::<f32>()?;
    let pad = (10.0 * scale).ceil() as usize;
    for (i, rgb) in result.image.iter_mut().enumerate() {
        let x = i % w;
        let y = i / w;
        if x < pad || x + pad >= w || y < pad || y + pad >= h || !support[i] {
            continue;
        }
        let original = lightness[i];
        let adjustment = ink_detail(original, fine[i], surround[i], strength(i));
        if adjustment <= 0.0
            || [i - pad, i + pad, i - pad * w, i + pad * w]
                .iter()
                .any(|&j| !support[j])
        {
            continue;
        }

        // Darken the resolved stroke core. Leave paper and the light side
        // of the edge as-is so the correction adds no bright outline.
        let gain = srgb_to_linear(original - adjustment) / srgb_to_linear(original);
        *rgb = rgb.map(|channel| linear_to_srgb(srgb_to_linear(channel) * gain));
        if let Some(recorded) = &mut result.gain {
            recorded[i] = recorded[i].map(|channel| channel * gain);
        }
    }
    Ok(())
}

fn ink_detail(value: f32, fine: f32, surround: f32, glare: f32) -> f32 {
    let ink = smoothstep((surround - value - 0.020) / 0.095);
    let glare = smoothstep((glare - 0.012) / 0.085);
    let detail = 1.10 * (fine - value - 0.008).max(0.0);
    ink * glare * detail.min(0.092).min(0.28 * value)
}

fn strokes(raw: &[u8], lit: &[u8], w: usize, h: usize) -> anyhow::Result<Vec<Stroke>> {
    let image = Mat::new_rows_cols_with_data(h as i32, w as i32, lit)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &image,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        19,
        10.0,
    )?;
    let (mut labels, mut stats, mut centroids) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centroids)?;
    let labels = labels.data_typed::<i32>()?;
    let scale = w.max(h) as f32 / 1200.0;
    let mut strokes = Vec::new();
    for (id, s) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let (x, y, width, height, area) = (
            s[0] as usize,
            s[1] as usize,
            s[2] as usize,
            s[3] as usize,
            s[4],
        );
        let (ww, hh) = (width as f32, height as f32);
        if !(5.0 * scale..=15.0 * scale).contains(&hh)
            || ww < 2.0 * scale
            || ww > 1.4 * hh
            || !(0.17 * ww * hh..0.90 * ww * hh).contains(&(area as f32))
            || x < 3
            || y < 5
            || x + width + 3 >= w
            || y + height + 5 >= h
        {
            continue;
        }

        let foreground: Vec<_> = (y..y + height)
            .flat_map(|r| r * w + x..r * w + x + width)
            .filter(|&i| labels[i] == id as i32)
            .map(|i| lit[i])
            .collect();
        let region = |image: &[u8]| {
            (y - 5..y + height + 5)
                .flat_map(|r| r * w + x - 3..r * w + x + width + 3)
                .map(|i| image[i])
                .collect()
        };
        let paper = quantile(region(lit), 85);
        let ink = quantile(foreground, 25);
        if paper > 0.83 && ink < 0.88 * paper {
            strokes.push(Stroke {
                x: x + width / 2,
                y: y + height / 2,
                height,
                raw_paper: quantile(region(raw), 85),
                ink: srgb_to_linear(ink) / srgb_to_linear(paper),
            });
        }
    }
    strokes.sort_unstable_by_key(|s| s.y);
    Ok(strokes)
}

fn estimate(strokes: &[Stroke], x: usize, y: usize, w: usize) -> f32 {
    let xmin = (w as f32 * 0.061).round() as usize;
    let dx = (w as f32 * 0.011).round() as usize;
    if x < xmin + dx || x + xmin + dx >= w {
        return 0.0;
    }
    let first = strokes.partition_point(|g| g.y < y.saturating_sub(30));
    let last = strokes.partition_point(|g| g.y <= y + 30);
    let window = &strokes[first..last];
    let local: Vec<_> = window.iter().filter(|g| g.x.abs_diff(x) <= dx).collect();
    let Some((raw, ink, height)) = stats(&local) else {
        return 0.0;
    };
    if raw < 0.57 || ink < 0.28 {
        return 0.0;
    }
    let measure = |reference_x| {
        let reference: Vec<_> = window
            .iter()
            .filter(|g| {
                g.x.abs_diff(reference_x) <= dx
                    && g.height.abs_diff(height) <= 3
                    && local.iter().any(|other| other.y.abs_diff(g.y) <= 3)
            })
            .collect();
        stats(&reference)
    };
    let Some((left_raw, left_ink, _)) = measure(x - xmin) else {
        return 0.0;
    };
    let Some((right_raw, right_ink, _)) = measure(x + xmin) else {
        return 0.0;
    };
    let reference = left_ink.max(right_ink);
    if raw < 1.32 * left_raw.max(right_raw) || ink - reference < 0.075 {
        return 0.0;
    }

    (0.78 * (ink - reference) / (1.0 - reference)).clamp(0.0, 0.24)
}

fn stats(strokes: &[&Stroke]) -> Option<(f32, f32, usize)> {
    if strokes.len() < 5 || strokes.last()?.y - strokes.first()?.y < 21 {
        return None;
    }
    let mut raw: Vec<_> = strokes.iter().map(|g| g.raw_paper).collect();
    let mut ink: Vec<_> = strokes.iter().map(|g| g.ink).collect();
    let mut heights: Vec<_> = strokes.iter().map(|g| g.height).collect();
    raw.sort_unstable_by(f32::total_cmp);
    ink.sort_unstable_by(f32::total_cmp);
    heights.sort_unstable();
    let middle = strokes.len() / 2;
    Some((raw[middle], ink[middle], heights[middle]))
}

fn quantile(mut data: Vec<u8>, percent: usize) -> f32 {
    let index = (data.len() - 1) * percent / 100;
    f32::from(*data.select_nth_unstable(index).1) / 255.0
}

fn luma([r, g, b]: Rgb) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detail_darkens_only_resolved_ink_in_supported_glare() {
        assert!(ink_detail(0.55, 0.65, 0.86, 0.14) > 0.07);
        assert_eq!(ink_detail(0.55, 0.65, 0.86, 0.0), 0.0);
        assert_eq!(ink_detail(0.92, 0.92, 0.93, 0.16), 0.0);
        assert_eq!(ink_detail(0.61, 0.60, 0.82, 0.16), 0.0);
    }

    #[test]
    fn glare_needs_brighter_paper_and_weaker_ink_than_both_flanks() {
        let w = 1200;
        let x = 580;
        let y = 825;
        let pattern = |raw_paper, ink| {
            let mut glyphs = Vec::new();
            for dy in [803, 810, 816, 823, 838, 845] {
                for (col, raw, value) in [
                    (x - 73, 0.45, 0.21),
                    (x, raw_paper, ink),
                    (x + 73, 0.36, 0.19),
                ] {
                    glyphs.push(Stroke {
                        x: col,
                        y: dy,
                        height: 9,
                        raw_paper: raw,
                        ink: value,
                    });
                }
            }
            glyphs
        };
        assert!(estimate(&pattern(0.78, 0.49), x, y, w) > 0.18);
        assert_eq!(estimate(&pattern(0.51, 0.49), x, y, w), 0.0);
        assert_eq!(estimate(&pattern(0.78, 0.24), x, y, w), 0.0);
        let mut one_sided = pattern(0.78, 0.49);
        one_sided.retain(|g| g.x <= x);
        assert_eq!(estimate(&one_sided, x, y, w), 0.0);
    }
}
