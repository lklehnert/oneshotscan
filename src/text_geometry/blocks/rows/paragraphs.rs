//! Align runs of neighboring text lines across a bend or a crease.

pub(crate) mod spacing;

use super::{Baseline, row_profiles};
use crate::{crease_geometry, geometry::Grid, print_panel, text_geometry::detect_baselines};
use anyhow::Result;
use opencv::core::Mat;

const ROWS: usize = 6;
const OVERLAP: usize = 3;

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> Result<Option<Grid>> {
    let traces = find_traces(grid, source, width, height)?;
    if traces.is_empty() {
        return Ok(None);
    }
    Ok(print_panel::compose(grid, |u, v| {
        [0.0, displacement(&traces, u, v)]
    }))
}

pub(crate) fn refine_near_folds(
    grid: &mut Grid,
    source: &Mat,
    width: usize,
    height: usize,
    limit: impl Fn(f64, f64, f64) -> f64,
) -> Result<bool> {
    let traces = find_traces(grid, source, width, height)?;
    if traces.is_empty() {
        return Ok(false);
    }
    Ok(crease_geometry::apply_local_warp(grid, |u, v| {
        [0.0, limit(u, v, displacement(&traces, u, v))]
    }))
}

fn find_traces(grid: &Grid, source: &Mat, width: usize, height: usize) -> Result<Vec<Paragraph>> {
    let scale = 1800.0 / width.max(height) as f64;
    let (w, h) = (
        (width as f64 * scale).round() as usize,
        (height as f64 * scale).round() as usize,
    );
    if w.min(h) < 380 {
        return Ok(Vec::new());
    }
    let gray = crease_geometry::preview(grid, source, w, h, 0)?;
    let seeds = detect_baselines(&gray, w, h, true)?;
    measure(&gray, w, h, &seeds)
}

struct Paragraph {
    x: f64,
    step: f64,
    center: f64,
    radius: f64,
    offsets: Vec<f64>,
    confidence: f64,
}

fn displacement(traces: &[Paragraph], u: f64, v: f64) -> f64 {
    let smooth = |d: f64| {
        let t = (1.0 - d).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let (mut value, mut total, mut strongest): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for p in traces {
        let y = (v - p.center).abs();
        if y >= p.radius {
            continue;
        }
        let t = (u - p.x) / p.step;
        let end = (p.offsets.len() - 1) as f64;
        let at = t.clamp(0.0, end);
        let i = (at as usize).min(p.offsets.len() - 2);
        let delta = p.offsets[i] + (at - i as f64) * (p.offsets[i + 1] - p.offsets[i]);
        let weight = smooth((t - at).abs() / 2.6) * smooth((y / p.radius - 0.70).max(0.0) / 0.30);
        value += weight * p.confidence * delta;
        total += weight * p.confidence;
        strongest = strongest.max(weight);
    }
    let edge = (u.min(1.0 - u) / 0.030).min(1.0) * (v.min(1.0 - v) / 0.030).min(1.0);
    edge * strongest * value / total.max(1.0e-8)
}

fn measure(gray: &[u8], w: usize, h: usize, seeds: &[Baseline]) -> Result<Vec<Paragraph>> {
    let integral = row_profiles(gray, w, h)?;
    let step = (w / 104).max(8);
    let radius = (w / 83).max(8);
    let make_strips = |half: usize| {
        let pixels = (2 * half + 1) as f32;
        (radius..w - radius)
            .step_by(step)
            .map(|x| {
                let at = |r: usize| -> f32 {
                    let v = &integral[r * (w + 1)..(r + 1) * (w + 1)];
                    (v[x + half + 1] - v[x - half]) / pixels
                };
                let mut profile = vec![0.0; h];
                for (y, value) in profile.iter_mut().enumerate().skip(3).take(h - 6) {
                    let above = (at(y - 3) + at(y - 2) + at(y - 1)) / 3.0;
                    let below = (at(y + 1) + at(y + 2) + at(y + 3)) / 3.0;
                    *value = (above - below).max(0.0);
                }
                profile
            })
            .collect::<Vec<_>>()
    };
    let samples = make_strips(radius);
    let narrow = make_strips((radius / 3).max(3));
    let mut found = Vec::new();
    let mut projected = Vec::new();
    for x in (4..samples.len() - 4).step_by(7) {
        let u = (radius + x * step) as f64 / (w - 1) as f64;
        let mut bases: Vec<_> = seeds
            .iter()
            .filter(|s| u > s.left + 0.012 && u < s.right - 0.012)
            .map(|s| (s.y + s.displacement(u)) * (h - 1) as f64)
            .filter(|y| (0.060 * h as f64..0.94 * h as f64).contains(y))
            .collect();
        bases.sort_unstable_by(f64::total_cmp);
        let separation = (h / 205).max(5);
        let peaks: Vec<_> = (h * 6 / 100..h * 94 / 100)
            .filter(|&y| {
                let profile = &samples[x];
                profile[y] >= 0.16
                    && profile[y - separation..y].iter().all(|&p| p < profile[y])
                    && profile[y + 1..=y + separation]
                        .iter()
                        .all(|&p| p <= profile[y])
            })
            .map(|y| y as f64)
            .collect();
        for (proposals, is_projected) in [(&bases, false), (&peaks, true)] {
            let skip = if is_projected { 2 } else { OVERLAP };
            for packet in proposals.windows(ROWS).step_by(skip) {
                let interval = (packet[ROWS - 1] - packet[0]) / (ROWS - 1) as f64;
                if !(0.008 * h as f64..=0.024 * h as f64).contains(&interval)
                    || packet
                        .windows(2)
                        .any(|p| ((p[1] - p[0]) / interval - 1.0).abs() > 0.26)
                {
                    continue;
                }

                let Some(p) = follow(
                    [&samples, &narrow],
                    packet,
                    x,
                    radius,
                    step,
                    [w, h],
                    interval,
                ) else {
                    continue;
                };
                let overlaps = |other: &Paragraph| {
                    let width = |p: &Paragraph| p.step * (p.offsets.len() - 1) as f64;
                    let share = (p.x + width(&p)).min(other.x + width(other)) - p.x.max(other.x);
                    (other.center - p.center).abs() < 0.75 * interval / h as f64
                        && share > 0.72 * width(other).min(width(&p))
                };
                let group = if is_projected {
                    &mut projected
                } else {
                    &mut found
                };
                if is_projected || !group.iter().any(overlaps) {
                    group.push(p);
                }
            }
        }
    }
    // Local peak trains can also come from the halftone texture in a photo.
    // Admit them only when another strip traces the same set of rows.
    for i in 0..projected.len() {
        let p = &projected[i];
        if found
            .iter()
            .chain(&projected[..i])
            .any(|other| similar(p, other, h))
        {
            continue;
        }
        let support = projected
            .iter()
            .enumerate()
            .any(|(j, other)| i != j && similar(p, other, h));
        if support {
            found.push(Paragraph {
                x: p.x,
                step: p.step,
                center: p.center,
                radius: p.radius,
                offsets: p.offsets.clone(),
                confidence: p.confidence * 0.8,
            });
        }
    }
    Ok(found)
}

fn similar(a: &Paragraph, b: &Paragraph, height: usize) -> bool {
    if (a.center - b.center).abs() > 0.36 * a.radius.min(b.radius) {
        return false;
    }
    let right = |p: &Paragraph| p.x + (p.offsets.len() - 1) as f64 * p.step;
    let lo = a.x.max(b.x);
    let hi = right(a).min(right(b));
    if hi - lo < 0.16 {
        return false;
    }
    let at = |p: &Paragraph, x: f64| {
        let t = ((x - p.x) / p.step).clamp(0.0, (p.offsets.len() - 1) as f64);
        let i = (t as usize).min(p.offsets.len() - 2);
        (p.offsets[i] + (t - i as f64) * (p.offsets[i + 1] - p.offsets[i])) * height as f64
    };
    let differences: [_; 12] = std::array::from_fn(|i| {
        let x = lo + (hi - lo) * i as f64 / 11.0;
        at(a, x) - at(b, x)
    });
    let mean = differences.iter().sum::<f64>() / differences.len() as f64;
    let residual =
        differences.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / differences.len() as f64;
    residual < 3.2
}

fn follow(
    [strips, narrow]: [&[Vec<f32>]; 2],
    y: &[f64],
    anchor: usize,
    left: usize,
    step: usize,
    [w, h]: [usize; 2],
    interval: f64,
) -> Option<Paragraph> {
    let bases: [usize; ROWS] = std::array::from_fn(|i| {
        let p = y[i].round() as usize;
        let range = p - 3..=p + 3;
        range
            .max_by(|&a, &b| strips[anchor][a].total_cmp(&strips[anchor][b]))
            .unwrap_or(p)
    });
    let maximum_step = ((step as f64 * 0.64).round() as isize)
        .min((interval * 0.47) as isize)
        .max(3);
    let trace = |parity| {
        let mut result = vec![None; strips.len()];
        result[anchor] = Some(0.0);
        for direction in [-1, 1] {
            let (mut p, mut prior, mut misses) = (anchor as isize, 0.0, 0);
            loop {
                p += direction;
                let Some(profile) = strips.get(p as usize) else {
                    break;
                };
                if let Some(value) = track(profile, &bases, prior, maximum_step, parity) {
                    result[p as usize] = Some(value);
                    prior = value;
                    misses = 0;
                } else {
                    misses += 1;
                    if misses >= 3 {
                        break;
                    }
                }
            }
        }
        result
    };
    let [a, b] = [trace(0), trace(1)];
    let common = |i: usize| match (a[i], b[i]) {
        (Some(a), Some(b)) if (a - b).abs() < (0.16 * interval).clamp(2.4, 4.2) => {
            Some(0.5 * (a + b))
        }
        _ => None,
    };
    let mut low = anchor;
    let mut high = anchor;
    let look = |prev: usize, step: isize| {
        (1..=3).find_map(|distance| {
            let i = prev.checked_add_signed(step * distance)?;
            (i < strips.len())
                .then(|| common(i).map(|p| (i, p)))
                .flatten()
        })
    };
    while let Some((i, _)) = look(low, -1) {
        low = i;
    }
    while let Some((i, _)) = look(high, 1) {
        high = i;
    }
    let span = (high - low) * step;
    if span < w * 15 / 100 {
        return None;
    }
    let mut curve = Vec::new();
    let mut last = (low, common(low)?);
    for i in low..=high {
        if let Some(value) = common(i) {
            last = (i, value);
            curve.push(value);
        } else {
            let (next, value) = look(i, 1)?;
            let t = (i - last.0) as f64 / (next - last.0) as f64;
            curve.push(last.1 + t * (value - last.1));
        }
    }
    // A wide strip is reliable in ordinary print, but averages the two
    // flanks together at a sharp fold. Use narrower independent samples
    // where both row subsets predict the same residual shift.
    for (i, phase) in curve.iter_mut().enumerate() {
        let p = &narrow[low + i];
        let width = (0.32 * interval).round() as isize;
        if let (Some(a), Some(b)) = (
            track(p, &bases, *phase, width, 0),
            track(p, &bases, *phase, width, 1),
        ) && (a - b).abs() <= 2.0
        {
            let refined = 0.5 * (a + b);
            *phase += (0.8 * (refined - *phase)).clamp(-5.0, 5.0);
        }
    }
    let center = curve.iter().sum::<f64>() / curve.len() as f64;
    let rms = (curve.iter().map(|p| (p - center).powi(2)).sum::<f64>() / curve.len() as f64).sqrt();
    if !(1.05..=0.012 * h as f64).contains(&rms) {
        return None;
    }
    let offsets = curve
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let a = curve[i.saturating_sub(1)];
            let b = curve[(i + 1).min(curve.len() - 1)];
            (0.18 * a + 0.64 * v + 0.18 * b - center) / (h - 1) as f64
        })
        .collect();
    Some(Paragraph {
        x: (left + step * low) as f64 / (w - 1) as f64,
        step: step as f64 / (w - 1) as f64,
        center: (y[ROWS / 2 - 1] + y[ROWS / 2]) * 0.5 / (h - 1) as f64,
        radius: 3.65 * interval / (h - 1) as f64,
        offsets,
        confidence: (rms / 3.0).clamp(0.5, 1.0),
    })
}

fn track(
    profile: &[f32],
    bases: &[usize; ROWS],
    prior: f64,
    step: isize,
    parity: usize,
) -> Option<f64> {
    let score = |shift| {
        let mut sum = 0.0;
        let mut count = 0;
        for &y in bases.iter().skip(parity).step_by(2) {
            let Some(value) = y.checked_add_signed(shift).and_then(|i| profile.get(i)) else {
                continue;
            };
            sum += (*value).min(0.55);
            count += usize::from(*value >= 0.135);
        }
        (f64::from(sum) - 0.014 * (shift as f64 - prior).abs(), count)
    };
    let center = prior.round() as isize;
    let (best, (value, support)) = (center - step..=center + step)
        .map(|i| (i, score(i)))
        .max_by(|a, b| a.1.0.total_cmp(&b.1.0))?;
    if support < 2 || value < 0.42 {
        return None;
    }
    let (a, b) = (score(best - 1).0, score(best + 1).0);
    let second = a + b - 2.0 * value;
    let fraction = if second < -0.02 {
        (0.5 * (a - b) / second).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    Some(best as f64 + fraction)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_repeated_rows_across_a_crease_without_a_form() -> Result<()> {
        let (w, h) = (1000, 1400);
        let mut pixels = vec![227; w * h];
        let mut seeds = Vec::new();
        for row in 0..15 {
            let baseline = 330 + 23 * row;
            for x in 150..850 {
                let t = (x as f64 - 485.0).abs() / 67.0;
                let shift = (16.0 * (1.0 - t).max(0.0)).round() as usize;
                if (x + 5 * row) % 12 < 8 && (x + 11 * row) % 71 < 62 {
                    for y in baseline + shift - 13..baseline + shift {
                        pixels[y * w + x] = 45;
                    }
                }
            }
            // The component tracker can only recover the straight flank.
            seeds.push(Baseline {
                left: 0.15,
                right: 0.39,
                y: (baseline - 1) as f64 / (h - 1) as f64,
                curve: [0.0; 4],
            });
        }
        let traces = measure(&pixels, w, h, &seeds)?;
        let v = (330.0 + 7.0 * 23.0) / (h - 1) as f64;
        let lift = displacement(&traces, 0.485, v) - displacement(&traces, 0.31, v);
        assert!(lift * (h - 1) as f64 > 8.0, "{lift}");
        assert_eq!(displacement(&traces, 0.485, 0.90), 0.0);
        assert_eq!(displacement(&traces, 0.0, v), 0.0);
        Ok(())
    }
}
