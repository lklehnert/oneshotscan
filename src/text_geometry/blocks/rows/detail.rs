//! Correct residual row curvature at the scale of small printed text.

use super::{Baseline, Row, components, row_profiles, trace};
use crate::{
    geometry::Grid,
    print_panel,
    text_geometry::{cubic_fit, detect_baselines, poly},
};
use anyhow::Result;
use opencv::{core::Mat, imgproc};

pub(crate) fn refine(
    grid: &Grid,
    gray: &[u8],
    w: usize,
    h: usize,
    [left, top, right, bottom]: [f64; 4],
) -> Result<Option<Grid>> {
    let eligible = |u: f64, v: f64| {
        ((0.204..0.465).contains(&v) && u < left - 0.02)
            || (top + 0.012..bottom - 0.006).contains(&v) && u > left + 0.025 && u < right
            || (bottom + 0.013..bottom + 0.053).contains(&v)
            || (0.826..0.968).contains(&v)
    };
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        (h / 51).max(15) as i32 | 1,
        10.0,
    )?;
    let components = components::text_seeds(&ink, w, h, w / 17, eligible)?;
    let mut candidates = detect_baselines(gray, w, h, true)?;
    candidates.retain(|line| eligible(line.left, line.y));
    for component in components {
        // Keep full rows when glyph linking only recovered a word inside.
        let overlap = |b: &Baseline| {
            (b.y - component.y).abs() < 0.006
                && b.right.min(component.right) - b.left.max(component.left)
                    > 0.66 * (b.right - b.left).min(component.right - component.left)
        };
        if !candidates
            .iter()
            .any(|b| overlap(b) && b.right - b.left >= 0.80 * (component.right - component.left))
        {
            candidates.retain(|b| !overlap(b));
            candidates.push(component);
        }
    }
    let profiles = row_profiles(gray, w, h)?;
    let gradient: Vec<_> = gray
        .chunks_exact(w)
        .flat_map(|row| {
            std::iter::once(0.0)
                .chain(
                    row.windows(3)
                        .map(|p| (f32::from(p[0]) - f32::from(p[2])) / 255.0),
                )
                .chain([0.0])
        })
        .collect();
    let mut votes = Vec::new();
    let mut lines = Vec::new();
    for line in &candidates {
        let span = line.right - line.left;
        let peer = |b: &Baseline| {
            let shared = b.right.min(line.right) - b.left.max(line.left);
            (0.006..=0.072).contains(&(b.y - line.y).abs())
                && shared > 0.5 * (b.right - b.left).min(span)
        };
        if span < 0.15 && !candidates.iter().any(peer) {
            continue;
        }
        let count = (span * w as f64 / 8.0).ceil() as usize;
        let count = count.max(11);
        let measured = trace(line, &profiles, w, h, count);
        let isolated = (bottom + 0.013..bottom + 0.053).contains(&line.y);
        let seed: Vec<_> = (0..count)
            .map(|i| {
                let x = line.left + (line.right - line.left) * i as f64 / (count - 1) as f64;
                (line.y + line.displacement(x)) * (h - 1) as f64
            })
            .collect();
        votes.extend(stem_votes(
            line,
            measured.as_deref().unwrap_or(&seed),
            &gradient,
            w,
            h,
            isolated,
        ));
        if let Some(row) = measured.as_deref().and_then(|path| fit(line, path, h)) {
            lines.push(row);
        }
    }
    let stems = corroborate(&votes);
    let ends: Vec<_> = [top, bottom]
        .into_iter()
        .filter_map(|row| rule_end(gray, w, h, row, right))
        .collect();
    if lines.is_empty() && stems.is_empty() && ends.is_empty() {
        return Ok(None);
    }
    let field = |u, v| {
        let (offset, weight) = super::displacement(&lines, u, v);
        let fade = |p: f64| {
            let t = (p / 0.012).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let rail = if u > left - 0.009
            && u < right + 0.018
            && (top - 0.012..bottom + 0.012).contains(&v)
        {
            fade((v - top).abs()) * fade((v - bottom).abs()) * fade((u - left).abs())
        } else {
            1.0
        };
        let end: f64 = ends.iter().map(|end| end.offset(u, v, w, h)).sum();
        [
            stem_displacement(&stems, u, v, w, h) * rail,
            weight * offset * rail + end,
        ]
    };
    Ok(print_panel::compose(grid, field))
}

struct RuleEnd {
    y: f64,
    samples: Vec<(f64, f64)>,
}

impl RuleEnd {
    fn offset(&self, u: f64, v: f64, w: usize, h: usize) -> f64 {
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let first = self.samples[0];
        let last = self.samples[self.samples.len() - 1];
        if x <= first.0 {
            return 0.0;
        }
        let i = self
            .samples
            .partition_point(|p| p.0 < x)
            .clamp(1, self.samples.len() - 1);
        let [(a, y0), (b, y1)] = [self.samples[i - 1], self.samples[i]];
        let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
        let fade = |p: f64| {
            let t = (1.0 - p).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let wx = fade((x - last.0).max(0.0) / (0.012 * w as f64));
        let wy = fade((y - self.y).abs() / (0.020 * h as f64));
        wx * wy * (y0 + t * (y1 - y0)) / (h - 1) as f64
    }
}

fn rule_end(gray: &[u8], w: usize, h: usize, row: f64, right: f64) -> Option<RuleEnd> {
    let center = (row * (h - 1) as f64).round() as usize;
    let end = (right * (w - 1) as f64).round() as usize;
    let start = end.checked_sub(w / 12)?;
    if start < 3 || center < 24 || center + 24 >= h {
        return None;
    }
    let ink = |x: usize, y: usize| {
        let at = |y| {
            (x - 1..=x + 1)
                .map(|x| f64::from(gray[y * w + x]))
                .sum::<f64>()
                / 3.0
        };
        at(y - 4).min(at(y + 4)) - at(y)
    };
    let mut profile = Vec::new();
    let mut previous = center;
    let mut misses = 0;
    for x in (start..(end + w / 36).min(w - 3)).step_by(2) {
        let margin = if profile.is_empty() { 14 } else { 3 };
        let best = (previous - margin..=previous + margin)
            .map(|y| (y, ink(x, y) - 2.8 * y.abs_diff(previous) as f64))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let minimum = if profile.len() >= 24 { 13.0 } else { 25.0 };
        if let Some((y, _)) = best.filter(|(y, q)| *q > minimum && y.abs_diff(center) <= 15) {
            let strength = |d: isize| ink(x, (y as isize + d) as usize);
            let z = strength(-1) + strength(1) - 2.0 * strength(0);
            let fraction = if z < -1.0 {
                (0.5 * (strength(-1) - strength(1)) / z).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            profile.push((x as f64, y as f64 + fraction));
            previous = y;
            misses = 0;
        } else {
            misses += 1;
            if misses >= 3 {
                break;
            }
        }
    }
    if profile.len() < 23 || profile.last()?.0 < (end - w / 50) as f64 {
        return None;
    }
    let center = profile[..12].iter().map(|p| p.1).sum::<f64>() / 12.0;
    let tail = &profile[profile.len() - 4..];
    if (tail.iter().map(|p| p.1).sum::<f64>() * 0.25 - center).abs() < 1.9
        || profile
            .windows(3)
            .any(|p| (p[1].1 - (p[0].1 + p[2].1) * 0.5).abs() > 2.6)
    {
        return None;
    }
    let samples = profile
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| {
            let t = (i as f64 / 12.0).min(1.0);
            (x, t * t * (3.0 - 2.0 * t) * (y - center))
        })
        .collect();
    Some(RuleEnd { y: center, samples })
}

#[derive(Clone, Copy)]
struct Stem {
    x: f64,
    y: f64,
    reach: f64,
    slope: f64,
    gain: f64,
    isolated: bool,
}

fn stem_votes(
    line: &Baseline,
    baseline: &[f64],
    gradient: &[f32],
    w: usize,
    h: usize,
    isolated: bool,
) -> Vec<Stem> {
    let span = line.right - line.left;
    let reach = (span * 0.23).min(0.072);
    (0..3)
        .filter_map(|i| {
            let t = 0.22 + 0.28 * i as f64;
            let x = line.left + t * span;
            let at = (t * (baseline.len() - 1) as f64).round() as usize;
            let y = baseline[at].round() as usize;
            let interval = if line.y > 0.90 {
                0.011 * h as f64
            } else {
                0.014 * h as f64
            };
            let radius = (reach * w as f64).round() as usize;
            if y < 24 || radius < 10 {
                return None;
            }
            let measured = [y - 1, y + 1]
                .into_iter()
                .filter_map(|y| {
                    crate::crease_geometry::tilt(
                        gradient,
                        w,
                        (x * (w - 1) as f64).round() as usize,
                        y,
                        radius,
                        interval,
                    )
                })
                .max_by(|a, b| a.gain.total_cmp(&b.gain))?;
            (measured.gain >= 0.012 && measured.slope.abs() >= 0.040).then_some(Stem {
                x,
                y: line.y,
                reach,
                slope: measured.slope,
                gain: measured.gain,
                isolated,
            })
        })
        .collect()
}

fn corroborate(votes: &[Stem]) -> Vec<Stem> {
    votes
        .iter()
        .filter_map(|&vote| {
            let agrees = |b: &Stem| (vote.slope - b.slope).abs() <= 0.057;
            let neighbor = votes.iter().any(|b| {
                (0.008..=0.034).contains(&(b.y - vote.y).abs())
                    && (b.x - vote.x).abs() < 0.62 * (b.reach + vote.reach)
                    && agrees(b)
            });
            let same_row = votes.iter().any(|b| {
                b.y == vote.y && (b.x - vote.x).abs() > 0.018 && agrees(b) && b.gain >= 0.036
            });
            // A single slanted word could be italic. Require shared evidence
            // from neighboring lines, or two strong windows on an isolated label.
            (neighbor || (vote.isolated && same_row && vote.gain >= 0.036)).then_some(vote)
        })
        .collect()
}

fn stem_displacement(stems: &[Stem], u: f64, v: f64, w: usize, h: usize) -> f64 {
    let fade = |t: f64| {
        let t = (1.0 - t).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let (mut value, mut total, mut strongest): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for stem in stems {
        let distance = v - stem.y;
        let weight = fade((u - stem.x).abs() / (stem.reach * 1.7))
            * fade(((-distance - 0.009).max(distance - 0.001)) / 0.006);
        if weight > 0.0 {
            value += weight * stem.slope * (distance + 0.0040).clamp(-0.006, 0.007);
            total += weight;
            strongest = strongest.max(weight);
        }
    }
    value / total.max(1.0e-8) * strongest * (h - 1) as f64 / (w - 1) as f64
}

fn fit(line: &Baseline, values: &[f64], height: usize) -> Option<Row> {
    let n = values.len();
    let x = |i| 2.0 * i as f64 / (n - 1) as f64 - 1.0;
    let points = || values.iter().enumerate().map(|(i, &v)| (x(i), v));
    let rough = cubic_fit(points())?;
    let inliers: Vec<_> = points()
        .filter(|&(x, y)| (poly(rough, x) - y).abs() <= 2.8)
        .collect();
    if inliers.len() * 5 < n * 4 {
        return None;
    }
    let curve = cubic_fit(inliers.iter().copied())?;
    let center = curve[0] + curve[2] / 3.0;
    for parity in 0..2 {
        let fitted = cubic_fit(inliers.iter().copied().skip(parity).step_by(2))?;
        let (mut flat, mut residual) = (0.0, 0.0);
        for &(x, y) in inliers.iter().skip(1 - parity).step_by(2) {
            flat += (y - center).powi(2);
            residual += (y - poly(fitted, x)).powi(2);
        }
        if residual >= 0.58 * flat {
            return None;
        }
    }
    let offsets: Vec<_> = (0..n).map(|i| poly(curve, x(i)) - center).collect();
    let peak = offsets.iter().map(|v| v.abs()).fold(0.0, f64::max);
    if !(1.65..=10.0).contains(&peak) {
        return None;
    }
    Some(Row {
        y: center / (height - 1) as f64,
        left: line.left,
        right: line.right,
        offsets: offsets
            .into_iter()
            .map(|v| v / (height - 1) as f64)
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_last_curved_section_of_a_frame_rule() {
        let (w, h) = (1000, 1400);
        let mut gray = vec![227; w * h];
        for x in 500_usize..970 {
            let bow = x.saturating_sub(941) as f64;
            let y = (307.0 - 0.011 * bow * bow).round() as usize;
            gray[y * w + x] = 45;
            gray[(y + 1) * w + x] = 45;
        }
        let edge = rule_end(&gray, w, h, 307.0 / (h - 1) as f64, 969.0 / (w - 1) as f64)
            .expect("visible rule end");
        let delta = edge.offset(967.0 / (w - 1) as f64, 307.0 / (h - 1) as f64, w, h);
        assert!(delta * ((h - 1) as f64) < -6.0);
        assert_eq!(edge.offset(0.7, 0.22, w, h), 0.0);
        assert_eq!(edge.offset(0.97, 0.30, w, h), 0.0);
    }
}
