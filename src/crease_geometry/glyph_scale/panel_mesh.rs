use anyhow::Result;
use opencv::core::Mat;

use super::{Glyph, GlyphMeasurement, glyphs};
use crate::{
    geometry::Grid,
    raster::{Xy, unit_position},
};

pub(crate) struct PanelFold {
    pub line: usize,
    pub axis: usize,
    pub center: f64,
    pub slope: f64,
    pub along: Xy,
}

impl PanelFold {
    fn across(&self, along: f64) -> f64 {
        self.center + self.slope * (along - 0.5)
    }
}

struct Sample {
    difference: f64,
    weight: f64,
    position: f64,
}

fn estimate(pairs: &[Sample]) -> Option<(f64, f64)> {
    if pairs.len() < 12 {
        return None;
    }
    let mut groups = [false; 19];
    let mut lo: f64 = 1.0;
    let mut hi: f64 = 0.0;
    for pair in pairs {
        groups[((pair.position * 18.0) as usize).min(18)] = true;
        lo = lo.min(pair.position);
        hi = hi.max(pair.position);
    }
    if groups.iter().filter(|&&group| group).count() < 4 || hi - lo < 0.18 {
        return None;
    }
    let mut parity = [0; 19];
    let mut prior = 0;
    for (i, &group) in groups.iter().enumerate() {
        parity[i] = prior % 2;
        prior += usize::from(group);
    }
    let split = |part| {
        pairs
            .iter()
            .filter(move |r| parity[((r.position * 18.0) as usize).min(18)] == part)
    };
    for part in 0..2 {
        let fit: Vec<_> = split(part).collect();
        let other: Vec<_> = split(1 - part).collect();
        if fit.len().min(other.len()) < 4 {
            return None;
        }
        let offset = weighted_median(fit.iter().map(|r| (r.difference, r.weight)));
        let before = weighted_median(other.iter().map(|r| (r.difference.abs(), r.weight)));
        let after = weighted_median(
            other
                .iter()
                .map(|r| ((r.difference - offset).abs(), r.weight)),
        );
        if offset.abs() > 0.48 || before - after < 0.008 {
            return None;
        }
    }
    let delta = weighted_median(pairs.iter().map(|r| (r.difference, r.weight)));
    Some((delta, (pairs.len() as f64 / 40.0).min(1.0)))
}

fn weighted_median(values: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut values: Vec<_> = values.collect();
    values.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let middle = values.iter().map(|(_, weight)| weight).sum::<f64>() / 2.0;
    let mut mass = 0.0;
    for (value, weight) in values {
        mass += weight;
        if mass >= middle {
            return value;
        }
    }
    0.0
}

fn pairs(
    glyphs: &[Glyph],
    lower: Option<&PanelFold>,
    fold: &PanelFold,
    upper: Option<&PanelFold>,
) -> Vec<Sample> {
    let along = fold.axis;
    let across = 1 - along;
    let dimension = |g: &Glyph, axis| {
        if axis == 0 {
            g.width
        } else {
            g.width * g.log_aspect.exp()
        }
    };
    let within =
        |g: &&Glyph| (fold.along[0] - 0.01..=fold.along[1] + 0.01).contains(&g.center[along]);
    let first: Vec<_> = glyphs
        .iter()
        .filter(within)
        .filter(|g| {
            let t = g.center[along];
            let s = g.center[across];
            lower.map_or(0.0, |f| f.across(t)) + 0.015 < s && s < fold.across(t) - 0.012
        })
        .collect();
    let second: Vec<_> = glyphs
        .iter()
        .filter(within)
        .filter(|g| {
            let t = g.center[along];
            let s = g.center[across];
            fold.across(t) + 0.012 < s && s < upper.map_or(1.0, |f| f.across(t)) - 0.015
        })
        .collect();
    if first.len().min(second.len()) < 12 || first.len().saturating_mul(second.len()) > 600_000 {
        return Vec::new();
    }
    let limit = if along == 1 { 0.049 } else { 0.13 };
    let mut backward = vec![(usize::MAX, 0.70); second.len()];
    let mut forward = vec![(usize::MAX, 0.70, 0.0); first.len()];
    for (i, a) in first.iter().enumerate() {
        for (j, b) in second.iter().enumerate() {
            let distance = (a.center[along] - b.center[along]).abs();
            let tangent = (dimension(a, along) / dimension(b, along)).ln().abs();
            if distance >= limit || tangent >= 0.22 {
                continue;
            }
            let quality = f64::from(a.shape.iter().zip(b.shape).map(|(x, y)| x * y).sum::<f32>());
            if quality < 0.80 {
                continue;
            }
            let score = quality - 0.08 * distance / 0.14 - 0.10 * tangent;
            if score > backward[j].1 {
                backward[j] = (i, score);
            }
            if score > forward[i].1 {
                forward[i] = (j, score, quality);
            }
        }
    }
    forward
        .into_iter()
        .enumerate()
        .filter_map(|(i, (j, _, quality))| {
            let a = first[i];
            let b = second.get(j)?;
            (backward[j].0 == i).then(|| Sample {
                difference: (dimension(a, across) / dimension(b, across)).ln(),
                weight: (quality - 0.76).max(0.01),
                position: 0.5 * (a.center[along] + b.center[along]),
            })
        })
        .collect()
}

struct Chart {
    original: Vec<f64>,
    corrected: Vec<f64>,
    lines: Vec<usize>,
}

impl Chart {
    fn sample(&self, next: f64) -> f64 {
        let i = self
            .corrected
            .partition_point(|&p| p < next)
            .clamp(1, self.corrected.len() - 1);
        let t = (next - self.corrected[i - 1]) / (self.corrected[i] - self.corrected[i - 1]);
        self.original[i - 1] + t * (self.original[i] - self.original[i - 1])
    }
}

fn fit(glyphs: &[Glyph], mut folds: Vec<&PanelFold>) -> Option<Chart> {
    if folds.is_empty() {
        return None;
    }
    folds.sort_by(|a, b| a.center.total_cmp(&b.center));
    let original: Vec<_> = std::iter::once(0.0)
        .chain(folds.iter().map(|f| f.center))
        .chain(std::iter::once(1.0))
        .collect();
    if original.windows(2).any(|p| p[1] - p[0] < 0.045) {
        return None;
    }
    let mut lines = Vec::new();
    let mut diagonal = vec![0.45; folds.len() + 1];
    let mut off = vec![0.0; folds.len()];
    let mut rhs = vec![0.0; folds.len() + 1];
    for (i, fold) in folds.iter().enumerate() {
        let before = i.checked_sub(1).map(|i| folds[i]);
        let after = folds.get(i + 1).copied();
        if [0.09, 0.91].into_iter().any(|t| {
            fold.across(t) - before.map_or(0.0, |f| f.across(t)) < 0.025
                || after.map_or(1.0, |f| f.across(t)) - fold.across(t) < 0.025
        }) {
            continue;
        }
        if let Some((difference, weight)) = estimate(&pairs(glyphs, before, fold, after)) {
            lines.push(fold.line);
            diagonal[i] += weight;
            diagonal[i + 1] += weight;
            off[i] = -weight;
            rhs[i] += weight * difference;
            rhs[i + 1] -= weight * difference;
        }
    }
    if lines.is_empty() {
        return None;
    }
    for i in 1..diagonal.len() {
        let ratio = off[i - 1] / diagonal[i - 1];
        diagonal[i] -= ratio * off[i - 1];
        rhs[i] -= ratio * rhs[i - 1];
    }
    for i in (0..diagonal.len()).rev() {
        if i + 1 < diagonal.len() {
            rhs[i] -= off[i] * rhs[i + 1];
        }
        rhs[i] /= diagonal[i];
    }
    let spans: Vec<_> = original
        .windows(2)
        .zip(rhs)
        .map(|(p, log)| (p[1] - p[0]) / log.clamp(-0.32, 0.32).exp())
        .collect();
    let total = spans.iter().sum::<f64>();
    let corrected: Vec<_> = std::iter::once(0.0)
        .chain(spans.into_iter().scan(0., |acc, x| {
            *acc += x;
            Some(*acc / total)
        }))
        .collect();
    if corrected
        .iter()
        .zip(&original)
        .any(|(a, b)| (a - b).abs() > 0.10)
    {
        return None;
    }
    Some(Chart {
        original,
        corrected,
        lines,
    })
}

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    folds: &[PanelFold],
) -> Result<Option<(Grid, Vec<usize>)>> {
    if folds.is_empty() {
        return Ok(None);
    }
    let span = |axis| {
        let min = grid
            .points
            .iter()
            .map(|p| p[axis])
            .fold(f64::INFINITY, f64::min);
        let max = grid
            .points
            .iter()
            .map(|p| p[axis])
            .fold(f64::NEG_INFINITY, f64::max);
        (max - min).max(1.0)
    };
    let ratio = (span(0) / span(1)).clamp(0.51, 1.9);
    let [w, h] = if ratio < 1.0 {
        [(1200.0 * ratio).round() as usize, 1200]
    } else {
        [1200, (1200.0 / ratio).round() as usize]
    };
    let gray = grid.gray_preview(source, w, h)?;
    let glyphs = glyphs(&gray, w, h, GlyphMeasurement::PanelBounds)?;
    let along = |axis| folds.iter().filter(|fold| fold.axis == axis).collect();
    let vertical = fit(&glyphs, along(1));
    let horizontal = fit(&glyphs, along(0));
    if vertical.is_none() && horizontal.is_none() {
        return Ok(None);
    }
    let lines = vertical
        .iter()
        .chain(&horizontal)
        .flat_map(|chart| chart.lines.iter().copied())
        .collect();
    let points = (0..grid.height)
        .flat_map(|y| {
            let v = unit_position(y, grid.height);
            let v = horizontal.as_ref().map_or(v, |chart| chart.sample(v));
            let vertical = &vertical;
            (0..grid.width).map(move |x| {
                let u = unit_position(x, grid.width);
                grid.sample(vertical.as_ref().map_or(u, |chart| chart.sample(u)), v)
            })
        })
        .collect();
    let candidate = Grid {
        width: grid.width,
        height: grid.height,
        points,
    };
    Ok(
        (candidate.points != grid.points && candidate.validate().is_ok())
            .then_some((candidate, lines)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panel_scale_must_transfer_to_other_print_positions() {
        let mut pairs: Vec<_> = (0..6)
            .flat_map(|group| {
                (0..3).map(move |glyph| Sample {
                    difference: 0.18 + 0.01 * f64::from(glyph),
                    weight: 1.0,
                    position: (0.5 + f64::from(group)) / 18.0,
                })
            })
            .collect();
        let (scale, _) = estimate(&pairs).expect("a shared scale between panels");
        assert!((scale - 0.19).abs() < 1e-10);
        for pair in &mut pairs {
            if ((pair.position * 18.0) as usize) % 2 == 0 {
                pair.difference = -pair.difference;
            }
        }
        assert!(estimate(&pairs).is_none());
    }
}
