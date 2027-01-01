//! Correct independent text blocks on the outer parts of already aligned forms.

mod dotted;
mod rows;
pub(crate) use rows::detail::refine as refine_text_detail;
pub(crate) use rows::paragraphs::spacing::{
    Review as ParagraphSpacing, refine as refine_paragraph_spacing,
};
pub(crate) use rows::paragraphs::{
    refine as refine_paragraphs, refine_near_folds as refine_fold_text,
};
mod skew;

use super::{Baseline, cubic_fit, detect_baselines};
use crate::{crease_geometry, geometry::Grid, raster::unit_position};
use anyhow::Result;
use opencv::core::Mat;

pub(crate) fn refine_outer_text(
    grid: &mut Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> Result<bool> {
    let edge = 1800.0 / width.max(height) as f64;
    let (w, h) = (
        (width as f64 * edge).round() as usize,
        (height as f64 * edge).round() as usize,
    );
    if w.min(h) < 280 {
        return Ok(false);
    }
    let gray = crease_geometry::preview(grid, source, w, h, 0)?;
    let measured = detect_baselines(&gray, w, h, true)?;
    let lines = corroborated(&measured, h);
    let blocks = skew::measure(&gray, w, h)?;
    let rows = rows::measure(&gray, w, h, &measured)?;
    let rules = dotted::measure(&gray, w, h)?;
    let vertical = crease_geometry::apply_local_warp(grid, |u, v| {
        let measured = blocks
            .iter()
            .map(|b| b.displacement(u, v, w, h))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let (tracked, trust) = rows::displacement(&rows, u, v);
        let text = tracked * trust + (1.0 - trust) * displacement(&lines, u, v);
        let dy = measured.map_or(text, |(offset, weight)| {
            offset * weight + (1.0 - weight) * text
        });
        let dy = rules
            .iter()
            .map(|r| r.displacement(u, v, w, h))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(dy, |(offset, weight)| offset * weight + (1.0 - weight) * dy);
        [0.0, dy]
    });
    let updated = if vertical {
        crease_geometry::preview(grid, source, w, h, 0)?
    } else {
        gray
    };
    let shears = skew::measure_shear(&updated, w, h)?;
    let horizontal = !shears.is_empty()
        && crease_geometry::apply_local_warp(grid, |u, v| {
            let dx = shears
                .iter()
                .map(|s| s.displacement(u, v, w, h))
                .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                .unwrap_or(0.0);
            [dx, 0.0]
        });
    Ok(vertical || horizontal)
}

fn corroborated(lines: &[Baseline], height: usize) -> Vec<Baseline> {
    let outer = |y: f64| y < 0.442 || y > 0.73;
    lines
        .iter()
        .filter(|line| outer(line.y))
        .filter_map(|line| {
            let span = line.right - line.left;
            let peers: Vec<_> = lines
                .iter()
                .filter(|peer| {
                    let width = peer.right - peer.left;
                    let share = line.right.min(peer.right) - line.left.max(peer.left);
                    let d = (line.y - peer.y).abs();
                    outer(peer.y)
                        && (0.0040..=0.052).contains(&d)
                        && share >= 0.75 * span.min(width)
                        && width >= 0.54 * span
                        && span >= 0.54 * width
                })
                .collect();

            let probes: [_; 11] = std::array::from_fn(|i| line.left + span * unit_position(i, 11));
            let centered = |model: &Baseline| {
                let observed = probes.map(|x| model.displacement(x));
                let mean = observed.iter().sum::<f64>() / observed.len() as f64;
                observed.map(|y| y - mean)
            };
            let observed = centered(line);
            let signal = observed.iter().map(|y| y * y).sum::<f64>();
            let pixels = (signal / probes.len() as f64).sqrt() * height as f64;
            if !(0.9..=16.0).contains(&pixels) {
                return None;
            }
            let support: Vec<_> = peers
                .into_iter()
                .filter_map(|peer| {
                    let predicted = centered(peer);
                    let error = predicted
                        .iter()
                        .zip(observed)
                        .map(|(p, v)| (p - v).powi(2))
                        .sum::<f64>();
                    (error < 0.66 * signal).then_some((peer, predicted))
                })
                .collect();
            if support.len() < 2 {
                return None;
            }
            let mut curve = cubic_fit((0..probes.len()).map(|i| {
                let mean = support.iter().map(|(_, p)| p[i]).sum::<f64>() / support.len() as f64;
                // Keep the measured row as an anchor. Its independent peers
                // constrain the correction where a descender can bias a fit.
                (
                    2.0 * unit_position(i, probes.len()) - 1.0,
                    0.55 * observed[i] + 0.45 * mean,
                )
            }))?;
            curve[0] = -curve[2] / 3.0;
            Some(Baseline {
                left: line.left,
                right: line.right,
                y: line.y,
                curve,
            })
        })
        .collect()
}

fn displacement(lines: &[Baseline], u: f64, v: f64) -> f64 {
    let mut total = 0.0;
    let mut weight: f64 = 0.0;
    let mut confidence: f64 = 0.0;
    for line in lines {
        let x = (line.left - u).max(u - line.right).max(0.0) / 0.035;
        let y = (v - line.y).abs() / 0.040;
        if x >= 1.0 || y >= 1.0 {
            continue;
        }
        let fade = |d: f64| 1.0 - d * d * (3.0 - 2.0 * d);
        let k = fade(x) * fade(y);
        total += k * line.displacement(u);
        weight += k;
        confidence = confidence.max(k);
    }
    let edge = (u.min(1.0 - u) / 0.035).min(1.0) * (v.min(1.0 - v) / 0.046).min(1.0);
    (total / weight.max(1.0e-8)).clamp(-0.013, 0.013) * confidence * edge
}
