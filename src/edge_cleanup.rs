//! Replace corroborated edge spill with nearby corrected paper, not a crop.

use anyhow::Result;
use opencv::{
    core::{Mat, Vec3f},
    prelude::*,
};

use crate::{
    geometry::Grid,
    raster::{Bilinear, Rgb, unit_position},
};

type Backdrop = [Vec<[Option<Rgb>; 2]>; 4];
const SIDES: [Side; 4] = [Side::Left, Side::Right, Side::Top, Side::Bottom];

#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
    Top,
    Bottom,
}

impl Side {
    fn dimensions(self, w: usize, h: usize) -> (usize, usize) {
        match self {
            Self::Left | Self::Right => (h, w),
            Self::Top | Self::Bottom => (w, h),
        }
    }

    fn index(self, line: usize, depth: usize, w: usize, h: usize) -> usize {
        match self {
            Self::Left => line * w + depth,
            Self::Right => line * w + (w - 1 - depth),
            Self::Top => depth * w + line,
            Self::Bottom => (h - 1 - depth) * w + line,
        }
    }

    fn coordinates(self, along: f64, inset: f64) -> [f64; 2] {
        match self {
            Self::Left => [inset, along],
            Self::Right => [1.0 - inset, along],
            Self::Top => [along, inset],
            Self::Bottom => [along, 1.0 - inset],
        }
    }
}

#[derive(Clone, Copy)]
struct Transition {
    depth: usize,
    paper: Rgb,
    mask_agrees: bool,
}

/// Inspect the backing immediately outside the mapped page. These classification
/// samples are never added to the scan.
pub fn exterior(grid: &Grid, source: &Mat, mask: &Mat, w: usize, h: usize) -> Result<Backdrop> {
    let (sw, sh) = (source.cols() as usize, source.rows() as usize);
    let pixels = source.data_typed::<Vec3f>()?;
    let mask = mask.data_typed::<u8>()?;

    Ok(SIDES.map(|side| {
        let (length, _) = side.dimensions(w, h);
        (0..length)
            .map(|line| {
                let along = unit_position(line, length);
                let [u, v] = side.coordinates(along, 0.0);
                let [x, y] = grid.sample(u, v);
                let [u, v] = side.coordinates(along, 0.02);
                let [xi, yi] = grid.sample(u, v);

                [0.55, 1.1].map(|fraction| {
                    let point = [x + fraction * (x - xi), y + fraction * (y - yi)];
                    let taps = Bilinear::at(point, sw, sh);
                    let outside = taps.inside && taps.sample(|i| f64::from(mask[i])) < 185.0;
                    outside.then(|| {
                        std::array::from_fn(|c| taps.sample(|i| f64::from(pixels[i][c])) as f32)
                    })
                })
            })
            .collect()
    }))
}

pub fn clean(
    raw: &[Rgb],
    support: &[bool],
    corrected: &mut [Rgb],
    backdrop: &Backdrop,
    w: usize,
    h: usize,
) -> Vec<bool> {
    let mut edits = Vec::new();
    for (side, samples) in SIDES.into_iter().zip(backdrop) {
        let (length, thickness) = side.dimensions(w, h);

        // At most 3% of the cross-section: a deep miss belongs to localization.
        let band = thickness * 3 / 100;
        let unit = (w.max(h) / 1200).max(1);
        if band < 4 * unit || band + 6 * unit >= thickness {
            continue;
        }

        let candidates: Vec<_> = samples
            .iter()
            .enumerate()
            .map(|(line, &samples)| {
                let [Some(near), Some(far)] = samples else {
                    return None;
                };
                transition(
                    |d| side.index(line, d, w, h),
                    raw,
                    support,
                    corrected,
                    [near, far],
                    band,
                    unit,
                )
            })
            .collect();
        let radius = (length / 110).max(4);
        for (line, candidate) in candidates.iter().enumerate() {
            let Some(candidate) = candidate else { continue };
            let start = line.saturating_sub(radius);
            let end = (line + radius + 1).min(length);
            let mut agreeing = 0;
            let mut mask_votes = 0;
            let mut paper = [0.0; 3];
            for neighbor in candidates[start..end].iter().flatten() {
                if neighbor.depth.abs_diff(candidate.depth) <= 4 * unit {
                    agreeing += 1;
                    mask_votes += usize::from(neighbor.mask_agrees);
                    for (sum, channel) in paper.iter_mut().zip(neighbor.paper) {
                        *sum += channel;
                    }
                }
            }

            if agreeing * 2 < end - start || mask_votes * 4 < end - start {
                continue;
            }

            let paper = paper.map(|pixel| pixel / agreeing as f32);
            for depth in 0..candidate.depth {
                edits.push((side.index(line, depth, w, h), paper));
            }
        }
    }

    let mut cleaned = vec![false; corrected.len()];
    for (index, paper) in edits {
        corrected[index] = paper;
        cleaned[index] = true;
    }
    cleaned
}

fn transition(
    index: impl Fn(usize) -> usize,
    raw: &[Rgb],
    support: &[bool],
    corrected: &[Rgb],
    background: [Rgb; 2],
    band: usize,
    unit: usize,
) -> Option<Transition> {
    let mask_depth =
        (0..=band).find(|&depth| (depth..depth + 3 * unit).all(|d| support[index(d)]))?;
    let first = (mask_depth.saturating_sub(8 * unit)).max(1);
    let last = (mask_depth + 8 * unit).min(band);
    let outer = mean(0..unit, &index, raw);
    if background.iter().any(|&rgb| gap(outer, rgb) > 0.11) {
        return None;
    }

    (first..=last)
        .filter_map(|depth| {
            let outside = depth.saturating_sub(2 * unit)..depth;
            let inside = depth + unit..depth + 5 * unit;
            let interior = mean(inside.clone(), &index, corrected);
            let low = interior.into_iter().fold(f32::INFINITY, f32::min);
            let high = interior.into_iter().fold(f32::NEG_INFINITY, f32::max);
            if low < 0.72 || high - low > 0.16 {
                return None;
            }

            let variation = inside.map(|d| gap(corrected[index(d)], interior));
            if variation.fold(0.0, f32::max) > 0.12 {
                return None;
            }

            let exterior = mean(outside.clone(), &index, corrected);
            if gap(exterior, interior) < 0.045 {
                return None;
            }

            let dark = mean(outside, &index, raw);
            let light = mean(depth..depth + 2 * unit, &index, raw);
            let strength = gap(dark, light);
            if strength < 0.052 || luminance(light) + 0.025 < luminance(dark) {
                return None;
            }

            // A transition from ink to paper is not an outer page edge if
            // the ink does not match the observed backing at both distances.
            if background.iter().any(|&rgb| {
                let difference = gap(rgb, dark);
                difference > 0.11 || difference + 0.027 > gap(rgb, light)
            }) {
                return None;
            }

            if (0..depth.saturating_sub(unit)).any(|d| {
                let pixel = raw[index(d)];
                background.iter().all(|&rgb| gap(rgb, pixel) > 0.145)
            }) {
                return None;
            }

            let transition = Transition {
                depth: (depth + unit).min(band),
                paper: interior,
                mask_agrees: mask_depth > 0,
            };
            Some((strength, transition))
        })
        .max_by(|(a, _), (b, _)| a.total_cmp(b))
        .map(|(_, transition)| transition)
}

fn mean(depths: std::ops::Range<usize>, index: &impl Fn(usize) -> usize, rgb: &[Rgb]) -> Rgb {
    let count = depths.len() as f32;
    let mut sum = [0.0; 3];
    for depth in depths {
        for (total, channel) in sum.iter_mut().zip(rgb[index(depth)]) {
            *total += channel;
        }
    }
    sum.map(|value| value / count)
}

fn gap(a: Rgb, b: Rgb) -> f32 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .sum::<f32>()
        / 3.0
}

fn luminance([r, g, b]: Rgb) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn backing(w: usize, h: usize, color: Rgb) -> Backdrop {
        SIDES.map(|side| vec![[Some(color); 2]; side.dimensions(w, h).0])
    }

    #[test]
    fn replaces_curved_edge_spill_without_removing_a_printed_border() {
        let (w, h) = (400, 500);
        let mut raw = vec![[0.95; 3]; w * h];
        let mut support = vec![true; w * h];
        for y in 20..400 {
            let depth = 3 + (y as f64 / 35.0).sin().round() as isize;
            let depth = depth as usize;
            let row = y * w;
            raw[row..row + depth].fill([0.25, 0.27, 0.4]);
            // The mask includes the last spill pixel and all actual paper.
            support[row..row + depth - 1].fill(false);
            assert!(support[row + depth - 1..row + depth + 2].iter().all(|&x| x));
        }
        for y in 10..h - 10 {
            raw[y * w + w - 4..(y + 1) * w].fill([0.17, 0.27, 0.72]);
            support[y * w + w - 4..(y + 1) * w].fill(false);
        }

        let mut output = raw.clone();
        let backdrop = backing(w, h, [0.25, 0.27, 0.4]);
        let changed = clean(&raw, &support, &mut output, &backdrop, w, h);
        assert!(changed.iter().filter(|&&value| value).count() > 1100);
        for y in 30..390 {
            assert!(gap(output[y * w], [0.95; 3]) < 1e-5);
            assert_eq!(output[y * w + w - 1], raw[y * w + w - 1]);
            assert_eq!(
                &output[y * w + 12..(y + 1) * w],
                &raw[y * w + 12..(y + 1) * w]
            );
        }
    }

    #[test]
    fn a_broad_dark_margin_is_not_hidden() {
        let (w, h) = (400, 500);
        let mut raw = vec![[0.94; 3]; w * h];
        let mut support = vec![true; w * h];
        for (row, mask) in raw.chunks_exact_mut(w).zip(support.chunks_exact_mut(w)) {
            row[..24].fill([0.25; 3]);
            mask[..24].fill(false);
        }

        let mut output = raw.clone();
        let backdrop = backing(w, h, [0.25; 3]);
        let changed = clean(&raw, &support, &mut output, &backdrop, w, h);
        assert!(!changed.into_iter().any(|x| x));
        assert_eq!(raw, output);
    }
}
