//! Replace corroborated edge spill with nearby corrected paper, not a crop.

use anyhow::Result;
use opencv::{
    core::{Mat, Vec3f},
    prelude::*,
};

use crate::{
    geometry::Grid,
    illumination::{linear_to_srgb, srgb_to_linear},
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

#[derive(Clone, Copy)]
struct EdgeRow<'a> {
    side: Side,
    line: usize,
    size: (usize, usize),
    raw: &'a [Rgb],
    lit: &'a [Rgb],
    support: &'a [bool],
}

impl EdgeRow<'_> {
    fn index(self, depth: usize) -> usize {
        self.side.index(self.line, depth, self.size.0, self.size.1)
    }
}

#[derive(Clone, Copy)]
struct Spill {
    depth: usize,
    paper: Rgb,
    outside: Rgb,
}

enum Repair {
    Spill(Spill, bool),
    MaskSeam {
        depth: usize,
        gain: Rgb,
        paper: Rgb,
        mixed: usize,
    },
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
        let mut anchors = vec![None; length];
        let row = |line| EdgeRow {
            side,
            line,
            size: (w, h),
            raw,
            lit: corrected,
            support,
        };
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
            anchors[line] = Some(Spill {
                depth: candidate.depth,
                paper,
                outside: raw[row(line).index(0)],
            });
            for depth in 0..candidate.depth {
                edits.push((side.index(line, depth, w, h), paper));
            }
        }

        follow_thin_edge(samples, row, &mut anchors, thickness, unit, &mut edits);
    }

    let mut cleaned = vec![false; corrected.len()];
    for (index, paper) in edits {
        corrected[index] = paper;
        cleaned[index] = true;
    }
    cleaned
}

fn follow_thin_edge<'a>(
    backdrop: &[[Option<Rgb>; 2]],
    row: impl Fn(usize) -> EdgeRow<'a>,
    anchors: &mut [Option<Spill>],
    thickness: usize,
    unit: usize,
    edits: &mut Vec<(usize, Rgb)>,
) {
    let cap = (thickness * 12).div_ceil(1000);
    let length = backdrop.len();
    let mut repairs = Vec::with_capacity(length);
    let mut seam_anchors = vec![false; length];
    for (line, &samples) in backdrop.iter().enumerate() {
        let existing = anchors[line].is_some();
        let candidate = (!existing)
            .then(|| thin_repair(row(line), samples, cap, unit))
            .flatten();
        if let Some(Repair::Spill(spill, true)) = candidate {
            anchors[line] = Some(spill);
        }
        if let Some(Repair::MaskSeam { mixed: 0, .. }) = candidate {
            seam_anchors[line] = true;
        }

        repairs.push(candidate);
    }

    // Follow a corroborated contour across small gaps in the model mask or in
    // the backing samples. Unconfirmed rows never become anchors themselves.
    for (line, repair) in repairs.into_iter().enumerate() {
        let row = row(line);
        match repair {
            Some(Repair::Spill(spill, _)) => {
                let radius = if spill.depth <= 3 * unit {
                    (length / 21).max(5)
                } else {
                    (length / 34).max(5)
                };
                let start = line.saturating_sub(radius);
                let end = (line + radius + 1).min(length);
                let votes = anchors[start..end].iter().flatten().filter(|other| {
                    spill.depth.abs_diff(other.depth) <= 4 * unit
                        && gap(spill.outside, other.outside) <= 0.13
                        && gap(spill.paper, other.paper) <= 0.11
                });
                if votes.count() < (length / 180).max(4) {
                    continue;
                }

                for depth in 0..spill.depth {
                    edits.push((row.index(depth), spill.paper));
                }
            }
            Some(Repair::MaskSeam {
                depth,
                gain,
                paper,
                mixed,
            }) => {
                // A single antialiased fringe pixel can be darker than the
                // paper. Allow it only next to proven gain-only repairs.
                if mixed > 0 {
                    let radius = (length / 65).max(4);
                    let start = line.saturating_sub(radius);
                    let end = (line + radius + 1).min(length);
                    if seam_anchors[start..end]
                        .iter()
                        .filter(|&&value| value)
                        .count()
                        < 3
                    {
                        continue;
                    }
                }

                for d in 0..depth {
                    let i = row.index(d);
                    let color = if d < mixed {
                        paper
                    } else {
                        std::array::from_fn(|c| {
                            linear_to_srgb(srgb_to_linear(row.raw[i][c]) * gain[c])
                        })
                    };
                    edits.push((i, color));
                }
            }
            None => {}
        }
    }
}

fn thin_repair(
    row: EdgeRow<'_>,
    backdrop: [Option<Rgb>; 2],
    cap: usize,
    unit: usize,
) -> Option<Repair> {
    let index = |d| row.index(d);
    let paper_range = cap..cap + 5 * unit;
    let raw_paper = mean(paper_range.clone(), &index, row.raw);
    let paper = mean(paper_range.clone(), &index, row.lit);
    let low = paper.into_iter().fold(f32::INFINITY, f32::min);
    let high = paper.into_iter().fold(f32::NEG_INFINITY, f32::max);
    if low < 0.77 || high - low > 0.14 || gap(row.lit[index(0)], paper) <= 0.075 {
        return None;
    }

    if paper_range
        .clone()
        .any(|d| !row.support[index(d)] || gap(row.lit[index(d)], paper) > 0.085)
    {
        return None;
    }

    // Stop on the first return to stable paper, not the furthest dark pixel.
    let is_paper =
        |d| gap(row.lit[index(d)], paper) <= 0.075 && gap(row.raw[index(d)], raw_paper) < 0.045;
    let depth = (1..=cap).find(|&d| (d..d + 3 * unit).all(is_paper))?;
    if let Some(repair) = mask_seam(row, depth, unit) {
        return Some(repair);
    }

    let outside = mean(0..depth.min(unit), &index, row.raw);
    let contrast = luminance(raw_paper) - luminance(outside);
    if contrast <= 0.045 {
        return None;
    }

    if (0..depth).any(|d| {
        let pixel = row.raw[index(d)];
        let low = pixel.into_iter().fold(f32::INFINITY, f32::min);
        let high = pixel.into_iter().fold(f32::NEG_INFINITY, f32::max);
        luminance(pixel) > luminance(raw_paper) + 0.038 || high - low > 0.30
    }) {
        return None;
    }

    let mask_agrees = (0..depth).any(|d| !row.support[index(d)]);
    let anchor = backdrop.into_iter().flatten().any(|rgb| {
        let difference = gap(rgb, outside);
        difference < 0.12
            && difference + 0.04 < gap(rgb, raw_paper)
            && (mask_agrees || difference < 0.05)
    });
    Some(Repair::Spill(
        Spill {
            depth,
            paper,
            outside,
        },
        anchor,
    ))
}

fn mask_seam(row: EdgeRow<'_>, depth: usize, unit: usize) -> Option<Repair> {
    let index = |d| row.index(d);
    let reference = depth..depth + 4 * unit;
    if depth > 4 * unit
        || (0..depth).any(|d| row.support[index(d)])
        || reference.clone().any(|d| !row.support[index(d)])
    {
        return None;
    }

    let raw = mean(reference.clone(), &index, row.raw);
    let matches_paper = |d| gap(row.raw[index(d)], raw) <= 0.04;
    let mixed = (0..depth).take_while(|&d| !matches_paper(d)).count();
    if mixed > unit || mixed == depth || (mixed..depth).any(|d| !matches_paper(d)) {
        return None;
    }
    if (0..mixed).any(|d| {
        let pixel = row.raw[index(d)];
        gap(pixel, raw) > 0.115 || pixel.into_iter().zip(raw).any(|(a, b)| a > b + 0.025)
    }) {
        return None;
    }

    // These pixels already look like the neighboring paper before illumination
    // correction. Transfer its gain rather than replacing the source texture.
    let lit = mean(reference, &index, row.lit);
    let gain = std::array::from_fn(|c| srgb_to_linear(lit[c]) / srgb_to_linear(raw[c]).max(1e-6));
    Some(Repair::MaskSeam {
        depth,
        gain,
        paper: lit,
        mixed,
    })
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

    #[test]
    fn thin_spill_is_followed_when_a_run_of_backing_samples_is_missing() {
        let (w, h) = (800, 1200);
        let mut raw = vec![[0.65; 3]; w * h];
        let mut lit = vec![[0.96; 3]; w * h];
        let mut support = vec![true; w * h];
        let mut backdrop = backing(w, h, [0.20, 0.22, 0.24]);
        for (y, samples) in backdrop[0].iter_mut().enumerate().take(980).skip(180) {
            let depth = 3 + y / 310;
            let start = y * w;
            let end = (y + 1) * w;
            raw[start..start + depth].fill([0.20, 0.22, 0.24]);
            lit[start..start + depth].fill([0.28, 0.30, 0.32]);

            if (540..558).contains(&y) {
                *samples = [None; 2];
            } else {
                support[start..start + depth].fill(false);
            }

            // A thin printed rule on the opposite edge is not the same
            // color as the object behind it and has no supporting anchors.
            raw[end - 3..end].fill([0.22, 0.30, 0.60]);
            lit[end - 3..end].fill([0.24, 0.33, 0.62]);
        }

        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        for y in 540..558 {
            let start = y * w;
            assert!(changed[start..start + 4].iter().all(|&value| value));
            assert!(gap(lit[start], [0.96; 3]) < 1e-5);
        }
        assert_eq!(lit[550 * w + w - 1], [0.24, 0.33, 0.62]);
    }

    #[test]
    fn repairs_an_illumination_mask_seam_without_flattening_the_paper_texture() {
        let (w, h) = (800, 1200);
        let mut raw = vec![[0.57; 3]; w * h];
        let mut lit = vec![[0.95; 3]; w * h];
        let mut support = vec![true; w * h];
        let backdrop = SIDES.map(|side| vec![[None; 2]; side.dimensions(w, h).0]);
        for y in 640..680 {
            let start = y * w;
            raw[start] = [0.55; 3];
            raw[start + 1] = [0.56; 3];
            lit[start..start + 2].copy_from_slice(&raw[start..start + 2]);
            support[start..start + 2].fill(false);
        }

        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        assert_eq!(changed.into_iter().filter(|&value| value).count(), 80);
        let row = &lit[650 * w..650 * w + 3];
        assert!(row[0][0] > 0.90 && row[1][0] > row[0][0]);
        assert_eq!(row[2], [0.95; 3]);
    }
}
