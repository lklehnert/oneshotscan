//! Replace corroborated edge spill with nearby corrected paper, not a crop.

mod margin;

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

type Backdrop = [Vec<Exterior>; 4];
const SIDES: [Side; 4] = [Side::Left, Side::Right, Side::Top, Side::Bottom];

#[derive(Clone, Copy, Default)]
pub(crate) struct Exterior {
    masked: [Option<Rgb>; 2],
    near: Option<Rgb>,
    closer: Option<Rgb>,
}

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

                let probe = |fraction, check_mask: bool| {
                    let point = [x + fraction * (x - xi), y + fraction * (y - yi)];
                    let taps = Bilinear::at(point, sw, sh);
                    let outside =
                        taps.inside && (!check_mask || taps.sample(|i| f64::from(mask[i])) < 185.0);
                    outside.then(|| {
                        std::array::from_fn(|c| taps.sample(|i| f64::from(pixels[i][c])) as f32)
                    })
                };

                Exterior {
                    masked: [probe(0.55, true), probe(1.1, true)],
                    near: probe(0.18, false),
                    closer: probe(0.065, false),
                }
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
            .map(|(line, sample)| {
                let [Some(near), Some(far)] = sample.masked else {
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

        follow_optical_edge(samples, row, &mut anchors, band, unit, &mut edits);
        follow_paper_seam(row, &mut anchors, band, unit, &mut edits);
        follow_thin_edge(samples, row, &mut anchors, thickness, unit, &mut edits);
        follow_mixed_edge(samples, row, &anchors, thickness, unit, &mut edits);
    }

    let mut cleaned = vec![false; corrected.len()];
    for (index, paper) in edits {
        corrected[index] = paper;
        cleaned[index] = true;
    }
    margin::finish(raw, support, corrected, backdrop, w, h, &mut cleaned);
    cleaned
}

fn follow_mixed_edge<'a>(
    backdrop: &[Exterior],
    row: impl Fn(usize) -> EdgeRow<'a>,
    anchors: &[Option<Spill>],
    thickness: usize,
    unit: usize,
    edits: &mut Vec<(usize, Rgb)>,
) {
    let cap = (thickness * 6).div_ceil(1000).max(5 * unit);
    let candidates: Vec<_> = backdrop
        .iter()
        .enumerate()
        .map(|(line, exterior)| {
            let row = row(line);
            exterior
                .near
                .and_then(|backing| mixed_spill(row, backing, cap, unit, false))
                .or_else(|| {
                    // A colored mark on a backing sheet may end before the
                    // normal exterior probe. Check the closer sample for a
                    // narrow fringe with a strong color signature.
                    [exterior.closer, exterior.near]
                        .into_iter()
                        .flatten()
                        .find_map(|backing| mixed_spill(row, backing, 3 * unit, unit, true))
                })
        })
        .collect();

    // Resampling can smear the silhouette across a few pixels. Require the
    // same exterior-to-paper transition over several neighboring rays.
    let radius = (candidates.len() / 180).max(4);
    for (line, candidate) in candidates.iter().enumerate() {
        let Some(spill) = candidate else { continue };
        if anchors[line].is_some() {
            continue;
        }

        let start = line.saturating_sub(radius);
        let end = (line + radius + 1).min(candidates.len());
        let agrees = |other: &&Option<Spill>| {
            other.is_some_and(|other| {
                spill.depth.abs_diff(other.depth) <= 2 * unit
                    && gap(spill.outside, other.outside) < 0.13
            })
        };
        let before = candidates[start..line].iter().filter(agrees).count();
        let after = candidates[line + 1..end].iter().filter(agrees).count();
        if before + after < radius || before.min(after) < radius / 3 {
            continue;
        }

        let row = row(line);
        for depth in 0..spill.depth {
            edits.push((row.index(depth), spill.paper));
        }
    }
}

fn mixed_spill(
    row: EdgeRow<'_>,
    outside: Rgb,
    cap: usize,
    unit: usize,
    narrow: bool,
) -> Option<Spill> {
    let index = |depth| row.index(depth);
    // Measure clean paper past the transition, not its antialiased tail.
    let reference = cap + 3 * unit..cap + 6 * unit;
    let raw_paper = mean(reference.clone(), &index, row.raw);
    let paper = mean(reference.clone(), &index, row.lit);
    let [pr, pg, pb] = paper;
    if pr.min(pg).min(pb) < 0.81
        || pr.max(pg).max(pb) - pr.min(pg).min(pb) > 0.11
        || gap(outside, raw_paper) < 0.12
        || reference
            .clone()
            .any(|d| !row.support[index(d)] || gap(row.raw[index(d)], raw_paper) > 0.042)
    {
        return None;
    }

    // Use the observed backing color, not simply a dark-to-light gradient:
    // printed rules, colored trim and shadows need not mix toward it.
    let direction: Rgb = std::array::from_fn(|c| outside[c] - raw_paper[c]);
    let magnitude = direction.iter().map(|d| d * d).sum::<f32>();
    let chroma = direction.into_iter().fold(f32::MIN, f32::max)
        - direction.into_iter().fold(f32::MAX, f32::min);
    let minimum_chroma = if narrow { 0.14 } else { 0.095 };
    if chroma < minimum_chroma {
        return None;
    }

    let mixture = |depth| {
        let pixel = row.raw[index(depth)];
        let fraction = (0..3)
            .map(|c| (pixel[c] - raw_paper[c]) * direction[c])
            .sum::<f32>()
            / magnitude;
        let predicted = std::array::from_fn(|c| raw_paper[c] + fraction * direction[c]);
        (fraction, gap(pixel, predicted))
    };
    let cast = |depth| {
        let color = row.lit[index(depth)];
        let delta: Rgb = std::array::from_fn(|c| color[c] - paper[c]);
        delta.into_iter().fold(f32::MIN, f32::max) - delta.into_iter().fold(f32::MAX, f32::min)
    };
    if narrow && (cast(0) < 0.065 || gap(row.lit[index(0)], paper) < 0.065) {
        return None;
    }

    let residual_limit = if narrow { 0.043 } else { 0.038 };
    let paper_limit = if narrow { 0.080 } else { 0.062 };
    let (initial, residual) = mixture(0);
    if !(0.21..=1.28).contains(&initial) || residual > residual_limit {
        return None;
    }

    let mut previous = initial;
    for depth in 1..=cap {
        let (fraction, residual) = mixture(depth);
        if residual > residual_limit || fraction > previous + 0.07 {
            return None;
        }

        let paper_fraction = if narrow { 0.10 } else { 0.13 };
        let still_colored = narrow && fraction > 0.015 && cast(depth) > 0.055;
        if fraction <= paper_fraction && !still_colored {
            let stable =
                (depth..depth + 3 * unit).all(|d| gap(row.lit[index(d)], paper) <= paper_limit);
            return stable.then_some(Spill {
                depth,
                paper,
                outside,
            });
        }

        previous = fraction;
    }

    None
}

fn follow_optical_edge<'a>(
    backdrop: &[Exterior],
    row: impl Fn(usize) -> EdgeRow<'a>,
    anchors: &mut [Option<Spill>],
    band: usize,
    unit: usize,
    edits: &mut Vec<(usize, Rgb)>,
) {
    let length = backdrop.len();
    let candidates: Vec<_> = backdrop
        .iter()
        .enumerate()
        .map(|(line, sample)| optical_spill(row(line), sample.near?, band, unit))
        .collect();

    // The mask may contain both sheets. In that case require a locally continuous
    // edge in the photo instead, not just a dark-to-light transition on one row.
    let radius = (length / 95).max(5);
    for (line, candidate) in candidates.iter().enumerate() {
        let Some(spill) = candidate else { continue };
        if anchors[line].is_some() {
            continue;
        }

        let agrees = |other: &&Option<Spill>| {
            other.is_some_and(|other| other.depth.abs_diff(spill.depth) <= 3 * unit)
        };
        let start = line.saturating_sub(radius);
        let end = (line + radius + 1).min(length);
        let before = candidates[start..line].iter().filter(agrees).count();
        let after = candidates[line + 1..end].iter().filter(agrees).count();
        if before < radius / 2 || after < radius / 2 {
            continue;
        }

        let row = row(line);
        for depth in 0..spill.depth {
            edits.push((row.index(depth), spill.paper));
        }
        anchors[line] = Some(*spill);
    }
}

fn optical_spill(row: EdgeRow<'_>, backing: Rgb, band: usize, unit: usize) -> Option<Spill> {
    let index = |depth| row.index(depth);
    let raw = |range| mean(range, &index, row.raw);
    let outside = raw(0..unit);
    if gap(outside, backing) > 0.075 {
        return None;
    }

    for edge in unit..band {
        // The entire strip up to the silhouette should look like the backing.
        // Stop once we pass a different surface rather than following an ink stroke.
        let outer = raw(edge.saturating_sub(2 * unit)..edge);
        if gap(outer, outside) > 0.085 || gap(outer, backing) > 0.09 {
            break;
        }

        let inside = edge + unit..edge + 4 * unit;
        let inner = raw(inside.clone());
        let step = gap(outer, inner);
        if step < 0.08
            || gap(backing, inner) < gap(backing, outer) + 0.06
            || gap(raw(edge - unit..edge), raw(edge..edge + unit)) < 0.40 * step
        {
            continue;
        }

        let paper = mean(inside.clone(), &index, row.lit);
        let low = paper.into_iter().fold(f32::INFINITY, f32::min);
        let high = paper.into_iter().fold(f32::NEG_INFINITY, f32::max);
        if low < 0.81
            || high - low > 0.13
            || inside.clone().any(|d| {
                !row.support[index(d)]
                    || gap(row.raw[index(d)], inner) > 0.045
                    || gap(row.lit[index(d)], paper) > 0.06
            })
        {
            continue;
        }

        // Include mixed pixels, but do not replace the first pure paper pixel.
        let depth = (edge..inside.start)
            .find(|&d| gap(row.raw[index(d)], inner) <= 0.025)
            .unwrap_or(inside.start);
        return Some(Spill {
            depth,
            paper,
            outside,
        });
    }

    None
}

fn follow_paper_seam<'a>(
    row: impl Fn(usize) -> EdgeRow<'a>,
    anchors: &mut [Option<Spill>],
    band: usize,
    unit: usize,
    edits: &mut Vec<(usize, Rgb)>,
) {
    // A shadow between two light sheets can look just like a printed rule.
    // Trace it only as a continuation of an already corroborated page edge.
    let min_depth = 5 * unit;
    let seeds: Vec<_> = anchors
        .iter()
        .map(|anchor| anchor.filter(|spill| spill.depth >= min_depth))
        .collect();
    if seeds.iter().all(Option::is_none) {
        return;
    }

    let candidates: Vec<Vec<_>> = (0..seeds.len())
        .map(|line| {
            (4 * unit..=band)
                .filter_map(|depth| paper_seam(row(line), depth, unit))
                .collect()
        })
        .collect();
    // The overlap can hide the shadow briefly, e.g. where the backing is printed.
    // Keep alternative depths until we know which ones agree with the trace.
    let radius = (seeds.len() / 50).max(8);
    let agrees = |a: Spill, b: Spill| a.depth.abs_diff(b.depth) <= 3 * unit;
    let mut trace = seeds.clone();

    for reverse in [false, true] {
        // Start each walk at trusted seeds, not at the other walk's guesses.
        let mut last = None::<(usize, Spill)>;
        for i in 0..seeds.len() {
            let line = if reverse { seeds.len() - 1 - i } else { i };
            if let Some(seed) = seeds[line] {
                last = Some((line, seed));
                continue;
            }

            let Some((previous, edge)) = last else {
                continue;
            };
            if line.abs_diff(previous) > radius {
                continue;
            }

            let start = line.saturating_sub(radius);
            let end = (line + radius + 1).min(seeds.len());
            let supported = |candidate| {
                let votes = (start..end)
                    .filter(|&neighbor| match seeds[neighbor] {
                        Some(seed) => agrees(candidate, seed),
                        None => candidates[neighbor]
                            .iter()
                            .any(|&(_, other)| agrees(candidate, other)),
                    })
                    .count();
                // Expect the same narrow transition on roughly half the nearby rows.
                votes * 5 >= (end - start) * 2
            };
            let Some(&(_, candidate)) = candidates[line]
                .iter()
                .filter(|&&(_, candidate)| agrees(edge, candidate) && supported(candidate))
                .max_by(|a, b| a.0.total_cmp(&b.0))
            else {
                continue;
            };

            trace[line].get_or_insert(candidate);
            last = Some((line, candidate));
        }
    }

    for (line, edge) in trace.into_iter().enumerate() {
        let Some(spill) = edge else { continue };
        if anchors[line].is_some() {
            continue;
        }

        for depth in 0..spill.depth {
            edits.push((row(line).index(depth), spill.paper));
        }
        anchors[line] = Some(spill);
    }
}

fn paper_seam(row: EdgeRow<'_>, depth: usize, unit: usize) -> Option<(f32, Spill)> {
    let index = |depth| row.index(depth);
    let raw = |range| mean(range, &index, row.raw);
    let shoulder = raw(depth.saturating_sub(6 * unit)..depth - 2 * unit);
    let shadow = raw(depth - unit..depth);
    let inner = raw(depth..depth + 3 * unit);
    let dip = luminance(shoulder).min(luminance(inner)) - luminance(shadow);
    if dip < 0.023 || gap(shoulder, inner) > 0.15 || gap(raw(depth..depth + unit), inner) > 0.04 {
        return None;
    }

    let reference = depth..depth + 4 * unit;
    let paper = mean(reference.clone(), &index, row.lit);
    let low = paper.into_iter().fold(f32::INFINITY, f32::min);
    let high = paper.into_iter().fold(f32::NEG_INFINITY, f32::max);
    if low < 0.81
        || high - low > 0.13
        || reference.into_iter().any(|d| {
            !row.support[index(d)]
                || gap(row.raw[index(d)], inner) > 0.06
                || gap(row.lit[index(d)], paper) > 0.07
        })
    {
        return None;
    }

    // Return to stable paper immediately after the narrow shadow.
    Some((
        dip,
        Spill {
            depth,
            paper,
            outside: shoulder,
        },
    ))
}

fn follow_thin_edge<'a>(
    backdrop: &[Exterior],
    row: impl Fn(usize) -> EdgeRow<'a>,
    anchors: &mut [Option<Spill>],
    thickness: usize,
    unit: usize,
    edits: &mut Vec<(usize, Rgb)>,
) {
    let cap = (thickness * 12).div_ceil(1000);
    let length = backdrop.len();
    let mut repairs = Vec::with_capacity(length);
    let mut seam_anchors = vec![None; length];
    for (line, sample) in backdrop.iter().enumerate() {
        let existing = anchors[line].is_some();
        let candidate = (!existing)
            .then(|| thin_repair(row(line), sample.masked, cap, unit))
            .flatten();
        if let Some(Repair::Spill(spill, true)) = candidate {
            anchors[line] = Some(spill);
        }
        if let Some(Repair::MaskSeam {
            depth, mixed: 0, ..
        }) = candidate
        {
            seam_anchors[line] = Some(depth);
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
                // A wider mask gap or mixed fringe must run alongside other
                // rows that already match exposed paper in the photo.
                if mixed > 0 || depth > 4 * unit {
                    let radius = (length / 65).max(4);
                    let start = line.saturating_sub(radius);
                    let end = (line + radius + 1).min(length);
                    if seam_anchors[start..end]
                        .iter()
                        .flatten()
                        .filter(|&&other| {
                            if mixed > 0 {
                                other <= 4 * unit
                            } else {
                                other > 4 * unit && other.abs_diff(depth) <= 3 * unit
                            }
                        })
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
    if depth > 7 * unit
        || (0..depth).any(|d| row.support[index(d)])
        || reference.clone().any(|d| !row.support[index(d)])
    {
        return None;
    }

    let raw = mean(reference.clone(), &index, row.raw);
    if depth > 4 * unit
        && (0..depth).any(|d| {
            let rgb = row.raw[index(d)];
            rgb.into_iter().fold(f32::NEG_INFINITY, f32::max)
                - rgb.into_iter().fold(f32::INFINITY, f32::min)
                > 0.06
        })
    {
        return None;
    }
    let matches_paper = |d| gap(row.raw[index(d)], raw) <= 0.04;
    let mixed = (0..depth).take_while(|&d| !matches_paper(d)).count();
    if mixed > unit
        || (mixed > 0 && depth > 4 * unit)
        || mixed == depth
        || (mixed..depth).any(|d| !matches_paper(d))
    {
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
        SIDES.map(|side| {
            vec![
                Exterior {
                    masked: [Some(color); 2],
                    near: None,
                    closer: None,
                };
                side.dimensions(w, h).0
            ]
        })
    }

    #[test]
    fn removes_a_soft_colored_silhouette_without_erasing_colored_trim() {
        let (w, h) = (800, 1000);
        let paper = [0.94; 3];
        let blue = [0.22, 0.41, 0.61];
        let warm = [0.61, 0.41, 0.22];
        let fractions = [0.58, 0.49, 0.35, 0.27, 0.15, 0.06, 0.02];
        let mut raw = vec![paper; w * h];
        let support = vec![true; w * h];
        let mut backdrop = SIDES.map(|side| vec![Exterior::default(); side.dimensions(w, h).0]);

        for line in 40..960 {
            let right = &mut backdrop[1][line];
            right.near = Some(blue);
            let left = &mut backdrop[0][line];
            // Same depth and contrast, but the exterior does not match the trim.
            left.near = Some(warm);

            for (depth, fraction) in fractions.into_iter().enumerate() {
                let mixed = std::array::from_fn(|c| paper[c] + fraction * (blue[c] - paper[c]));
                for side in [Side::Left, Side::Right] {
                    raw[side.index(line, depth, w, h)] = mixed;
                }
            }
        }

        let mut lit = raw.clone();
        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        for line in 55..945 {
            for depth in 0..w {
                let pixel = Side::Right.index(line, depth, w, h);
                assert_eq!(changed[pixel], depth < 5);
                assert!(gap(lit[pixel], if depth < 5 { paper } else { raw[pixel] }) < 1e-6);
            }
            for depth in 0..fractions.len() {
                let pixel = Side::Left.index(line, depth, w, h);
                assert!(!changed[pixel]);
                assert_eq!(lit[pixel], raw[pixel]);
            }
        }
    }

    #[test]
    fn checks_nearby_backing_for_a_short_colored_fringe() {
        let (w, h) = (800, 1000);
        let paper = [0.94; 3];
        let blue = [0.22, 0.41, 0.61];
        let mut raw = vec![paper; w * h];
        let support = vec![true; w * h];
        let mut backdrop = SIDES.map(|side| vec![Exterior::default(); side.dimensions(w, h).0]);
        for x in 150..620 {
            backdrop[2][x].near = Some(paper);
            backdrop[2][x].closer = Some(blue);

            for (depth, fraction) in [0.51, 0.29, 0.08].into_iter().enumerate() {
                let color = std::array::from_fn(|c| paper[c] + fraction * (blue[c] - paper[c]));
                for side in [Side::Top, Side::Bottom] {
                    raw[side.index(x, depth, w, h)] = color;
                }
            }
        }
        let mut output = raw.clone();
        let changed = clean(&raw, &support, &mut output, &backdrop, w, h);
        assert!(changed[400] && changed[w + 400]);
        assert!(!changed[2 * w + 400]);
        assert_eq!(
            output[Side::Bottom.index(400, 0, w, h)],
            raw[Side::Bottom.index(400, 0, w, h)]
        );
    }

    #[test]
    fn follows_a_backed_silhouette_even_when_the_mask_includes_both_sheets() {
        let (w, h) = (600, 800);
        let (paper, backing, ink) = ([0.93; 3], [0.72, 0.75, 0.78], [0.25; 3]);
        let mut raw = vec![paper; w * h];
        let support = vec![true; w * h];
        let mut backdrop = SIDES.map(|side| vec![Exterior::default(); side.dimensions(w, h).0]);
        for y in 40..760 {
            let depth = 11 + (y / 100) % 4;
            let i = y * w;
            raw[i..i + depth - 1].fill(backing);
            raw[i + depth - 1] = [0.84; 3];
            raw[i + 44..i + 48].fill(ink);
            backdrop[0][y].near = Some(backing);

            // A printed rule on the opposite edge does not continue into the
            // photo's exterior. On the first side, only one late row matches.
            raw[i + w - depth..i + w].fill(ink);
            backdrop[1][y].near = Some(if y == 400 { ink } else { paper });
        }

        let mut lit = raw.clone();
        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        for y in 60..740 {
            let depth = 11 + (y / 100) % 4;
            let i = y * w;
            assert!(changed[i..i + depth].iter().all(|&changed| changed));
            assert_eq!(lit[i..i + depth], raw[i + depth..i + 2 * depth]);
            assert_eq!(lit[i + depth..i + w], raw[i + depth..i + w]);
            assert!(!changed[i + depth..i + w].iter().any(|&changed| changed));
        }
    }

    #[test]
    fn follows_a_faint_overlap_past_a_gap_without_erasing_a_printed_rule() {
        let (w, h) = (800, 1000);
        let (paper, light_backing, dark_backing) = ([0.91; 3], [0.89; 3], [0.70; 3]);
        let mut raw = vec![paper; w * h];
        let support = vec![true; w * h];
        let mut backdrop = SIDES.map(|side| vec![Exterior::default(); side.dimensions(w, h).0]);
        let at = |x, depth| Side::Bottom.index(x, depth, w, h);
        let seam_depth = |x| 15 + x / 50;

        for x in 40..760 {
            let depth = seam_depth(x);
            let anchored = x < 170;
            if anchored {
                backdrop[3][x].near = Some(dark_backing);
            }

            if !(350..362).contains(&x) {
                let backing = if anchored {
                    dark_backing
                } else {
                    light_backing
                };
                for d in 0..depth {
                    raw[at(x, d)] = backing;
                }
                if !anchored {
                    raw[at(x, depth - 1)] = [0.86; 3];
                }
            }

            // This rule produces a much stronger signal than the overlap's
            // shadow. An equally plausible rule on the top has no edge seed.
            raw[at(x, depth + 10)] = [0.38; 3];
            raw[Side::Top.index(x, 17, w, h)] = [0.38; 3];
        }

        let mut lit = raw.clone();
        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        for x in [220, 340, 380, 520, 670] {
            let depth = seam_depth(x);
            assert!((0..depth).all(|d| changed[at(x, d)] && lit[at(x, d)] == paper));
            assert!((depth..h).all(|d| !changed[at(x, d)] && lit[at(x, d)] == raw[at(x, d)]));
        }
        assert!((350..362).all(|x| (0..h).all(|d| !changed[at(x, d)])));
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
                samples.masked = [None; 2];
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
        let backdrop = SIDES.map(|side| vec![Exterior::default(); side.dimensions(w, h).0]);
        for y in 640..680 {
            let start = y * w;
            raw[start] = [0.55; 3];
            raw[start + 1] = [0.56; 3];
            let depth = if y < 660 { 2 } else { 6 };
            lit[start..start + depth].copy_from_slice(&raw[start..start + depth]);
            support[start..start + depth].fill(false);
        }

        let changed = clean(&raw, &support, &mut lit, &backdrop, w, h);
        assert_eq!(changed.into_iter().filter(|&value| value).count(), 160);
        for y in [650, 670] {
            let row = &lit[y * w..y * w + 7];
            assert!(row[0][0] > 0.90 && row[1][0] > row[0][0]);
            assert_eq!(row[6], [0.95; 3]);
        }
    }
}
