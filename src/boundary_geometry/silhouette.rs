//! Recover the tips of a sharp fold where both ends of the sheet are visible.

use super::{Grid, Line, Luminance, Side, Xy, advance, apply, unit_position};

const SAMPLES: usize = 193;
const START: f64 = 0.015;
const SPAN: f64 = 1.0 - 2.0 * START;

struct Edge {
    offsets: Vec<f64>,
    unit: f64,
}

impl Edge {
    fn at(&self, along: f64) -> f64 {
        let p = ((along - START) / SPAN).clamp(0.0, 1.0) * (SAMPLES - 1) as f64;
        let i = (p as usize).min(SAMPLES - 2);
        let t = p - i as f64;
        // A small inset keeps the pixel footprint on the paper.
        ((1.0 - t) * self.offsets[i] + t * self.offsets[i + 1] + 2.0) * self.unit
    }

    fn tip(&self) -> Option<usize> {
        (10..SAMPLES - 10)
            .filter_map(|i| {
                let left = self.offsets[i - 10..i - 7].iter().sum::<f64>() / 3.0;
                let right = self.offsets[i + 8..i + 11].iter().sum::<f64>() / 3.0;
                let prominence = left.min(right) - self.offsets[i];
                (self.offsets[i] < -7.0 && prominence >= 5.0).then_some((i, prominence))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }
}

pub(super) fn refine(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
) -> Option<(Grid, super::VisibleEdges)> {
    let sides = [Side::Top, Side::Bottom, Side::Left, Side::Right];
    let traces = sides.map(|side| trace(grid, photo, side, unit));
    let agreeing = |a: usize, b: usize| {
        let tips = traces[a]
            .as_ref()
            .and_then(Edge::tip)
            .zip(traces[b].as_ref().and_then(Edge::tip));
        tips.is_some_and(|(a, b)| a.abs_diff(b) <= SAMPLES / 20)
    };
    let top_bottom = agreeing(0, 1);
    let left_right = agreeing(2, 3);
    let paired = [top_bottom, top_bottom, left_right, left_right];
    if !top_bottom && !left_right {
        return None;
    }

    // The learned grid can span the tip with a single cell. Add nodes before
    // applying the measured contour so the edge can actually turn there.
    let width = 4 * (grid.width - 1) + 1;
    let height = 4 * (grid.height - 1) + 1;
    let mut result = Grid {
        width,
        height,
        points: (0..height)
            .flat_map(|y| {
                (0..width)
                    .map(move |x| grid.sample(unit_position(x, width), unit_position(y, height)))
            })
            .collect(),
    };
    let mut visible = paired;
    for (i, (side, trace)) in sides.into_iter().zip(&traces).enumerate() {
        if let Some(trace) = trace.as_ref().filter(|_| paired[i]) {
            result = apply(&result, side, 0.075, |along, _, _| trace.at(along));
        }
    }

    for (i, (side, trace)) in sides.into_iter().zip(traces).enumerate() {
        if paired[i] {
            continue;
        }
        let overlap = [false, true].into_iter().find_map(|reverse| {
            covered_corner(&result, photo, side, unit, reverse).map(|line| (line, reverse))
        });
        if let Some((line, reverse)) = overlap {
            let refined = apply(&result, side, 0.075, |along, edge, inward| {
                let from_corner = if reverse { 1.0 - along } else { along };
                let fade = ((0.32 - from_corner) / 0.08).clamp(0.0, 1.0);
                let offset = line.offset(edge, inward).clamp(0.0, 16.0 * unit);
                fade * fade * (3.0 - 2.0 * fade) * offset
            });
            if refined.validate().is_ok() {
                result = refined;
            }
        } else if let Some(trace) = trace {
            // A continuous silhouette may still trace the backing where
            // the front sheet starts a few pixels farther in at a corner.
            let disagrees = [0.010, 0.990].into_iter().any(|along| {
                let (edge, inward, _) = side.ray(&result, along);
                exterior_peak(photo, edge, inward, unit, 16)
                    .is_some_and(|d| d * unit - trace.at(along) > 6.0 * unit)
            });
            if !disagrees {
                result = apply(&result, side, 0.075, |along, _, _| trace.at(along));
                visible[i] = true;
            }
        }
    }

    result.validate().ok()?;
    Some((
        result,
        super::VisibleEdges {
            sides: visible,
            front_side: None,
        },
    ))
}

fn trace(grid: &Grid, photo: &Luminance<'_>, side: Side, unit: f64) -> Option<Edge> {
    let measured: Vec<_> = (0..SAMPLES)
        .filter_map(|i| {
            let (edge, inward, thickness) =
                side.ray(grid, START + SPAN * unit_position(i, SAMPLES));
            let radius = (0.047 * thickness / unit).min(35.0) as i32;
            exterior_peak(photo, edge, inward, unit, radius).map(|d| (i, d))
        })
        .collect();
    // A letter touching the paper edge can win one probe. Discard isolated
    // spikes before checking that the remaining measurements form one edge.
    let measured: Vec<_> = measured
        .iter()
        .copied()
        .enumerate()
        .filter_map(|(j, (i, offset))| {
            if j > 0 && j + 1 < measured.len() {
                let (left, a) = measured[j - 1];
                let (right, b) = measured[j + 1];
                if right - left == 2
                    && (a - b).abs() <= 5.0
                    && (a - offset).abs().min((b - offset).abs()) > 7.0
                {
                    return None;
                }
            }
            Some((i, offset))
        })
        .collect();
    if measured.len() < 4 * SAMPLES / 5
        || measured.first()?.0 > 4
        || measured.last()?.0 < SAMPLES - 5
        || measured.windows(2).any(|p| {
            let gap = p[1].0 - p[0].0;
            gap > 8 || (p[1].1 - p[0].1).abs() > 5.0 * gap as f64 + 2.0
        })
    {
        return None;
    }

    // Interpolate across small interruptions. A jump to a second sheet fails
    // the continuity check above and cannot become the new silhouette.
    let offsets = (0..SAMPLES)
        .map(|i| {
            let j = measured
                .partition_point(|p| p.0 < i)
                .clamp(1, measured.len() - 1);
            let (a, b) = (measured[j - 1], measured[j]);
            let t = ((i as f64 - a.0 as f64) / (b.0 - a.0) as f64).clamp(0.0, 1.0);
            (1.0 - t) * a.1 + t * b.1
        })
        .collect();
    Some(Edge { offsets, unit })
}

fn exterior_peak(
    photo: &Luminance<'_>,
    edge: Xy,
    inward: Xy,
    unit: f64,
    radius: i32,
) -> Option<f64> {
    let profile: Vec<_> = (-radius - 7..=radius + 7)
        .map(|d| photo.at(advance(edge, inward, f64::from(d) * unit)))
        .collect();
    let at = |i: i32| profile[(i + radius + 7) as usize];
    let evidence = |d: i32| {
        let dark = (at(d - 7)? + at(d - 4)? + at(d - 2)?) / 3.0;
        let paper = (at(d + 2)? + at(d + 4)? + at(d + 7)?) / 3.0;
        let sharpness = at(d + 1)? - at(d - 1)?;
        (dark < 0.19 && paper - dark >= 0.17 && sharpness >= 0.075)
            .then_some(sharpness + 0.20 * (paper - dark) - 0.0015 * f64::from(d.abs()))
    };
    (-radius..=radius)
        .filter_map(|d| Some((d, evidence(d)?)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(d, _)| f64::from(d))
}

fn covered_corner(
    grid: &Grid,
    photo: &Luminance<'_>,
    side: Side,
    unit: f64,
    reverse: bool,
) -> Option<Line> {
    let ray = |t| side.ray(grid, if reverse { 1.0 - t } else { t });
    let (corner, inward, _) = ray(0.010);
    let anchor = exterior_peak(photo, corner, inward, unit, 16)?;
    let anchor = advance(corner, inward, anchor * unit);
    let (far, inward, _) = ray(0.28);
    let probes: Vec<_> = (0..32)
        .map(|i| ray(0.035 + 0.245 * unit_position(i, 32)))
        .collect();

    // A small exposed corner can identify the front sheet. Follow a weak
    // seam only where it aligns with that corner and separates light paper
    // from a narrow strip of another sheet with dark background beyond it.
    (-7..=16)
        .filter_map(|offset| {
            let line = Line::through(anchor, advance(far, inward, f64::from(offset) * unit));
            let (mut votes, mut dark, mut score) = (0, 0, 0.0);
            let mut sections = [0; 4];
            for (i, &(edge, inward, _)) in probes.iter().enumerate() {
                let depth = line.offset(edge, inward);
                if !(-5.0 * unit..=16.0 * unit).contains(&depth) {
                    return None;
                }
                let sample = |d| photo.at(advance(edge, inward, depth + d * unit));
                let outside = (sample(-4.0)? + sample(-2.0)?) * 0.5;
                let inside = (sample(2.0)? + sample(3.0)?) * 0.5;
                if outside >= 0.24 && inside - outside >= 0.025 {
                    sections[i / 8] += 1;
                    votes += 1;
                    dark += usize::from(sample(-19.0).is_some_and(|v| v < 0.19));
                    score += (inside - outside).min(0.08);
                }
            }

            (votes >= 22 && dark * 2 >= votes && sections.into_iter().all(|n| n >= 4))
                .then_some((line, score))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(line, _)| line)
}
