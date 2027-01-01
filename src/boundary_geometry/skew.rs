//! Recover a page edge when the model bridges onto the backing at one end.

use super::{
    Candidate, Grid, Line, Luminance, PROBES, Probe, QUARTER, Side, advance, candidates, dot,
};
use crate::raster::unit_position;

const RADIUS: usize = 115;

pub(super) fn refine(grid: &Grid, photo: &Luminance<'_>, side: Side, unit: f64) -> Option<Grid> {
    let probes: [_; PROBES] = std::array::from_fn(|i| {
        let (edge, inward, _) = side.ray(grid, position(i));
        Probe {
            edge,
            inward,
            peaks: candidates(photo, edge, inward, unit, RADIUS, 14)
                .into_iter()
                .filter(|peak| clean_step(photo, peak, inward, unit))
                .collect(),
        }
    });
    let first = probes[..QUARTER / 2].iter().step_by(2).flat_map(exposed);
    let last = probes[PROBES - QUARTER / 2..]
        .iter()
        .step_by(2)
        .flat_map(exposed);
    let tolerance = 5.5 * unit;
    let mut best = None;
    let mut best_score = 0.0;
    for start in first {
        for end in last.clone() {
            let line = Line::through(start.at, end.at);
            let ends = [0.0, 1.0].map(|along| {
                let (edge, inward, thickness) = side.ray(grid, along);
                let offset = line.offset(edge, inward);
                (offset, offset / thickness)
            });
            // A correction of this size needs evidence of both a clipped
            // corner and a corner on the backing, as opposed to a printed rule.
            let clipped = ends
                .iter()
                .any(|&(offset, depth)| offset <= -12.0 * unit && (-0.085..0.0).contains(&depth));
            let backing = ends
                .iter()
                .any(|&(offset, depth)| offset >= 20.0 * unit && (0.025..=0.10).contains(&depth));
            if !clipped || !backing {
                continue;
            }
            let mut score = 0.0;
            let supported = probes.chunks_exact(QUARTER).all(|quarter| {
                let mut votes = 0;
                let mut original = 0;
                for probe in quarter {
                    if dot(line.normal, probe.inward).abs() < 0.55 {
                        return false;
                    }
                    let distance = line.offset(probe.edge, probe.inward);
                    let support = matching_peak(probe, line, tolerance).map_or(0.0, |p| p.0);
                    votes += usize::from(support >= 0.22);
                    original += usize::from(
                        distance.abs() > 2.0 * tolerance
                            && probe.has_edge_at(probe.edge, 3.0 * unit, |p| {
                                p.sustained && p.contrast >= 0.5
                            }),
                    );
                    score += support;
                }
                votes >= QUARTER / 3 && original < QUARTER / 2
            });
            if supported && score > best_score {
                best = Some(line);
                best_score = score;
            }
        }
    }
    let line = best?;
    let residuals = probes.each_ref().map(|probe| {
        let (support, distance) = matching_peak(probe, line, tolerance)?;
        (support >= 0.25 && distance.abs() <= 0.6 * tolerance).then_some((support, distance))
    });
    let mut result = grid.clone();
    for x in 0..grid.width {
        let along = unit_position(x, grid.width);
        let (edge, inward, thickness) = side.ray(grid, along);
        // Keep shallow curvature where it is visible. Across ambiguous
        // stretches on the backing, fall back to the supported line.
        let (residual, weight) =
            residuals
                .iter()
                .enumerate()
                .fold((0.0, 0.0), |(sum, weight), (i, peak)| {
                    let Some((support, residual)) = peak else {
                        return (sum, weight);
                    };
                    let w = (1.0 - (position(i) - along).abs() / 0.065).max(0.0) * support;
                    (sum + w * residual, weight + w)
                });
        let correction = residual / weight.max(1.0);
        let depth =
            (line.offset(edge, inward) + correction / dot(line.normal, inward) + 2.0 * unit)
                / thickness;
        // Taper the crop quickly so the change mostly affects blank paper.
        // The lower bound keeps source depth increasing at the boundary.
        let margin = (2.35 * depth).clamp(0.13, 0.26);
        for j in 0..grid.height {
            let v = unit_position(j, grid.height);
            if v >= margin {
                break;
            }
            let t = 1.0 - v / margin;
            let source_depth = v + depth * t * t;
            let point = if source_depth < 0.0 {
                advance(edge, inward, source_depth * thickness)
            } else {
                let [u, v] = side.coordinates(along, source_depth);
                grid.sample(u, v)
            };
            let y = if matches!(side, Side::Top) {
                j
            } else {
                grid.height - 1 - j
            };
            result.points[y * grid.width + x] = point;
        }
    }
    result.validate().ok()?;
    Some(result)
}

fn position(i: usize) -> f64 {
    0.02 + 0.96 * unit_position(i, PROBES)
}

fn clean_step(photo: &Luminance<'_>, peak: &Candidate, inward: super::Xy, unit: f64) -> bool {
    if !peak.sustained {
        return false;
    }
    let sample = |d| photo.at(advance(peak.at, inward, d * unit));
    let summarize = |a, b, c| {
        let (a, b, c): (f64, f64, f64) = (sample(a)?, sample(b)?, sample(c)?);
        Some(((a + b + c) / 3.0, a.max(b).max(c) - a.min(b).min(c)))
    };
    let Some(((outer, outer_range), (inner, inner_range))) =
        summarize(-9.0, -6.0, -3.0).zip(summarize(3.0, 6.0, 9.0))
    else {
        return false;
    };
    // Ink can yield a strong response on one pair of taps. The wider
    // bands must each have a steady tone and maintain the same contrast.
    let contrast = if peak.lighter_inside {
        inner - outer
    } else {
        outer - inner
    };
    outer_range < 0.085 && inner_range < 0.065 && contrast >= 0.027
}

fn matching_peak(probe: &Probe, line: Line, tolerance: f64) -> Option<(f64, f64)> {
    probe
        .peaks
        .iter()
        .map(|p| {
            let distance = line.distance(p.at);
            let support = (1.0 - (distance / tolerance).powi(2)).max(0.0) * p.contrast;
            (support, distance)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
}

fn exposed(probe: &Probe) -> impl Iterator<Item = &Candidate> + Clone {
    probe.peaks.iter().filter(|peak| peak.contrast >= 0.40)
}
