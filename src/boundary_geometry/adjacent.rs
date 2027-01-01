//! Follow the side edges after recovering an end of the page from its backing.

use super::{Grid, Line, Luminance, Side, Xy, advance, apply, dot, junctions, subtract, trace};
use crate::raster::unit_position;

const SAMPLES: usize = 385;

pub(super) fn refine(grid: &Grid, photo: &Luminance<'_>, unit: f64, sides: [bool; 2]) -> Grid {
    let mut result = grid.clone();
    for (side, expanded) in [Side::Left, Side::Right].into_iter().zip(sides) {
        if !expanded {
            continue;
        }
        let Some(offsets) = measure(grid, photo, unit, side) else {
            continue;
        };
        let dense = (result.height == grid.height).then(|| subdivide(grid));
        let candidate = apply(
            dense.as_ref().unwrap_or(&result),
            side,
            0.084,
            |along, _, _| {
                let index = along * (SAMPLES - 1) as f64;
                let i = (index as usize).min(SAMPLES - 2);
                let t = index - i as f64;
                offsets[i] * (1.0 - t) + offsets[i + 1] * t
            },
        );
        if candidate.validate().is_ok() {
            result = candidate;
        }
    }
    junctions::refine_recovered_corners(&result, photo, unit, sides).unwrap_or(result)
}

fn subdivide(grid: &Grid) -> Grid {
    let height = 2 * grid.height - 1;
    Grid {
        width: grid.width,
        height,
        points: (0..height)
            .flat_map(|y| {
                (0..grid.width).map(move |x| {
                    grid.sample(unit_position(x, grid.width), unit_position(y, height))
                })
            })
            .collect(),
    }
}

fn measure(grid: &Grid, photo: &Luminance<'_>, unit: f64, side: Side) -> Option<Vec<f64>> {
    let rays: [_; SAMPLES] = std::array::from_fn(|i| side.ray(grid, unit_position(i, SAMPLES)));
    let samples = std::array::from_fn::<_, SAMPLES, _>(|i| {
        let (edge, inward, _) = rays[i];
        let tangent = subtract(
            rays[(i + 3).min(SAMPLES - 1)].0,
            rays[i.saturating_sub(3)].0,
        );
        let tangent = tangent.map(|t| t / tangent[0].hypot(tangent[1]));
        trace::sample_junction(photo, edge, inward, unit, 17, |position, cross_step| {
            let a = trace::rgb(photo, advance(position, tangent, -unit));
            let b = trace::rgb(photo, advance(position, tangent, unit));
            a.zip(b).is_some_and(|(a, b)| {
                let along = (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
                along <= (0.32 * cross_step + 0.013).powi(2)
            })
        })
    });
    let mut offsets = std::array::from_fn::<_, SAMPLES, _>(|i| {
        let at = samples[i]?;
        // A seam can be confused with the edge of a backing sheet at one
        // probe. Keep only offsets supported by neighboring rays.
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(SAMPLES - 1);
        let support = samples[lo..=hi]
            .iter()
            .flatten()
            .filter(|&&other| (at - other).abs() <= 2.7 * unit)
            .count();
        (support >= 3).then_some(at)
    });
    let supported: Vec<_> = (0..SAMPLES).filter(|&i| offsets[i].is_some()).collect();
    if supported.len() < 7 * SAMPLES / 10 {
        return None;
    }
    if let Some((lo, hi, line)) = backed_edge(&rays, &samples, &offsets, unit) {
        fill(&rays, &mut offsets, lo, hi, line);
        for i in [lo, hi] {
            offsets[i] = Some(line.offset(rays[i].0, rays[i].1));
        }
    }
    let supported: Vec<_> = (0..SAMPLES).filter(|&i| offsets[i].is_some()).collect();
    for endpoints in supported.windows(2) {
        let (lo, hi) = (endpoints[0], endpoints[1]);
        let a = offsets[lo]?;
        let b = offsets[hi]?;
        if hi - lo <= 5 && (a - b).abs() <= 4.0 * unit {
            for (i, offset) in offsets.iter_mut().enumerate().take(hi).skip(lo + 1) {
                *offset = Some(a + (b - a) * (i - lo) as f64 / (hi - lo) as f64);
            }
        } else if hi - lo <= SAMPLES / 6 {
            bridge(&rays, &mut offsets, lo, hi, unit);
        }
    }
    let last = SAMPLES - 1;
    let measured = (0..SAMPLES)
        .map(|i| {
            let taper = (i.min(last - i) as f64 / 7.0).min(1.0);
            let previous = i.saturating_sub(1);
            let next = (i + 1).min(last);
            // Centered positions preserve changes in tangent at a fold.
            let neighbors = &offsets[previous..=next];
            let n = neighbors.iter().flatten().count();
            if n == 0 {
                return 0.0;
            }
            taper * (neighbors.iter().flatten().sum::<f64>() / n as f64 + 0.45 * unit)
        })
        .collect();
    Some(measured)
}

fn backed_edge(
    rays: &[(Xy, Xy, f64); SAMPLES],
    samples: &[Option<f64>; SAMPLES],
    offsets: &[Option<f64>; SAMPLES],
    unit: f64,
) -> Option<(usize, usize, Line)> {
    let point = |i: usize| samples[i].map(|d| advance(rays[i].0, rays[i].1, d));
    let mut best = None;
    let mut best_score = 0.0;
    for (lo, &start) in samples.iter().enumerate() {
        if start.is_none() {
            continue;
        }
        let a = point(lo)?;
        for hi in lo + SAMPLES / 13..(lo + SAMPLES / 5).min(SAMPLES) {
            let Some(b) = point(hi) else { continue };
            let (mut blank, mut sections) = (0, [0; 3]);
            let mut score = 0.0;
            let line = Line::through(a, b);
            for (i, offset) in offsets.iter().enumerate().take(hi + 1).skip(lo) {
                blank += usize::from(offset.is_none());
                if let Some(p) = point(i) {
                    let error = line.distance(p).abs() / (3.2 * unit);
                    if error < 1.0 {
                        sections[((i - lo) * 3 / (hi - lo + 1)).min(2)] += 1;
                        score += 1.0 - error;
                    }
                }
            }
            // A strip over a similar background often has only intermittent
            // contrast. Three separated runs must agree on the front edge
            // before a line can replace the intervening uncertain samples.
            if blank * 3 >= hi - lo
                && sections.into_iter().all(|n| n >= 2)
                && score > best_score
                && bounded(&rays[lo..=hi], line, 33.0 * unit)
            {
                best_score = score;
                best = Some((lo, hi, line));
            }
        }
    }
    best
}

fn bridge(
    rays: &[(Xy, Xy, f64); SAMPLES],
    offsets: &mut [Option<f64>; SAMPLES],
    lo: usize,
    hi: usize,
    unit: f64,
) {
    let point = |i: usize| offsets[i].map(|d| advance(rays[i].0, rays[i].1, d));
    let arm = |end: usize, outside: std::ops::Range<usize>| {
        let anchor = point(end)?;
        let supporting: Vec<_> = outside.filter_map(point).collect();
        if supporting.len() < 5 {
            return None;
        }
        let mean = supporting
            .iter()
            .fold([0.0; 2], |sum, &[x, y]| [sum[0] + x, sum[1] + y])
            .map(|p| p / supporting.len() as f64);
        Some((anchor, mean))
    };
    let Some(((a, left), (b, right))) =
        arm(lo, lo.saturating_sub(10)..lo).zip(arm(hi, hi + 1..(hi + 11).min(SAMPLES)))
    else {
        return;
    };
    let line = Line::through(a, b);
    // Both visible arms must lead into the gap with a compatible tangent.
    // This prevents a straight bridge across a hidden corner or fold.
    for direction in [subtract(a, left), subtract(right, b)] {
        if dot(line.normal, direction).abs() > 0.34 * direction[0].hypot(direction[1]) {
            return;
        }
    }
    if bounded(&rays[lo + 1..hi], line, 24.0 * unit) {
        fill(rays, offsets, lo, hi, line);
    }
}

fn bounded(section: &[(Xy, Xy, f64)], line: Line, limit: f64) -> bool {
    section.iter().all(|&(edge, inward, _)| {
        dot(line.normal, inward).abs() >= 0.44 && line.offset(edge, inward).abs() <= limit
    })
}

fn fill(
    rays: &[(Xy, Xy, f64); SAMPLES],
    offsets: &mut [Option<f64>; SAMPLES],
    lo: usize,
    hi: usize,
    line: Line,
) {
    for (offset, &(edge, inward, _)) in offsets[lo + 1..hi].iter_mut().zip(&rays[lo + 1..hi]) {
        *offset = Some(line.offset(edge, inward));
    }
}
