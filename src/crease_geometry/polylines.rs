//! Refit the backward grid with mesh edges on the measured crease curves.

use std::{fs, path::Path};

use anyhow::{Context, Result, bail, ensure};
use opencv::core::Mat;
use opencv::prelude::MatTraitConst;
use serde::Serialize;

use super::glyph_scale::{self, Fold, GlyphMeasurement, GlyphScaleReview};
use crate::{
    boundary_geometry::registration::{self, ContourRegistration},
    geometry::Grid,
    raster::{Xy, unit_position},
    text_geometry::{PrintComparison, PrintEvidence},
};

const EPSILON: f64 = 1e-7;
const MAX_FOLDS: usize = 12;

pub(crate) struct Unfolded {
    pub grid: Grid,
    pub source_lines: Vec<Vec<Xy>>,
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    pub preserves_fold_angles: bool,
    chart_folds: Vec<[Xy; 2]>,
}

impl Unfolded {
    pub(crate) fn refine_print(
        &mut self,
        source: &Mat,
        width: usize,
        height: usize,
    ) -> Result<bool> {
        self.refine_print_near_folds(source, width, height, false)
    }

    fn refine_print_near_folds(
        &mut self,
        source: &Mat,
        width: usize,
        height: usize,
        allow_tangential_motion: bool,
    ) -> Result<bool> {
        let limit =
            |u, v, dv| fold_text_shift(&self.chart_folds, [u, v], dv, allow_tangential_motion);
        if crate::text_geometry::refine_fold_text(&mut self.grid, source, width, height, limit)? {
            return Ok(true);
        }
        super::panels::align_print_near_rows(
            &mut self.grid,
            source,
            [width, height],
            &self.rows,
            limit,
        )
    }
}

fn fold_text_shift(folds: &[[Xy; 2]], uv: Xy, dv: f64, allow_tangential_motion: bool) -> f64 {
    let mut nearest = f64::INFINITY;
    let mut vertical_clearance = f64::INFINITY;
    for &[a, b] in folds {
        let line = sub(b, a);
        let length_squared = dot(line, line);
        let t = (dot(sub(uv, a), line) / length_squared).clamp(0.0, 1.0);
        let offset = distance(uv, mix(a, b, t));
        nearest = nearest.min(offset);
        if allow_tangential_motion {
            // Text corrections move vertically. Limit the component that
            // crosses a crease, even if a different crease is closer.
            let normal_y = line[0].abs() / length_squared.sqrt();
            if normal_y > EPSILON {
                vertical_clearance = vertical_clearance.min(offset / normal_y);
            }
        } else {
            vertical_clearance = nearest;
        }
    }
    let fade = |t: f64| {
        let t = t.clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let weight = fade((vertical_clearance - 0.003) / 0.015) * fade((0.145 - nearest) / 0.045);
    weight * dv.clamp(-0.45 * vertical_clearance, 0.45 * vertical_clearance)
}

#[derive(Serialize)]
pub(crate) struct DetectedFoldReview {
    pub proposed: usize,
    pub accepted: usize,
    pub outcome: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub method: Option<&'static str>,
    pub print: Option<PrintComparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contour: Option<ContourRegistration>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub glyph_scale: Option<GlyphScaleReview>,
}

fn align_detected_print(
    grid: &Grid,
    lines: Vec<Vec<Xy>>,
    source: &Mat,
    [width, height]: [usize; 2],
) -> Result<Option<Unfolded>> {
    let (source_lines, chart_folds, rows) = print_guides(grid, lines);
    if chart_folds.is_empty() {
        return Ok(None);
    }
    let mut folds = Unfolded {
        grid: grid.clone(),
        source_lines,
        rows,
        columns: Vec::new(),
        preserves_fold_angles: false,
        chart_folds,
    };
    if !folds.refine_print_near_folds(source, width, height, true)? {
        return Ok(None);
    }
    // The lines guided the print correction, without imposing mesh edges.
    folds.rows.clear();
    Ok(Some(folds))
}

type PrintGuides = (Vec<Vec<Xy>>, Vec<[Xy; 2]>, Vec<usize>);

fn print_guides(grid: &Grid, lines: Vec<Vec<Xy>>) -> PrintGuides {
    let mut chart_folds = Vec::new();
    let mut rows = Vec::new();
    let mut source_lines = Vec::new();
    // Snap supported folds to the detected border for the panel-row fallback.
    // Other polylines can still constrain local text displacement.
    let lines = layout(grid, lines.clone()).map_or(lines, |(_, _, snapped)| snapped);
    for line in lines {
        let Ok(curve) = Curve::new(line.clone()) else {
            continue;
        };
        if !curve.is_simple() {
            continue;
        }
        let Some(samples) = chart_samples(grid, &curve, 9) else {
            continue;
        };
        let length: f64 = samples.windows(2).map(|p| distance(p[0], p[1])).sum();
        if length < 0.12 {
            continue;
        }
        chart_folds.extend(
            samples
                .windows(2)
                .filter_map(|p| (distance(p[0], p[1]) > EPSILON).then_some([p[0], p[1]])),
        );
        source_lines.push(line);
        let [first, last] = [samples[0][0], samples[samples.len() - 1][0]];
        let min_y = samples.iter().map(|p| p[1]).fold(1.0, f64::min);
        let max_y = samples.iter().map(|p| p[1]).fold(0.0, f64::max);
        if first.min(last) < 0.025 && first.max(last) > 0.975 && max_y - min_y < 0.06 {
            let center = chart_position(grid, &curve, true);
            rows.push((center * (grid.height - 1) as f64).round() as usize);
        }
    }
    rows.retain(|&row| row > 0 && row < grid.height - 1);
    rows.sort_unstable();
    rows.dedup();
    (source_lines, chart_folds, rows)
}

fn glyph_scale_folds(grid: &Grid, lines: &[Vec<Xy>]) -> Vec<Fold> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(line, points)| {
            let curve = Curve::new(points.clone()).ok()?;
            if !curve.is_simple() {
                return None;
            }
            let samples = chart_samples(grid, &curve, 21)?;
            let ([x0, _], [x1, _]) = (samples[0], *samples.last()?);
            if (x1 - x0).abs() < 0.60 {
                return None;
            }
            let [u, v]: Xy = std::array::from_fn(|i| {
                samples.iter().map(|p| p[i]).sum::<f64>() / samples.len() as f64
            });
            let numerator = samples.iter().map(|p| (p[0] - u) * (p[1] - v)).sum::<f64>();
            let denominator = samples.iter().map(|p| (p[0] - u).powi(2)).sum::<f64>();
            let slope = numerator / denominator;
            let center = v - slope * (u - 0.5);
            let half_width = samples
                .iter()
                .map(|p| (p[1] - center).abs())
                .fold(0.0, f64::max);
            (slope.abs() <= 0.05
                && (0.17..=0.83).contains(&center)
                && half_width <= 0.035
                && samples
                    .iter()
                    .all(|p| (p[1] - center - slope * (p[0] - 0.5)).abs() <= 0.025))
            .then_some(Fold {
                line,
                center,
                slope,
                half_width,
            })
        })
        .collect()
}

fn panel_scale_guides(grid: &Grid, lines: &[Vec<Xy>]) -> Vec<glyph_scale::panel_mesh::PanelFold> {
    lines
        .iter()
        .enumerate()
        .filter_map(|(line, points)| {
            let curve = Curve::new(points.clone()).ok()?;
            let samples: Vec<_> = (0..39)
                .filter_map(|i| {
                    let pos = curve.at(0.035 + 0.93 * unit_position(i, 39));
                    let index = grid
                        .points
                        .iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| distance(**a, pos).total_cmp(&distance(**b, pos)))?
                        .0;
                    let seed = [
                        unit_position(index % grid.width, grid.width),
                        unit_position(index / grid.width, grid.height),
                    ];
                    grid.unproject(pos, seed, 3.5)
                })
                .collect();
            let extent: Xy = std::array::from_fn(|axis| {
                let min = samples
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::INFINITY, f64::min);
                let max = samples
                    .iter()
                    .map(|p| p[axis])
                    .fold(f64::NEG_INFINITY, f64::max);
                max - min
            });
            if samples.len() < 16 {
                return None;
            }
            let axis = usize::from(extent[1] > extent[0]);
            if extent[axis] < 0.52 || extent[1 - axis] > 0.62 {
                return None;
            }
            let mean: Xy = std::array::from_fn(|i| {
                samples.iter().map(|p| p[i]).sum::<f64>() / (samples.len() as f64)
            });
            let xx = samples
                .iter()
                .map(|p| (p[axis] - mean[axis]).powi(2))
                .sum::<f64>();
            let xy = samples
                .iter()
                .map(|p| (p[axis] - mean[axis]) * (p[1 - axis] - mean[1 - axis]))
                .sum::<f64>();
            let slope = xy / xx;
            let center = mean[1 - axis] + slope * (0.5 - mean[axis]);
            let along = [
                samples.iter().map(|p| p[axis]).fold(1.0, f64::min),
                samples.iter().map(|p| p[axis]).fold(0.0, f64::max),
            ];
            Some(glyph_scale::panel_mesh::PanelFold {
                line,
                axis,
                center,
                slope,
                along,
            })
        })
        .collect()
}

pub(crate) fn review_detected(
    grid: &Grid,
    lines: Vec<Vec<Xy>>,
    source: &Mat,
    [width, height]: [usize; 2],
) -> Result<(Option<(Unfolded, bool)>, DetectedFoldReview)> {
    let evidence = PrintEvidence::read(grid, source, [width, height])?;
    let mut review = DetectedFoldReview {
        proposed: lines.len(),
        accepted: 0,
        outcome: "no usable fold geometry",
        method: None,
        print: None,
        contour: None,
        glyph_scale: None,
    };
    let single_lines = lines
        .iter()
        .filter(|_| lines.len() > 1)
        .map(|line| vec![line.clone()]);
    let mut best = None;
    let mut best_scored: Option<PrintComparison> = None;
    for candidate in std::iter::once(lines.clone()).chain(single_lines) {
        let refit = if let Ok(mut folds) = unfold(grid, candidate.clone()) {
            let aligned = folds.refine_print(source, width, height)?;
            Some((folds, aligned, "mesh refit"))
        } else {
            None
        };
        let print = align_detected_print(grid, candidate, source, [width, height])?
            .map(|folds| (folds, true, "print guided by folds"));
        for (folds, aligned, method) in [refit, print].into_iter().flatten() {
            review.outcome = "insufficient matching print";
            let Some(score) = evidence.compare(&folds.grid) else {
                continue;
            };
            if best_scored
                .is_none_or(|old| score.before_px - score.after_px > old.before_px - old.after_px)
            {
                best_scored = Some(score);
            }
            if let Some(gain) = score.improvement()
                && best.as_ref().is_none_or(|(old, _, _, _, _)| gain > *old)
            {
                best = Some((gain, folds, aligned, method, score));
            }
        }
    }

    if let Some((_, folds, aligned, method, print)) = best {
        review.accepted = folds.source_lines.len();
        review.outcome = "applied";
        review.method = Some(method);
        review.print = Some(print);
        return Ok((Some((folds, aligned)), review));
    }
    if let Some((candidate, supported, contour)) = registration::refine(grid, source, &lines)? {
        let score = evidence.compare(&candidate);
        let clear = score.is_none_or(|score| {
            score.distorted_spacing_rows == 0 && score.after_px <= score.before_px + 0.22
        });
        if clear {
            let source_lines = supported
                .into_iter()
                .map(|i| lines[i].clone())
                .collect::<Vec<_>>();
            review.accepted = source_lines.len();
            review.outcome = "applied";
            review.method = Some("contour registration");
            review.print = score;
            review.contour = Some(contour);
            return Ok((
                Some((
                    Unfolded {
                        grid: candidate,
                        source_lines,
                        rows: Vec::new(),
                        columns: Vec::new(),
                        preserves_fold_angles: false,
                        chart_folds: Vec::new(),
                    },
                    false,
                )),
                review,
            ));
        }
    }
    let guides = glyph_scale_folds(grid, &lines);
    for (measurement, method) in [
        (GlyphMeasurement::Bounds, "glyph scale near fold"),
        (GlyphMeasurement::InkMoments, "ink scale near fold"),
    ] {
        let Some((candidate, line, scale)) =
            glyph_scale::refine(grid, source, &guides, measurement)?
        else {
            continue;
        };
        let score = evidence.compare(&candidate);
        if score.is_none_or(|score| {
            score.distorted_spacing_rows == 0 && score.after_px <= score.before_px + 0.22
        }) {
            review.accepted = 1;
            review.outcome = "applied";
            review.method = Some(method);
            review.print = score;
            review.glyph_scale = Some(scale);
            return Ok((
                Some((
                    Unfolded {
                        grid: candidate,
                        source_lines: vec![lines[line].clone()],
                        rows: Vec::new(),
                        columns: Vec::new(),
                        preserves_fold_angles: false,
                        chart_folds: Vec::new(),
                    },
                    true,
                )),
                review,
            ));
        }
    }
    if let [line] = lines.as_slice()
        && let Ok(curve) = Curve::new(line.clone())
        && curve.is_simple()
        && let Some(chart) = chart_samples(grid, &curve, 49)
        && let Some(candidate) = super::projective::refine(
            grid,
            &(0..49)
                .map(|i| curve.at(unit_position(i, 49)))
                .collect::<Vec<_>>(),
            &chart,
            [source.cols() as usize, source.rows() as usize],
        )
    {
        let score = evidence.compare(&candidate);
        if score.is_none_or(|score| {
            score.distorted_spacing_rows == 0 && score.after_px <= score.before_px + 0.22
        }) {
            review.accepted = 1;
            review.outcome = "applied";
            review.method = Some("projective fold faces");
            review.print = score;
            return Ok((
                Some((
                    Unfolded {
                        grid: candidate,
                        source_lines: lines,
                        rows: Vec::new(),
                        columns: Vec::new(),
                        preserves_fold_angles: true,
                        chart_folds: Vec::new(),
                    },
                    false,
                )),
                review,
            ));
        }
    }
    let panel_guides = panel_scale_guides(grid, &lines);
    if let Some((candidate, supported)) =
        glyph_scale::panel_mesh::refine(grid, source, &panel_guides)?
    {
        let score = evidence.compare(&candidate);
        if score.is_none_or(|score| {
            score.distorted_spacing_rows == 0 && score.after_px <= score.before_px + 0.22
        }) {
            review.accepted = supported.len();
            review.outcome = "applied";
            review.method = Some("joint panel scale");
            review.print = score;
            let source_lines = supported.into_iter().map(|id| lines[id].clone()).collect();
            return Ok((
                Some((
                    Unfolded {
                        grid: candidate,
                        source_lines,
                        rows: Vec::new(),
                        columns: Vec::new(),
                        preserves_fold_angles: false,
                        chart_folds: Vec::new(),
                    },
                    true,
                )),
                review,
            ));
        }
    }
    if best_scored.is_some() {
        review.outcome = "matching print did not improve";
        review.print = best_scored;
    }
    Ok((None, review))
}

pub(crate) fn read(path: &Path) -> Result<Vec<Vec<Xy>>> {
    let source = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let lines: Vec<Vec<Xy>> = serde_json::from_slice(&source)
        .context("fold lines must be a JSON array of polylines with [x, y] points")?;
    ensure!(
        (1..=MAX_FOLDS).contains(&lines.len()),
        "expected one to {MAX_FOLDS} fold lines"
    );
    for (i, line) in lines.iter().enumerate() {
        ensure!(
            (2..=128).contains(&line.len()),
            "fold line {} must have 2–128 points",
            i + 1
        );
        ensure!(
            line.iter().flatten().all(|v| v.is_finite()),
            "nonfinite fold point"
        );
    }
    Ok(lines)
}

struct Curve {
    points: Vec<Xy>,
    positions: Vec<f64>,
}

impl Curve {
    fn new(points: Vec<Xy>) -> Result<Self> {
        let mut positions = vec![0.0];
        let mut length = 0.0;
        for pair in points.windows(2) {
            let d = distance(pair[0], pair[1]);
            ensure!(
                d > EPSILON,
                "a fold or boundary has consecutive coincident points"
            );
            length += d;
            positions.push(length);
        }
        for p in &mut positions {
            *p /= length;
        }
        Ok(Self { points, positions })
    }

    fn at(&self, t: f64) -> Xy {
        let i = self
            .positions
            .partition_point(|&p| p < t)
            .clamp(1, self.positions.len() - 1);
        let [a, b] = [self.positions[i - 1], self.positions[i]];
        mix(self.points[i - 1], self.points[i], (t - a) / (b - a))
    }

    fn closest(&self, point: Xy) -> (f64, Xy) {
        self.points
            .windows(2)
            .map(|pair| {
                let direction = sub(pair[1], pair[0]);
                let t = (dot(sub(point, pair[0]), direction) / dot(direction, direction))
                    .clamp(0.0, 1.0);
                let projected = mix(pair[0], pair[1], t);
                (distance(projected, point), projected)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap()
    }

    fn spans(&self, a: f64, b: f64) -> impl Iterator<Item = Xy> + '_ {
        self.positions
            .iter()
            .zip(&self.points)
            .filter_map(move |(&t, &p)| (t > a + EPSILON && t < b - EPSILON).then_some(p))
    }

    fn is_simple(&self) -> bool {
        self.points.windows(2).enumerate().all(|(i, a)| {
            self.points
                .windows(2)
                .skip(i + 2)
                .all(|b| segment_crossing(a, b).is_none())
        })
    }
}

#[derive(Clone, Copy)]
struct Hit {
    at: Xy,
    horizontal: f64,
    vertical: f64,
}

fn segment_crossing(a: &[Xy], b: &[Xy]) -> Option<(f64, f64)> {
    let first = sub(a[1], a[0]);
    let second = sub(b[1], b[0]);
    let delta = sub(b[0], a[0]);
    let determinant = cross(first, second);
    if determinant.abs() <= EPSILON * distance(a[0], a[1]) * distance(b[0], b[1]) {
        return None;
    }
    let u = cross(delta, second) / determinant;
    let v = cross(delta, first) / determinant;
    ((-EPSILON..=1.0 + EPSILON).contains(&u) && (-EPSILON..=1.0 + EPSILON).contains(&v))
        .then(|| (u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
}

fn intersections(a: &Curve, b: &Curve) -> Vec<Hit> {
    let mut hits: Vec<Hit> = Vec::new();
    for (i, first) in a.points.windows(2).enumerate() {
        for (j, second) in b.points.windows(2).enumerate() {
            if let Some((u, v)) = segment_crossing(first, second) {
                let at = mix(first[0], first[1], u);
                if hits.iter().any(|p| distance(p.at, at) < 1e-4) {
                    continue;
                }
                hits.push(Hit {
                    at,
                    horizontal: a.positions[i] + u * (a.positions[i + 1] - a.positions[i]),
                    vertical: b.positions[j] + v * (b.positions[j + 1] - b.positions[j]),
                });
            }
        }
    }
    hits
}

// Each entry carries the estimated UV coordinate of the line and the measured
// source curve. The outer sides come from the usual boundary detection.
type Family = Vec<(f64, Curve)>;

fn layout(grid: &Grid, lines: Vec<Vec<Xy>>) -> Result<(Family, Family, Vec<Vec<Xy>>)> {
    let boundaries = [
        Curve::new((0..grid.width).map(|x| grid.get(x, 0)).collect())?,
        Curve::new(
            (0..grid.width)
                .map(|x| grid.get(x, grid.height - 1))
                .collect(),
        )?,
        Curve::new((0..grid.height).map(|y| grid.get(0, y)).collect())?,
        Curve::new(
            (0..grid.height)
                .map(|y| grid.get(grid.width - 1, y))
                .collect(),
        )?,
    ];
    let snap_limit =
        (distance(grid.get(0, 0), grid.get(grid.width - 1, grid.height - 1)) * 0.025).max(5.0);
    let snap = |p| {
        boundaries
            .iter()
            .enumerate()
            .map(|(side, curve)| {
                let (distance, at) = curve.closest(p);
                (side, distance, at)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
    };
    let (mut horizontal, mut vertical) = (Vec::new(), Vec::new());
    let mut source_lines = Vec::new();
    for (i, mut line) in lines.into_iter().enumerate() {
        let (mut a, mut b) = (snap(line[0]), snap(*line.last().unwrap()));
        ensure!(
            a.1 <= snap_limit && b.1 <= snap_limit,
            "fold line {} endpoints must meet opposite paper edges",
            i + 1
        );
        if a.0 > b.0 {
            std::mem::swap(&mut a, &mut b);
            line.reverse();
        }
        let family = match (a.0, b.0) {
            (0, 1) => &mut vertical,
            (2, 3) => &mut horizontal,
            _ => bail!("fold line {} must span opposite paper edges", i + 1),
        };
        line[0] = a.2;
        *line.last_mut().unwrap() = b.2;
        let curve = Curve::new(line.clone())?;
        ensure!(curve.is_simple(), "fold line {} intersects itself", i + 1);
        family.push((chart_position(grid, &curve, a.0 == 2), curve));
        source_lines.push(line);
    }
    let [top, bottom, left, right] = boundaries;
    for (family, a, b) in [(&mut horizontal, top, bottom), (&mut vertical, left, right)] {
        family.push((0.0, a));
        family.push((1.0, b));
        family.sort_by(|a, b| a.0.total_cmp(&b.0));
        ensure!(
            family.windows(2).all(|p| p[1].0 - p[0].0 >= 0.025),
            "fold lines or the outer edges are too close in the output chart"
        );
        for (i, (_, a)) in family.iter().enumerate() {
            for (_, b) in &family[i + 1..] {
                ensure!(
                    intersections(a, b).is_empty(),
                    "folds of the same family must not intersect"
                );
            }
        }
    }
    Ok((horizontal, vertical, source_lines))
}

// Keep each fold near its location in the existing rectification. Sampling
// along the curve avoids weighting hand-placed vertices unevenly.
fn chart_position(grid: &Grid, curve: &Curve, horizontal: bool) -> f64 {
    let mut samples: [_; 21] = std::array::from_fn(|i| {
        let point = curve.at(unit_position(i + 1, 23));
        let index = grid
            .points
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let a = sub(**a, point);
                let b = sub(**b, point);
                dot(a, a).total_cmp(&dot(b, b))
            })
            .map(|(i, _)| i)
            .unwrap();
        if horizontal {
            unit_position(index / grid.width, grid.height)
        } else {
            unit_position(index % grid.width, grid.width)
        }
    });
    samples.sort_unstable_by(f64::total_cmp);
    samples[samples.len() / 2]
}

struct Segment {
    samples: Vec<(f64, Xy)>,
    start: Xy,
    direction: Xy,
}

impl Segment {
    fn new(curve: &Curve, start: Xy, end: Xy, a: f64, b: f64) -> Result<Self> {
        ensure!(
            b > a + EPSILON,
            "fold intersections must have consistent order"
        );
        let delta = sub(end, start);
        ensure!(
            distance(start, end) > EPSILON,
            "coincident fold intersections"
        );
        let direction = scale(delta, 1.0 / dot(delta, delta));
        let samples: Vec<_> = std::iter::once(start)
            .chain(curve.spans(a, b))
            .chain(std::iter::once(end))
            .map(|p| (dot(sub(p, start), direction), p))
            .collect();
        ensure!(
            samples.windows(2).all(|p| p[1].0 > p[0].0 + EPSILON),
            "a fold doubles back between intersections"
        );
        Ok(Self {
            samples,
            start,
            direction,
        })
    }

    fn intersect_transverse(&self, point: Xy, ray: Xy) -> Xy {
        self.samples
            .windows(2)
            .filter_map(|pair| {
                let a = pair[0].1;
                let delta = sub(pair[1].1, a);
                let denominator = cross(delta, ray);
                if denominator.abs() <= EPSILON {
                    return None;
                }
                let t = cross(sub(point, a), ray) / denominator;
                ((-EPSILON..=1.0 + EPSILON).contains(&t))
                    .then(|| add(a, scale(delta, t.clamp(0.0, 1.0))))
            })
            .min_by(|a, b| distance(*a, point).total_cmp(&distance(*b, point)))
            .unwrap_or_else(|| self.project(point))
    }

    fn project(&self, point: Xy) -> Xy {
        let u = dot(sub(point, self.start), self.direction).clamp(0.0, 1.0);
        let i = self
            .samples
            .partition_point(|p| p.0 < u)
            .clamp(1, self.samples.len() - 1);
        let [(a, x), (b, y)] = [self.samples[i - 1], self.samples[i]];
        mix(x, y, ((u - a) / (b - a)).clamp(0.0, 1.0))
    }
}

// Estimate the output coordinates of a measured fold. The grid already
// supplies most of the rectification, so retain the line's inclination in
// that coordinate system and correct only departures from a straight line.
struct ObliqueFold {
    samples: Vec<Xy>,
    center: f64,
    slope: f64,
    fit_error: f64,
}

fn chart_samples(grid: &Grid, curve: &Curve, count: usize) -> Option<Vec<Xy>> {
    let tolerance = 0.008 * distance(grid.get(0, 0), grid.get(grid.width - 1, grid.height - 1));
    (0..count)
        .map(|i| {
            let point = curve.at(unit_position(i, count));
            let index = grid
                .points
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let a = sub(**a, point);
                    let b = sub(**b, point);
                    dot(a, a).total_cmp(&dot(b, b))
                })?
                .0;
            let uv = [
                unit_position(index % grid.width, grid.width),
                unit_position(index / grid.width, grid.height),
            ];
            grid.unproject(point, uv, tolerance)
        })
        .collect()
}

impl ObliqueFold {
    fn fit(grid: &Grid, curve: &Curve, axis: usize) -> Option<Self> {
        let samples: Vec<_> = chart_samples(grid, curve, 35)?
            .into_iter()
            .map(|uv| [uv[1 - axis], uv[axis]])
            .collect();
        if samples[0][0] > 0.025
            || samples.last()?[0] < 0.975
            || samples.windows(2).any(|p| p[0][0] >= p[1][0])
        {
            return None;
        }
        let n = samples.len() as f64;
        let mean_t = samples.iter().map(|p| p[0]).sum::<f64>() / n;
        let mean_s = samples.iter().map(|p| p[1]).sum::<f64>() / n;
        let covariance = samples
            .iter()
            .map(|p| (p[0] - mean_t) * (p[1] - mean_s))
            .sum::<f64>();
        let variance = samples.iter().map(|p| (p[0] - mean_t).powi(2)).sum::<f64>();
        let slope = covariance / variance;
        let center = mean_s + slope * (0.5 - mean_t);
        if slope.abs() > 0.65 || !(0.02..=0.98).contains(&center) {
            return None;
        }
        let limit = 2.0 * (center.min(1.0 - center) - 0.004);
        let slope = slope.clamp(-limit, limit);
        let fit_error = samples
            .iter()
            .map(|&[t, s]| (s - center - slope * (t - 0.5)).abs())
            .fold(0.0, f64::max);
        if fit_error > 0.035 {
            return None;
        }
        Some(Self {
            samples,
            center,
            slope,
            fit_error,
        })
    }

    fn anchor(&self, t: f64) -> Xy {
        let target = self.center + self.slope * (t - 0.5);
        let i = self
            .samples
            .partition_point(|p| p[0] < t)
            .clamp(1, self.samples.len() - 1);
        let [[a, x], [b, y]] = [self.samples[i - 1], self.samples[i]];
        let observed = x + (y - x) * ((t - a) / (b - a)).clamp(0.0, 1.0);
        [target, observed]
    }
}

fn preserve_angles(
    grid: &Grid,
    horizontal: &Family,
    vertical: &Family,
    width: usize,
    height: usize,
) -> Option<(Grid, Vec<[Xy; 2]>)> {
    let fit = |family: &Family, axis| {
        family[1..family.len() - 1]
            .iter()
            .map(|(_, curve)| ObliqueFold::fit(grid, curve, axis))
            .collect::<Option<Vec<_>>>()
    };
    let horizontal = fit(horizontal, 1)?;
    let vertical = fit(vertical, 0)?;
    let folds = || horizontal.iter().chain(&vertical);
    let highly_inclined = folds().any(|fold| fold.slope.abs() >= 0.14);
    let straight_and_inclined =
        folds().any(|fold| fold.slope.abs() >= 0.065) && folds().all(|fold| fold.fit_error <= 0.02);
    if !highly_inclined && !straight_and_inclined {
        return None;
    }
    // Consecutive anchors define a continuous panel with positive width
    // before and after the remap. A fold can change the panel's derivative.
    let profiles = |folds: &[ObliqueFold], count| {
        (0..count)
            .map(|i| {
                let t = unit_position(i, count);
                let anchors: Vec<_> = std::iter::once([0.0, 0.0])
                    .chain(folds.iter().map(|fold| fold.anchor(t)))
                    .chain(std::iter::once([1.0, 1.0]))
                    .collect();
                anchors
                    .windows(2)
                    .all(|p| p[1][0] > p[0][0] && p[1][1] > p[0][1])
                    .then_some(anchors)
            })
            .collect::<Option<Vec<_>>>()
    };
    let columns = profiles(&vertical, height)?;
    let rows = profiles(&horizontal, width)?;
    let sample = |anchors: &[Xy], s| {
        let i = anchors
            .partition_point(|p| p[0] < s)
            .clamp(1, anchors.len() - 1);
        let [[a, x], [b, y]] = [anchors[i - 1], anchors[i]];
        x + (y - x) * ((s - a) / (b - a))
    };
    let mut points = Vec::with_capacity(width * height);
    for (y, column) in columns.iter().enumerate() {
        let v = unit_position(y, height);
        for (x, row) in rows.iter().enumerate() {
            let u = unit_position(x, width);
            points.push(grid.sample(sample(column, u), sample(row, v)));
        }
    }
    let corrected = Grid {
        width,
        height,
        points,
    };
    corrected.validate().ok()?;
    let chart_folds = horizontal
        .iter()
        .map(|fold| [[0.0, fold.anchor(0.0)[0]], [1.0, fold.anchor(1.0)[0]]])
        .chain(
            vertical
                .iter()
                .map(|fold| [[fold.anchor(0.0)[0], 0.0], [fold.anchor(1.0)[0], 1.0]]),
        )
        .collect();
    Some((corrected, chart_folds))
}

pub(crate) fn unfold(grid: &Grid, lines: Vec<Vec<Xy>>) -> Result<Unfolded> {
    let (horizontal, vertical, source_lines) = layout(grid, lines)?;
    let (ny, nx) = (horizontal.len(), vertical.len());
    let mut hit = Vec::with_capacity(ny * nx);
    for (_, across) in &horizontal {
        for (_, down) in &vertical {
            let crossings = intersections(across, down);
            ensure!(
                crossings.len() == 1,
                "each horizontal and vertical line must meet exactly once"
            );
            hit.push(crossings[0]);
        }
    }
    let hit = |row, col| hit[row * nx + col];
    let (width, height) = (
        (2 * grid.width - 1).max(241),
        (2 * grid.height - 1).max(241),
    );
    if let Some((grid, chart_folds)) = preserve_angles(grid, &horizontal, &vertical, width, height)
    {
        return Ok(Unfolded {
            grid,
            source_lines,
            rows: Vec::new(),
            columns: Vec::new(),
            preserves_fold_angles: true,
            chart_folds,
        });
    }
    let knots = |family: &Family, n: usize| {
        family
            .iter()
            .map(|(position, _)| (position * (n - 1) as f64).round() as usize)
            .collect::<Vec<_>>()
    };
    let (rows, columns) = (knots(&horizontal, height), knots(&vertical, width));
    let mut points = vec![[0.0; 2]; width * height];
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let [tl, tr, bl, br] = [hit(y, x), hit(y, x + 1), hit(y + 1, x), hit(y + 1, x + 1)];
            let top = Segment::new(&horizontal[y].1, tl.at, tr.at, tl.horizontal, tr.horizontal)?;
            let bottom = Segment::new(
                &horizontal[y + 1].1,
                bl.at,
                br.at,
                bl.horizontal,
                br.horizontal,
            )?;
            let left = Segment::new(&vertical[x].1, tl.at, bl.at, tl.vertical, bl.vertical)?;
            let right = Segment::new(&vertical[x + 1].1, tr.at, br.at, tr.vertical, br.vertical)?;
            let cols = columns[x + 1] - columns[x] + 1;
            let lines = rows[y + 1] - rows[y] + 1;
            let coordinates = |u, v| {
                let x = columns[x] as f64 + (cols - 1) as f64 * u;
                let y = rows[y] as f64 + (lines - 1) as f64 * v;
                [x / (width - 1) as f64, y / (height - 1) as f64]
            };
            let prior = |u, v| {
                let [x, y] = coordinates(u, v);
                grid.sample(x, y)
            };
            let [a, b, c, d] = [
                sub(tl.at, prior(0.0, 0.0)),
                sub(tr.at, prior(1.0, 0.0)),
                sub(bl.at, prior(0.0, 1.0)),
                sub(br.at, prior(1.0, 1.0)),
            ];
            let edge = |curve: &Segment, [u, v]: Xy, [a, b]: [Xy; 2], horizontal| {
                let [x, y] = coordinates(u, v);
                let here = grid.sample(x, y);
                let t = if horizontal { u } else { v };
                if t == 0.0 || t == 1.0 {
                    return mix(a, b, t);
                }
                // Follow the model's transverse coordinate. In particular,
                // snapping a vertical crease then samples along a text row
                // rather than moving its letters up or down along the fold.
                let delta = 0.002;
                let ray = if horizontal {
                    sub(
                        grid.sample(x, (y + delta).min(1.0)),
                        grid.sample(x, (y - delta).max(0.0)),
                    )
                } else {
                    sub(
                        grid.sample((x + delta).min(1.0), y),
                        grid.sample((x - delta).max(0.0), y),
                    )
                };
                sub(
                    curve.intersect_transverse(add(here, mix(a, b, t)), ray),
                    here,
                )
            };
            let across: Vec<_> = (0..cols)
                .map(|dx| {
                    let u = unit_position(dx, cols);
                    [
                        edge(&top, [u, 0.0], [a, b], true),
                        edge(&bottom, [u, 1.0], [c, d], true),
                    ]
                })
                .collect();
            for dy in 0..lines {
                let v = unit_position(dy, lines);
                let dl = edge(&left, [0.0, v], [a, c], false);
                let dr = edge(&right, [1.0, v], [b, d], false);
                let [wt, wb] = [weight(v), weight(1.0 - v)];
                for (dx, &[dt, db]) in across.iter().enumerate() {
                    let u = unit_position(dx, cols);
                    let [wl, wr] = [weight(u), weight(1.0 - u)];
                    // Combine the boundary corrections and subtract the
                    // corner terms, which each contribute on two edges.
                    let across = add(scale(dt, wt), scale(db, wb));
                    let left = scale(sub(dl, add(scale(a, wt), scale(c, wb))), wl);
                    let right = scale(sub(dr, add(scale(b, wt), scale(d, wb))), wr);
                    points[(rows[y] + dy) * width + columns[x] + dx] =
                        add(prior(u, v), add(across, add(left, right)));
                }
            }
        }
    }
    let grid = Grid {
        width,
        height,
        points,
    };
    grid.validate()
        .context("the supplied folds would reverse or collapse part of the scan")?;
    let chart_folds = rows[1..ny - 1]
        .iter()
        .map(|&row| {
            let v = unit_position(row, height);
            [[0.0, v], [1.0, v]]
        })
        .chain(columns[1..nx - 1].iter().map(|&col| {
            let u = unit_position(col, width);
            [[u, 0.0], [u, 1.0]]
        }))
        .collect();
    Ok(Unfolded {
        grid,
        source_lines,
        rows: rows[1..ny - 1].to_vec(),
        columns: columns[1..nx - 1].to_vec(),
        preserves_fold_angles: false,
        chart_folds,
    })
}

fn weight(d: f64) -> f64 {
    // Nonzero slope at the crease lets the two patches change their
    // derivatives independently. Zero slope at the far end keeps the
    // transition into the existing map smooth.
    (1.0 - d / 0.38).max(0.0).powi(2)
}
fn add(a: Xy, b: Xy) -> Xy {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: Xy, b: Xy) -> Xy {
    [a[0] - b[0], a[1] - b[1]]
}
fn scale(a: Xy, t: f64) -> Xy {
    [a[0] * t, a[1] * t]
}
fn mix(a: Xy, b: Xy, t: f64) -> Xy {
    add(a, scale(sub(b, a), t))
}
fn dot(a: Xy, b: Xy) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn cross(a: Xy, b: Xy) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
fn distance(a: Xy, b: Xy) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_correction_holds_the_crease_and_limits_motion_to_its_faces() {
        let folds = [[[0.0, 0.4], [1.0, 0.5]]];
        assert_eq!(fold_text_shift(&folds, [0.5, 0.45], 0.05, false), 0.0);
        assert_eq!(fold_text_shift(&folds, [0.5, 0.75], 0.05, false), 0.0);
        assert_eq!(fold_text_shift(&folds, [0.5, 0.40], 0.006, false), 0.006);
        assert!(fold_text_shift(&folds, [0.5, 0.46], -0.05, false) > -0.0045);
    }

    #[test]
    fn vertical_text_motion_can_follow_a_crease_but_cannot_cross_another() {
        let folds = [[[0.5, 0.1], [0.5, 0.9]], [[0.1, 0.6], [0.9, 0.6]]];
        assert_eq!(fold_text_shift(&folds, [0.5, 0.40], 0.015, true), 0.015);
        assert_eq!(fold_text_shift(&folds, [0.5, 0.60], 0.015, true), 0.0);
        assert!(fold_text_shift(&folds, [0.5, 0.61], -0.015, true) > -0.0045);
        assert_eq!(fold_text_shift(&folds, [0.8, 0.35], 0.015, true), 0.0);
    }

    fn page() -> Grid {
        Grid {
            width: 11,
            height: 11,
            points: (0..11)
                .flat_map(|y| (0..11).map(move |x| [x as f64 * 10.0, y as f64 * 10.0]))
                .collect(),
        }
    }

    #[test]
    fn curved_crossing_folds_are_shared_mesh_edges() -> Result<()> {
        let horizontal = vec![
            [0.0, 40.0],
            [24.0, 43.0],
            [46.0, 46.0],
            [72.0, 50.0],
            [100.0, 48.0],
        ];
        let vertical = vec![
            [44.0, 0.0],
            [41.0, 23.0],
            [46.0, 46.0],
            [50.0, 73.0],
            [55.0, 100.0],
        ];
        let result = unfold(&page(), vec![horizontal.clone(), vertical.clone()])?;
        let (row, col) = (result.rows[0], result.columns[0]);
        let grid = result.grid;
        assert!(distance(grid.get(col, row), [46.0, 46.0]) < 1e-8);
        let horizontal = Curve::new(horizontal)?;
        let vertical = Curve::new(vertical)?;
        for x in 0..grid.width {
            assert!(horizontal.closest(grid.get(x, row)).0 < 1e-8);
        }
        for y in 0..grid.height {
            assert!(vertical.closest(grid.get(col, y)).0 < 1e-8);
        }
        let [a, b, c] = [row - 1, row, row + 1].map(|y| grid.get(col / 2, y));
        assert!(distance(sub(b, a), sub(c, b)) > 0.01);
        Ok(())
    }

    #[test]
    fn refuses_unsupported_or_reversed_topology() {
        let interior = vec![[20.0, 25.0], [30.0, 30.0], [70.0, 35.0]];
        assert!(unfold(&page(), vec![interior]).is_err());
        let a = vec![[0.0, 25.0], [100.0, 65.0]];
        let b = vec![[0.0, 65.0], [100.0, 25.0]];
        assert!(unfold(&page(), vec![a, b]).is_err());
    }

    #[test]
    fn adjacent_edge_fold_guides_text_without_a_panel_split() {
        let line = vec![[34.0, 0.0], [17.0, 22.0], [0.0, 42.0]];
        let outside = vec![[20.0, -20.0], [70.0, -18.0]];
        let horizontal = vec![[0.0, 60.0], [100.0, 60.0]];
        let (source, segments, rows) =
            print_guides(&page(), vec![line.clone(), outside, horizontal.clone()]);
        assert_eq!(source, vec![line.clone(), horizontal]);
        assert_eq!(segments.len(), 16);
        assert_eq!(rows, vec![6]);
        assert_eq!(fold_text_shift(&segments, [0.34, 0.0], 0.01, true), 0.0);
        assert!(unfold(&page(), vec![line]).is_err());
    }

    #[test]
    fn straightens_a_fold_without_rotating_it_onto_a_grid_column() -> Result<()> {
        let prior = Grid {
            width: 41,
            height: 41,
            points: (0..41)
                .flat_map(|row| {
                    let v = unit_position(row, 41);
                    (0..41).map(move |col| {
                        let u = unit_position(col, 41);
                        let weight = (1.0 - (u - (0.25 + 0.4 * v)).abs() / 0.18).max(0.0);
                        [
                            100.0 * u + 2.8 * (std::f64::consts::TAU * v).sin() * weight,
                            100.0 * v,
                        ]
                    })
                })
                .collect(),
        };
        let result = unfold(&prior, vec![vec![[25.0, 0.0], [65.0, 100.0]]])?;
        assert!(result.preserves_fold_angles);
        assert!(result.rows.is_empty() && result.columns.is_empty());
        let error = |grid: &Grid| {
            (1..20)
                .map(|i| {
                    let v = unit_position(i, 21);
                    let u = 0.25 + 0.4 * v;
                    distance(grid.sample(u, v), [100.0 * u, 100.0 * v])
                })
                .sum::<f64>()
        };
        assert!(error(&result.grid) < 0.65 * error(&prior));
        for i in 0..21 {
            let v = unit_position(i, 21);
            assert!(distance(result.grid.sample(0.0, v), prior.sample(0.0, v)) < 1e-8);
            assert!(distance(result.grid.sample(1.0, v), prior.sample(1.0, v)) < 1e-8);
        }
        Ok(())
    }
}
