//! Correct the model's outer paper edges where the photograph supports a
//! boundary. Keep ambiguous edges, including gaps over similar backing paper.

mod adjacent;
mod junctions;
mod overlap;
pub(crate) mod plane;
pub(crate) mod registration;
mod silhouette;
mod skew;
mod trace;

use anyhow::Result;
use opencv::{core::Vec3f, prelude::*};

use crate::{
    geometry::Grid,
    raster::{Bilinear, Rgb, Xy, unit_position},
};

const PROBES: usize = 96;
const QUARTER: usize = PROBES / 4;
const SEARCH_RADIUS: usize = 44;
const MARGIN_DEPTH: f64 = 0.16;

#[derive(Clone, Copy)]
enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

impl Side {
    fn coordinates(self, along: f64, depth: f64) -> Xy {
        match self {
            Self::Top => [along, depth],
            Self::Bottom => [along, 1.0 - depth],
            Self::Left => [depth, along],
            Self::Right => [1.0 - depth, along],
        }
    }

    fn ray(self, grid: &Grid, along: f64) -> (Xy, Xy, f64) {
        let [u, v] = self.coordinates(along, 0.0);
        let edge = grid.sample(u, v);
        let [u, v] = self.coordinates(along, 0.06);
        let inward = subtract(grid.sample(u, v), edge);
        let length = inward[0].hypot(inward[1]);

        (edge, inward.map(|c| c / length), length / 0.06)
    }
}

struct Luminance<'a> {
    pixels: &'a [Vec3f],
    width: usize,
    height: usize,
}

impl Luminance<'_> {
    fn at(&self, point: Xy) -> Option<f64> {
        let taps = Bilinear::at(point, self.width, self.height);
        taps.inside.then(|| {
            taps.sample(|i| {
                let [r, g, b] = self.pixels[i].0.map(f64::from);
                0.299 * r + 0.587 * g + 0.114 * b
            })
        })
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    at: Xy,
    contrast: f64,
    sustained: bool,
    lighter_inside: bool,
}

struct Probe {
    edge: Xy,
    inward: Xy,
    peaks: Vec<Candidate>,
}

#[derive(Clone, Copy)]
struct Line {
    origin: Xy,
    normal: Xy,
}

impl Line {
    fn through(a: Xy, b: Xy) -> Self {
        let [x, y] = subtract(b, a);
        let length = x.hypot(y);
        Self {
            origin: a,
            normal: [-y / length, x / length],
        }
    }

    fn distance(self, point: Xy) -> f64 {
        dot(subtract(point, self.origin), self.normal)
    }

    fn offset(self, point: Xy, inward: Xy) -> f64 {
        -self.distance(point) / dot(self.normal, inward)
    }
}

pub struct Refinement {
    pub grid: Grid,
    pub visible: VisibleEdges,
}

#[derive(Clone, Copy, Default)]
pub struct VisibleEdges {
    sides: [bool; 4],
    front_side: Option<Side>,
}

impl VisibleEdges {
    pub fn contains(self, u: f64, v: f64) -> bool {
        let [top, bottom, left, right] = self.sides;
        // The narrow strip just inside a measured edge is paper even when
        // the model mask stops short. At uncertain corners defer to the mask.
        let across = (u >= 0.015 || left) && (u <= 0.985 || right);
        let along = (v >= 0.015 || top) && (v <= 0.985 || bottom);
        let strip = 0.025;
        ((top && v <= strip || bottom && v >= 1.0 - strip) && across)
            || ((left && u <= strip || right && u >= 1.0 - strip) && along)
    }

    pub fn extend_paper(
        self,
        image: &[Rgb],
        valid: &[bool],
        paper: &mut [bool],
        [width, height]: [usize; 2],
    ) {
        if let Some(side) = self.front_side {
            overlap::extend_paper(image, valid, paper, width, height, side);
        }
    }
}

pub fn refine(grid: &Grid, source: &impl MatTraitConstManual) -> Result<Option<Refinement>> {
    let photo = Luminance {
        pixels: source.data_typed()?,
        width: source.cols() as usize,
        height: source.rows() as usize,
    };
    let unit = (photo.width.max(photo.height) as f64 / 1700.0).max(0.7);

    let mut result = None;
    for side in [Side::Top, Side::Bottom, Side::Left, Side::Right] {
        let current = result.as_ref().unwrap_or(grid);
        let candidate = if let Some(line) = find_edge(current, &photo, side, unit) {
            apply(current, side, MARGIN_DEPTH, |_, edge, inward| {
                line.offset(edge, inward).max(0.0)
            })
        } else if matches!(side, Side::Left | Side::Right) {
            let Some(trace) = trace::find(current, &photo, side, unit) else {
                continue;
            };
            apply(current, side, MARGIN_DEPTH, |along, _, _| trace.at(along))
        } else {
            continue;
        };

        if candidate.validate().is_ok() {
            result = Some(candidate);
        }
    }

    if let Some((grid, visible)) = silhouette::refine(result.as_ref().unwrap_or(grid), &photo, unit)
    {
        return Ok(Some(Refinement { grid, visible }));
    }

    let mut visible = VisibleEdges::default();
    let mut expanded = [false; 2];
    for (i, side) in [Side::Top, Side::Bottom].into_iter().enumerate() {
        let current = result.as_ref().unwrap_or(grid);
        if let Some(grid) = skew::refine(current, &photo, side, unit) {
            visible.sides[i] = true;
            for (j, edge) in expanded.iter_mut().enumerate() {
                let [u, v] = side.coordinates(j as f64, 0.0);
                let (at, inward, _) = side.ray(current, u);
                *edge |= dot(subtract(grid.sample(u, v), at), inward) < -3.0 * unit;
            }
            result = Some(grid);
        }
    }
    if visible.sides[0] || visible.sides[1] {
        let current = result.as_ref().unwrap_or(grid);
        let current = adjacent::refine(current, &photo, unit, expanded);
        result =
            Some(overlap::refine_margin(&current, &photo, unit, Side::Bottom).unwrap_or(current));
    } else if let Some((grid, side)) =
        overlap::refine(result.as_ref().unwrap_or(grid), &photo, unit)
    {
        visible.sides[0] = true;
        visible.sides[if matches!(side, Side::Left) { 2 } else { 3 }] = true;
        visible.front_side = Some(side);
        let grid = overlap::refine_margin(&grid, &photo, unit, Side::Bottom).unwrap_or(grid);
        let grid = overlap::refine_margin(&grid, &photo, unit, Side::Top).unwrap_or(grid);
        let grid = overlap::recover_upper_corner(&grid, &photo, unit, matches!(side, Side::Left))
            .unwrap_or(grid);
        let grid =
            junctions::refine_recovered_corners(&grid, &photo, unit, [true; 2]).unwrap_or(grid);
        result = Some(grid);
    }

    Ok(result.map(|grid| Refinement { grid, visible }))
}

pub fn recover_margins(grid: &Grid, source: &impl MatTraitConstManual) -> Result<Option<Grid>> {
    let photo = Luminance {
        pixels: source.data_typed()?,
        width: source.cols() as usize,
        height: source.rows() as usize,
    };
    let unit = (photo.width.max(photo.height) as f64 / 1700.0).max(0.7);
    let mut result = None;
    for side in [Side::Top, Side::Bottom] {
        let current = result.as_ref().unwrap_or(grid);
        if let Some(trace) = trace::recover_margin(current, &photo, side, unit) {
            let candidate = apply(current, side, 0.095, |u, _, _| trace.at(u));
            if candidate.validate().is_ok() {
                result = Some(candidate);
            }
        }
    }
    if let Some(recovered) = junctions::refine(result.as_ref().unwrap_or(grid), &photo, unit) {
        result = Some(recovered);
    }
    Ok(result)
}

fn find_edge(grid: &Grid, photo: &Luminance<'_>, side: Side, unit: f64) -> Option<Line> {
    let probes: [_; PROBES] = std::array::from_fn(|i| {
        let (edge, inward, _) = side.ray(grid, 0.025 + 0.95 * unit_position(i, PROBES));
        Probe {
            edge,
            inward,
            peaks: candidates(photo, edge, inward, unit, SEARCH_RADIUS, 4),
        }
    });

    find_visible_edge(grid, side, &probes, unit)
        .or_else(|| find_overlapped_edge(grid, photo, side, &probes, unit))
}

fn find_visible_edge(grid: &Grid, side: Side, probes: &[Probe; PROBES], unit: f64) -> Option<Line> {
    let tolerance = 3.0 * unit;

    let mut best = None;
    let mut best_score = 0.0;
    let first = probes[..QUARTER]
        .iter()
        .step_by(4)
        .flat_map(|probe| &probe.peaks);
    let last = probes[3 * QUARTER..]
        .iter()
        .step_by(4)
        .flat_map(|probe| &probe.peaks);

    for start in first {
        for end in last.clone() {
            let line = Line::through(start.at, end.at);
            let scores: [f64; 4] = std::array::from_fn(|quarter| {
                probes[quarter * QUARTER..(quarter + 1) * QUARTER]
                    .iter()
                    .map(|probe| {
                        probe
                            .peaks
                            .iter()
                            .map(|peak| {
                                let error = line.distance(peak.at) / tolerance;
                                (1.0 - error * error).max(0.0) * peak.contrast
                            })
                            .fold(0.0, f64::max)
                    })
                    .sum()
            });
            let score = scores.iter().sum();
            if score > best_score
                && score >= 0.68 * PROBES as f64
                && scores.iter().all(|&score| score >= 0.50 * QUARTER as f64)
                && [&probes[..QUARTER], &probes[3 * QUARTER..]]
                    .into_iter()
                    .all(|end| {
                        end.iter()
                            .filter(|probe| {
                                probe.peaks.iter().any(|peak| {
                                    peak.sustained && line.distance(peak.at).abs() <= tolerance
                                })
                            })
                            .count()
                            >= QUARTER / 3
                    })
            {
                best = Some(line);
                best_score = score;
            }
        }
    }

    let line = best?;
    // A printed rule can be straighter than the real, curved perimeter.
    // Keep an existing edge when it has its own support across most probes.
    let supported = probes
        .iter()
        .filter(|probe| {
            line.distance(probe.edge).abs() > 2.0 * tolerance
                && probe.has_edge_at(probe.edge, tolerance, |peak| peak.contrast >= 0.5)
        })
        .count();
    if supported >= 2 * PROBES / 3 {
        return None;
    }

    let mut offsets = bounded_offsets(grid, side, line, unit, -8.0)?;
    offsets.sort_unstable_by(f64::total_cmp);
    (offsets[offsets.len() / 2] >= 12.0 * unit).then_some(line)
}

impl Probe {
    fn has_edge_at(&self, point: Xy, tolerance: f64, accept: impl Fn(&Candidate) -> bool) -> bool {
        self.peaks.iter().any(|peak| {
            let [dx, dy] = subtract(peak.at, point);
            dx.hypot(dy) <= tolerance && accept(peak)
        })
    }
}

fn find_overlapped_edge(
    grid: &Grid,
    photo: &Luminance<'_>,
    side: Side,
    probes: &[Probe; PROBES],
    unit: f64,
) -> Option<Line> {
    const END: usize = QUARTER / 2;

    // Two exposed ends may bracket a section where similarly lit sheets meet
    // without a visible edge. Require both ends to show paper against a darker
    // exterior, rather than extrapolating a rule inside the page from one end.
    let strong = |peak: &&Candidate| peak.sustained && peak.lighter_inside && peak.contrast >= 0.8;
    let first = &probes[..END];
    let last = &probes[PROBES - END..];
    let tolerance = 2.5 * unit;
    // The model can place its boundary a few pixels inside the actual paper.
    // Look beyond the grid for a real curved edge before replacing it.
    let existing_tolerance = 12.0 * unit;
    let mut best = None;
    let mut best_score = 0.0;

    for start in first
        .iter()
        .step_by(2)
        .flat_map(|p| &p.peaks)
        .filter(strong)
    {
        for end in last.iter().step_by(2).flat_map(|p| &p.peaks).filter(strong) {
            let line = Line::through(start.at, end.at);
            let Some(offsets) = bounded_offsets(grid, side, line, unit, -20.0) else {
                continue;
            };

            if [offsets[0], offsets[offsets.len() - 1]]
                .iter()
                .any(|offset| offset.abs() > 10.0 * unit)
            {
                continue;
            }

            let scores = [first, last].map(|section| {
                section
                    .iter()
                    .map(|probe| {
                        probe
                            .peaks
                            .iter()
                            .filter(strong)
                            .fold(0.0_f64, |best, peak| {
                                let error = line.distance(peak.at) / tolerance;
                                best.max(1.0 - error * error)
                            })
                    })
                    .sum::<f64>()
            });
            let score = scores[0] + scores[1];
            if scores.iter().any(|&score| score < 4.0) || score <= best_score {
                continue;
            }

            let middle = &probes[QUARTER..3 * QUARTER];
            let mut similar_paper = 0;
            let mut existing_edge = 0;
            for probe in middle {
                let offset = line.offset(probe.edge, probe.inward);
                if offset < 8.0 * unit {
                    continue;
                }

                let exterior = photo.at(advance(probe.edge, probe.inward, offset - 6.0 * unit));
                let interior = photo.at(advance(probe.edge, probe.inward, offset + 6.0 * unit));
                if exterior
                    .zip(interior)
                    .is_some_and(|(a, b)| a.min(b) >= 0.65 && (a - b).abs() <= 0.05)
                {
                    similar_paper += 1;
                }

                if probe.has_edge_at(probe.edge, existing_tolerance, |peak| {
                    peak.sustained
                        && peak.contrast >= 0.5
                        && line.distance(peak.at).abs() > tolerance
                }) {
                    existing_edge += 1;
                }
            }

            if similar_paper >= middle.len() / 2 && existing_edge < middle.len() / 2 {
                best = Some(line);
                best_score = score;
            }
        }
    }

    best
}

fn bounded_offsets(
    grid: &Grid,
    side: Side,
    line: Line,
    unit: f64,
    minimum: f64,
) -> Option<[f64; 17]> {
    let mut offsets = [0.0; 17];
    for i in 0..offsets.len() {
        let (edge, inward, thickness) = side.ray(grid, unit_position(i, offsets.len()));
        let offset = line.offset(edge, inward);
        // Negative offsets are never applied: we only remove overscan.
        if !(minimum * unit..=SEARCH_RADIUS as f64 * unit).contains(&offset)
            || offset.abs() > 0.055 * thickness
            || dot(line.normal, inward).abs() < 0.5
        {
            return None;
        }
        offsets[i] = offset;
    }

    Some(offsets)
}

fn candidates(
    photo: &Luminance<'_>,
    edge: Xy,
    inward: Xy,
    unit: f64,
    radius: usize,
    limit: usize,
) -> Vec<Candidate> {
    let samples: Vec<_> = (0..=2 * radius)
        .map(|i| photo.at(advance(edge, inward, (i as f64 - radius as f64) * unit)))
        .collect();
    let mut peaks = Vec::new();

    for (i, window) in samples.windows(7).enumerate() {
        let [Some(a), Some(b), _, Some(c), Some(d), Some(e), Some(f)] = *window else {
            continue;
        };
        let inside = (c + d + e + f) * 0.25;
        let contrast = inside - (a + b) * 0.5;
        if inside < 0.55 || (d - f).abs() > 0.045 || contrast.abs() < 0.022 {
            continue;
        }

        // A thin dark printed line also has an edge. Look farther outside for
        // a lasting difference; its sign may vary along overlapping sheets.
        let sustained = i.checked_sub(10).is_some_and(|start| {
            let outside = &samples[start..start + 7];
            outside.iter().flatten().count() == outside.len()
                && (inside - outside.iter().flatten().sum::<f64>() / outside.len() as f64)
                    * contrast.signum()
                    >= 0.04
        });
        let distance = (i as f64 + 2.5 - radius as f64) * unit;
        peaks.push((distance, contrast, sustained));
    }

    peaks.sort_unstable_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let mut selected: Vec<(f64, Candidate)> = Vec::new();
    for (distance, contrast, sustained) in peaks {
        if selected
            .iter()
            .all(|&(other, _)| (distance - other).abs() > 3.0 * unit)
        {
            selected.push((
                distance,
                Candidate {
                    at: advance(edge, inward, distance),
                    contrast: (contrast.abs() / 0.07).min(1.0),
                    sustained,
                    lighter_inside: contrast > 0.0,
                },
            ));
        }
        if selected.len() == limit {
            break;
        }
    }

    selected.into_iter().map(|(_, peak)| peak).collect()
}

fn apply(grid: &Grid, side: Side, margin: f64, offset: impl Fn(f64, Xy, Xy) -> f64) -> Grid {
    let mut result = grid.clone();
    let vertical = matches!(side, Side::Top | Side::Bottom);
    let length = if vertical { grid.width } else { grid.height };
    let cross = if vertical { grid.height } else { grid.width };

    for i in 0..length {
        let along = unit_position(i, length);
        let (edge, inward, _) = side.ray(grid, along);
        let offset = offset(along, edge, inward);

        for j in 0..cross {
            let depth = unit_position(j, cross);
            if depth >= margin {
                break;
            }

            // Move the existing grid only near the margin, with zero derivative
            // where the correction rejoins the untouched interior.
            let t = 1.0 - depth / margin;
            let weight = t * t * (3.0 - 2.0 * t);
            let (x, y) = match side {
                Side::Top => (i, j),
                Side::Bottom => (i, grid.height - 1 - j),
                Side::Left => (j, i),
                Side::Right => (grid.width - 1 - j, i),
            };
            let point = &mut result.points[y * grid.width + x];
            *point = advance(*point, inward, weight * offset);
        }
    }

    result
}

fn advance([x, y]: Xy, [dx, dy]: Xy, distance: f64) -> Xy {
    [x + distance * dx, y + distance * dy]
}

fn subtract([x, y]: Xy, [a, b]: Xy) -> Xy {
    [x - a, y - b]
}

fn dot([x, y]: Xy, [a, b]: Xy) -> f64 {
    x * a + y * b
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::{self, Mat, Scalar};

    fn refine(grid: &Grid, photo: &Mat) -> Result<Option<Grid>> {
        Ok(super::refine(grid, photo)?.map(|boundary| boundary.grid))
    }

    const LEFT: f64 = 80.0;
    const RIGHT: f64 = 720.0;
    const TOP: f64 = 70.0;

    fn slanted_bottom(x: f64) -> f64 {
        540.0 - (x - LEFT) * 0.10
    }

    fn curved_bottom(x: f64) -> f64 {
        slanted_bottom(x) + 23.0 * (std::f64::consts::PI * (x - LEFT) / (RIGHT - LEFT)).sin()
    }

    fn grid(bottom: impl Fn(f64) -> f64) -> Grid {
        let (width, height) = (31, 45);
        let mut points = Vec::new();

        for j in 0..height {
            let v = unit_position(j, height);
            for i in 0..width {
                let x = LEFT + (RIGHT - LEFT) * unit_position(i, width);
                points.push([x, TOP + v * (bottom(x) - TOP)]);
            }
        }

        Grid {
            width,
            height,
            points,
        }
    }

    fn photo(luma: impl Fn(f64, f64) -> f32) -> Result<Mat> {
        let mut photo =
            Mat::new_rows_cols_with_default(620, 800, core::CV_32FC3, Scalar::default())?;
        for (i, pixel) in photo.data_typed_mut::<Vec3f>()?.iter_mut().enumerate() {
            let value = luma((i % 800) as f64, (i / 800) as f64);
            *pixel = Vec3f::from([value; 3]);
        }

        Ok(photo)
    }

    #[test]
    fn recovers_a_clipped_corner_and_removes_backing_at_the_other_end() -> Result<()> {
        let predicted = grid(|_| 540.0);
        let edge = |x: f64| 48.0 + 0.09 * (x - LEFT);
        let image = |right_visible: bool| {
            photo(|x, y| {
                if !(LEFT..=RIGHT).contains(&x) || y > 540.0 {
                    0.24
                } else if y >= edge(x) {
                    if (y - edge(x) - 25.0).abs() < 1.0 {
                        0.15
                    } else {
                        0.75
                    }
                } else if x < 280.0 {
                    0.40
                } else if x < 370.0 || (!right_visible && x > 555.0) {
                    0.75
                } else {
                    0.86
                }
            })
        };
        let recovered = refine(&predicted, &image(true)?)?.expect("exposed paper on both ends");
        for i in 0..recovered.width {
            let [x, y] = recovered.get(i, 0);
            assert!((y - edge(x)).abs() < 3.0, "upper edge at {x}, {y}");
            let u = unit_position(i, recovered.width);
            if (0.15..=0.85).contains(&u) {
                let [dx, dy] = subtract(recovered.sample(u, 0.36), predicted.sample(u, 0.36));
                assert!(dx.hypot(dy) < 1e-8);
            }
        }

        assert!(refine(&predicted, &image(false)?)?.is_none());
        Ok(())
    }

    #[test]
    fn traces_the_front_sheet_across_two_overlapping_margins() -> Result<()> {
        let predicted = grid(|_| 540.0);
        let top = |x: f64| 91.0 + 0.061 * (x - LEFT);
        let right = |y: f64| RIGHT - 0.21 * (y - 220.0).max(0.0);
        let image = |exposed: bool| {
            photo(|x, y| {
                if x >= LEFT && x <= right(y) && (top(x)..=540.0).contains(&y) {
                    0.76
                } else if (240.0..475.0).contains(&y) && (right(y)..=740.0).contains(&x)
                    || (80.0..675.0).contains(&x) && (70.0..top(x)).contains(&y)
                {
                    0.88
                } else if !exposed
                    && (475.0..=540.0).contains(&y)
                    && (right(y)..=740.0).contains(&x)
                {
                    0.76
                } else {
                    0.27
                }
            })
        };
        let refine = |photo: &Mat| -> Result<_> {
            let source = Luminance {
                pixels: photo.data_typed()?,
                width: 800,
                height: 620,
            };
            Ok(overlap::refine(&predicted, &source, 0.7))
        };
        let (recovered, side) = refine(&image(true)?)?.expect("two traced margins meet");
        assert!(matches!(side, Side::Right));
        for u in [0.2, 0.4, 0.65, 0.95] {
            let [x, y] = recovered.sample(u, 0.0);
            assert!((y - top(x)).abs() < 4.0, "upper edge at {x}, {y}");
        }
        for v in [0.25, 0.50, 0.75, 0.95] {
            let [x, y] = recovered.sample(1.0, v);
            assert!((x - right(y)).abs() < 4.0, "right edge at {x}, {y}");
        }
        assert!(refine(&image(false)?)?.is_none());
        Ok(())
    }

    #[test]
    fn extends_illumination_support_only_to_matching_paper() {
        let (width, height) = (100, 100);
        let mut pixels = vec![[0.74; 3]; width * height];
        let mut valid = vec![true; pixels.len()];
        let mut paper = valid.clone();
        for y in 83..height {
            for x in 58..width {
                let i = y * width + x;
                paper[i] = false;
                if x > 90 && y >= 90 {
                    pixels[i] = [0.63, 0.56, 0.43];
                }
            }
        }
        valid[99 * width + 60] = false;
        overlap::extend_paper(&pixels, &valid, &mut paper, width, height, Side::Right);
        assert!(paper[99 * width + 70]);
        assert!(paper[88 * width + 98]);
        assert!(!paper[99 * width + 60]);
        assert!(!paper[91 * width + 98]);
    }

    #[test]
    fn recovers_a_faint_clipped_corner_with_support_across_the_margin() -> Result<()> {
        let edge = |x: f64| 62.0 + 0.105 * (x - LEFT);
        let mut predicted = grid(|_| 540.0);
        for [x, y] in &mut predicted.points {
            let t = (*y - TOP) / (540.0 - TOP);
            let u = (*x - LEFT) / (RIGHT - LEFT);
            let clipped = 23.0 * (1.0 - u / 0.18).max(0.0);
            *y = (1.0 - t) * (edge(*x) + clipped) + t * 540.0;
        }
        let picture = |visible: bool| {
            photo(|x, y| {
                if y >= edge(x) || !visible && x <= 190.0 {
                    0.80
                } else {
                    0.75
                }
            })
        };
        let recover = |image: &Mat| -> Result<_> {
            let source = Luminance {
                pixels: image.data_typed()?,
                width: 800,
                height: 620,
            };
            Ok(overlap::recover_upper_corner(
                &predicted, &source, 0.7, false,
            ))
        };
        let recovered = recover(&picture(true)?)?.expect("visible continuation");
        for u in [0.0, 0.05, 0.10, 0.18] {
            let [x, y] = recovered.sample(u, 0.0);
            assert!((y - edge(x)).abs() < 3.0, "upper edge at {x}, {y}");
        }
        assert!(recover(&picture(false)?)?.is_none());
        Ok(())
    }

    #[test]
    fn bridges_similar_backing_and_preserves_a_fold_on_the_adjacent_side() -> Result<()> {
        let edge = |y: f64| 100.0 - 0.02 * (y - 370.0) + 0.29 * (y - 370.0).abs();
        let image = photo(|x, y| {
            let sheet = (TOP..=540.0).contains(&y) && (edge(y)..=RIGHT).contains(&x);
            let similar_backing =
                (144.0..215.0).contains(&y) && (edge(y) - 48.0..edge(y)).contains(&x);
            if sheet || similar_backing { 0.78 } else { 0.32 }
        })?;
        let mut predicted = grid(|_| 540.0);
        for [x, y] in &mut predicted.points {
            let u = (*x - LEFT) / (RIGHT - LEFT);
            let rounded = 100.0 - 0.02 * (*y - 370.0) + 0.29 * (*y - 370.0).hypot(20.0);
            let overscan = 13.0 * (1.0 - ((*y - 180.0) / 42.0).abs()).max(0.0);
            *x = rounded - overscan + u * (RIGHT - rounded + overscan);
        }
        let photo = Luminance {
            pixels: image.data_typed()?,
            width: 800,
            height: 620,
        };
        let recovered = adjacent::refine(&predicted, &photo, 0.7, [true, false]);
        for y in [160.0, 180.0, 200.0, 358.0, 370.0, 382.0] {
            let v = (y - TOP) / (540.0 - TOP);
            let [x, y] = recovered.sample(0.0, v);
            assert!((x - edge(y)).abs() < 2.8, "boundary at {x}, {y}");
            assert_eq!(recovered.sample(0.5, v), predicted.sample(0.5, v));
        }
        Ok(())
    }

    #[test]
    fn locates_fold_tip_at_the_intersection_of_two_observed_arms() -> Result<()> {
        let right = |y: f64| {
            683.0
                + if y < 299.0 {
                    0.67 * (y - 299.0)
                } else {
                    -0.16 * (y - 299.0)
                }
        };
        let image = photo(|x, y| {
            if (70.0..=540.0).contains(&y) && x >= LEFT && x <= right(y) {
                0.78
            } else {
                0.21
            }
        })?;
        let (width, height) = (37, 97);
        let predicted = Grid {
            width,
            height,
            points: (0..height)
                .flat_map(|i| {
                    (0..width).map(move |j| {
                        let v = unit_position(i, height);
                        let u = unit_position(j, width);
                        let y = TOP + v * (540.0 - TOP);
                        let t = y - 302.0;
                        let rounded = 683.0 + 0.255 * t - 0.415 * (t * t + 14.0_f64.powi(2)).sqrt();
                        [LEFT + u * (rounded - LEFT), y]
                    })
                })
                .collect(),
        };
        let recovered = recover_margins(&predicted, &image)?.expect("visible arms of the crease");
        let p = recovered
            .points
            .chunks_exact(width)
            .map(|p| p[width - 1])
            .max_by(|a, b| a[0].total_cmp(&b[0]))
            .unwrap();
        assert!((p[0] - 683.0).hypot(p[1] - 299.0) < 2.8, "tip {p:?}");
        assert_eq!(recovered.sample(0.50, 0.50), predicted.sample(0.50, 0.50));
        assert!(recovered.validate()? > 0.0);
        Ok(())
    }

    #[test]
    fn recovers_small_exposed_offsets_on_top_and_bottom_margins() -> Result<()> {
        let grid = grid(|_| 540.0);
        let image = photo(|x, y| {
            let top = if (180.0..450.0).contains(&x) {
                63.0
            } else {
                TOP
            };
            let bottom = if (505.0..650.0).contains(&x) {
                546.0
            } else {
                540.0
            };
            if (LEFT..=RIGHT).contains(&x) && (top..=bottom).contains(&y) {
                0.79
            } else {
                0.34
            }
        })?;
        let recovered = recover_margins(&grid, &image)?.expect("independently exposed margins");
        assert!(recovered.sample(0.40, 0.0)[1] < 65.0);
        assert!(recovered.sample(0.76, 1.0)[1] > 544.0);
        assert_eq!(recovered.sample(0.5, 0.5), grid.sample(0.5, 0.5));
        assert_eq!(recovered.sample(1.0, 1.0), grid.sample(1.0, 1.0));
        Ok(())
    }

    #[test]
    fn recovers_both_ends_of_a_fold_in_dark_surroundings() -> Result<()> {
        let grid = grid(|_| 540.0);
        let tip = |x: f64| (1.0 - ((x - 400.0) / 40.0).abs()).max(0.0);
        let folded = |both: bool| {
            photo(|x, y| {
                let top = 65.0 - 17.0 * tip(x);
                let bottom = 545.0 + if both { 16.0 * tip(x) } else { 0.0 };
                if (LEFT - 4.0..=RIGHT + 4.0).contains(&x) && (top..=bottom).contains(&y) {
                    0.42
                } else {
                    0.08
                }
            })
        };
        let image = folded(true)?;
        let refined = refine(&grid, &image)?.expect("visible tips on opposite edges");
        assert!((refined.sample(0.5, 0.0)[1] - 48.0).abs() < 3.0);
        assert!((refined.sample(0.5, 1.0)[1] - 561.0).abs() < 3.0);
        assert!((refined.sample(0.5, 0.5)[1] - 305.0).abs() < 1e-8);
        let one_tip = folded(false)?;
        let photo = Luminance {
            pixels: one_tip.data_typed()?,
            width: 800,
            height: 620,
        };
        assert!(silhouette::refine(&grid, &photo, 0.7).is_none());
        Ok(())
    }

    #[test]
    fn follows_a_front_corner_only_as_far_as_the_overlap_is_supported() -> Result<()> {
        let grid = grid(|_| 540.0);
        for difference in [0.07, 0.0] {
            let image = photo(|x, y| {
                let tip = (1.0 - ((x - 400.0) / 40.0).abs()).max(0.0);
                if (86.0..=724.0).contains(&x)
                    && (65.0 - 17.0 * tip..=545.0 + 16.0 * tip).contains(&y)
                {
                    0.45
                } else if (75.0..86.0).contains(&x) && (77.0..=545.0).contains(&y) {
                    0.45 - difference
                } else {
                    0.08
                }
            })?;
            let photo = Luminance {
                pixels: image.data_typed()?,
                width: 800,
                height: 620,
            };
            let (refined, visible) =
                silhouette::refine(&grid, &photo, 0.7).expect("two exposed fold tips");
            let upper = refined.sample(0.0, 0.15)[0];
            if difference > 0.0 {
                assert!((upper - 86.0).abs() < 1.5, "boundary at {upper}");
            } else {
                assert!((upper - LEFT).abs() < 1e-8);
            }
            assert!((refined.sample(0.0, 0.48)[0] - LEFT).abs() < 1e-8);
            assert!(!visible.contains(0.0, 0.15));
        }
        Ok(())
    }

    #[test]
    fn trims_a_backing_sheet_without_moving_the_printed_interior() -> Result<()> {
        let grid = grid(|x| slanted_bottom(x) + 20.0);
        let photo = photo(|x, y| {
            if !(LEFT..=RIGHT).contains(&x) || y < TOP {
                0.25
            } else if y <= slanted_bottom(x) {
                0.78
            } else if (260.0..560.0).contains(&x) {
                0.91 // A brighter sheet under the front document.
            } else {
                0.25
            }
        })?;
        let refined = refine(&grid, &photo)?.expect("supported overscan should be corrected");

        for i in 0..grid.width {
            let [x, y] = refined.get(i, grid.height - 1);
            assert!((y - slanted_bottom(x)).abs() < 1.0);
            for j in 0..(grid.height * 4 / 5) {
                assert_eq!(refined.get(i, j), grid.get(i, j));
            }
        }
        assert!(refined.validate().is_ok());

        Ok(())
    }

    #[test]
    fn keeps_an_aligned_curved_boundary_even_next_to_a_straight_printed_rule() -> Result<()> {
        let grid = grid(curved_bottom);
        let photo = photo(|x, y| {
            if !(LEFT..=RIGHT).contains(&x) || !(TOP..=curved_bottom(x)).contains(&y) {
                0.25
            } else if (-5.0..=-3.0).contains(&(y - slanted_bottom(x))) {
                0.18
            } else {
                0.78
            }
        })?;

        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }

    #[test]
    fn keeps_an_aligned_low_contrast_edge_with_a_printed_rule() -> Result<()> {
        let grid = grid(slanted_bottom);
        let photo = photo(|x, y| {
            let depth = slanted_bottom(x) - y;
            if !(LEFT..=RIGHT).contains(&x) || y < TOP {
                0.25
            } else if depth < 0.0 {
                0.79
            } else if (16.0..18.0).contains(&depth) {
                0.18
            } else {
                0.78
            }
        })?;

        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }

    #[test]
    fn trims_a_backing_sheet_when_only_both_ends_of_the_edge_are_visible() -> Result<()> {
        let grid = grid(curved_bottom);
        let photo = photo(|x, y| {
            if !(LEFT..=RIGHT).contains(&x) || y < TOP {
                0.25
            } else if y <= slanted_bottom(x) {
                0.82
            } else if (175.0..625.0).contains(&x) && y <= curved_bottom(x) + 10.0 {
                0.83
            } else {
                0.25
            }
        })?;

        let refined = refine(&grid, &photo)?.expect("visible ends bracket the overscan");
        for i in 0..grid.width {
            let [x, y] = refined.get(i, grid.height - 1);
            assert!((y - slanted_bottom(x)).abs() < 1.0);
            assert_eq!(
                refined.get(i, grid.height / 2),
                grid.get(i, grid.height / 2)
            );
        }

        Ok(())
    }

    #[test]
    fn does_not_infer_a_hidden_edge_from_only_one_visible_end() -> Result<()> {
        let grid = grid(curved_bottom);
        let photo = photo(|x, y| {
            if !(LEFT..=RIGHT).contains(&x) || y < TOP {
                0.25
            } else if y <= slanted_bottom(x) {
                0.82
            } else if x >= 175.0 && y <= curved_bottom(x) + 10.0 {
                0.83
            } else {
                0.25
            }
        })?;
        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }

    #[test]
    fn preserves_a_supported_bowed_edge_just_outside_the_predicted_boundary() -> Result<()> {
        let bottom = |x: f64| {
            let middle = ((x - 170.0).min(630.0 - x) / 230.0).max(0.0);
            slanted_bottom(x) + 25.0 * (middle * std::f64::consts::FRAC_PI_2).sin()
        };
        let grid = grid(|x| bottom(x) - 6.0);
        let photo = photo(|x, y| {
            if (LEFT..=RIGHT).contains(&x) && (TOP..=bottom(x)).contains(&y) {
                0.82
            } else {
                0.25
            }
        })?;
        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }

    #[test]
    fn traces_a_bowed_side_in_and_out_without_shifting_the_interior() -> Result<()> {
        let grid = grid(|_| 540.0);
        let right = |y: f64| {
            let t = (y - TOP) / (540.0 - TOP);
            RIGHT + 19.0 * (2.0 * std::f64::consts::PI * t).sin()
        };
        let photo = photo(|x, y| {
            if (TOP..=540.0).contains(&y) && (LEFT..=right(y)).contains(&x) {
                0.81
            } else {
                0.30
            }
        })?;
        let refined = refine(&grid, &photo)?.expect("visible bowed side should be traced");

        for j in 3..grid.height - 3 {
            let [x, y] = refined.get(grid.width - 1, j);
            assert!((x - right(y)).abs() < 3.0, "boundary at {y}: {x}");
            assert_eq!(refined.get(grid.width / 2, j), grid.get(grid.width / 2, j));
        }
        assert!(refined.validate().is_ok());

        Ok(())
    }

    #[test]
    fn extends_an_anchored_trace_across_similarly_bright_paper() -> Result<()> {
        let grid = grid(|_| 540.0);
        let mut photo = photo(|_, _| 0.81)?;
        for (i, pixel) in photo.data_typed_mut::<Vec3f>()?.iter_mut().enumerate() {
            let (x, y) = ((i % 800) as f64, (i / 800) as f64);
            let t = (y - TOP) / (540.0 - TOP);
            let right = RIGHT + 19.0 * (std::f64::consts::TAU * t).sin();
            if x > right {
                *pixel = if (0.62..0.83).contains(&t) {
                    Vec3f::from([0.832, 0.788, 0.832])
                } else {
                    Vec3f::from([0.30; 3])
                };
            }
        }

        let refined = refine(&grid, &photo)?.expect("visible ends anchor the side");
        let [x, y] = refined.get(grid.width - 1, 32);
        let expected = RIGHT + 19.0 * (std::f64::consts::TAU * (y - TOP) / (540.0 - TOP)).sin();
        assert!((x - expected).abs() < 3.0, "boundary at {y}: {x}");

        for pixel in photo.data_typed_mut::<Vec3f>()? {
            if pixel[0] == 0.30 {
                *pixel = Vec3f::from([0.832, 0.788, 0.832]);
            }
        }
        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }

    #[test]
    fn side_trace_does_not_follow_a_dark_vertical_line_on_paper() -> Result<()> {
        let grid = grid(|_| 540.0);
        let photo = photo(|x, y| {
            if (TOP..=540.0).contains(&y) && (LEFT..=740.0).contains(&x) {
                if (707.0..=709.0).contains(&x) {
                    0.15
                } else {
                    0.81
                }
            } else {
                0.80
            }
        })?;
        assert!(refine(&grid, &photo)?.is_none());

        Ok(())
    }
}
