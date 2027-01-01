//! Correct a missed outer paper edge only when the photograph supports a long,
//! coherent straight boundary. A curved or ambiguous edge stays with UVDoc.

use anyhow::Result;
use opencv::{core::Vec3f, prelude::*};

use crate::{
    geometry::Grid,
    raster::{Bilinear, Xy, unit_position},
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

pub fn refine(grid: &Grid, source: &impl MatTraitConstManual) -> Result<Option<Grid>> {
    let photo = Luminance {
        pixels: source.data_typed()?,
        width: source.cols() as usize,
        height: source.rows() as usize,
    };
    let unit = (photo.width.max(photo.height) as f64 / 1700.0).max(0.7);

    let mut result = None;
    for side in [Side::Top, Side::Bottom, Side::Left, Side::Right] {
        let current = result.as_ref().unwrap_or(grid);
        let Some(line) = find_edge(current, &photo, side, unit) else {
            continue;
        };

        let candidate = apply(current, side, line);
        if candidate.validate().is_ok() {
            result = Some(candidate);
        }
    }

    Ok(result)
}

fn find_edge(grid: &Grid, photo: &Luminance<'_>, side: Side, unit: f64) -> Option<Line> {
    let probes: [_; PROBES] = std::array::from_fn(|i| {
        let (edge, inward, _) = side.ray(grid, 0.025 + 0.95 * unit_position(i, PROBES));
        (edge, candidates(photo, edge, inward, unit))
    });
    let tolerance = 3.0 * unit;

    let mut best = None;
    let mut best_score = 0.0;
    let first = probes[..QUARTER]
        .iter()
        .step_by(4)
        .flat_map(|(_, peaks)| peaks);
    let last = probes[3 * QUARTER..]
        .iter()
        .step_by(4)
        .flat_map(|(_, peaks)| peaks);

    for start in first {
        for end in last.clone() {
            let line = Line::through(start.at, end.at);
            let scores: [f64; 4] = std::array::from_fn(|quarter| {
                probes[quarter * QUARTER..(quarter + 1) * QUARTER]
                    .iter()
                    .map(|(_, peaks)| {
                        peaks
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
                            .filter(|(_, peaks)| {
                                peaks.iter().any(|peak| {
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
        .filter(|(edge, peaks)| {
            line.distance(*edge).abs() > 2.0 * tolerance
                && peaks.iter().any(|peak| {
                    let [dx, dy] = subtract(peak.at, *edge);
                    dx.hypot(dy) <= tolerance && peak.contrast >= 0.5
                })
        })
        .count();
    if supported >= 2 * PROBES / 3 {
        return None;
    }

    let mut offsets = [0.0; 17];
    for i in 0..offsets.len() {
        let (edge, inward, thickness) = side.ray(grid, unit_position(i, offsets.len()));
        let offset = line.offset(edge, inward);
        // Do not chase a neighboring sheet or extrapolate well beyond the
        // evidence at a corner. Small negative offsets are tolerated here,
        // but never applied: the correction only removes overscan.
        if !(-8.0 * unit..=SEARCH_RADIUS as f64 * unit).contains(&offset)
            || offset.abs() > 0.055 * thickness
            || dot(line.normal, inward).abs() < 0.5
        {
            return None;
        }
        offsets[i] = offset;
    }

    offsets.sort_unstable_by(f64::total_cmp);
    (offsets[offsets.len() / 2] >= 12.0 * unit).then_some(line)
}

fn candidates(photo: &Luminance<'_>, edge: Xy, inward: Xy, unit: f64) -> Vec<Candidate> {
    let samples: [_; 2 * SEARCH_RADIUS + 1] = std::array::from_fn(|i| {
        let distance = (i as f64 - SEARCH_RADIUS as f64) * unit;
        photo.at(advance(edge, inward, distance))
    });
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
        let distance = (i as f64 + 2.5 - SEARCH_RADIUS as f64) * unit;
        peaks.push((distance, contrast.abs(), sustained));
    }

    peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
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
                    contrast: (contrast / 0.07).min(1.0),
                    sustained,
                },
            ));
        }
        if selected.len() == 4 {
            break;
        }
    }

    selected.into_iter().map(|(_, peak)| peak).collect()
}

fn apply(grid: &Grid, side: Side, line: Line) -> Grid {
    let mut result = grid.clone();
    let vertical = matches!(side, Side::Top | Side::Bottom);
    let length = if vertical { grid.width } else { grid.height };
    let cross = if vertical { grid.height } else { grid.width };

    for i in 0..length {
        let along = unit_position(i, length);
        let (edge, inward, _) = side.ray(grid, along);
        let offset = line.offset(edge, inward).max(0.0);

        for j in 0..cross {
            let depth = unit_position(j, cross);
            if depth >= MARGIN_DEPTH {
                break;
            }

            // Move the existing grid only near the margin, with zero derivative
            // where the correction rejoins the untouched interior.
            let t = 1.0 - depth / MARGIN_DEPTH;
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
}
