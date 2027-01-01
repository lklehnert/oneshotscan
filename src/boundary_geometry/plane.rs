//! Verify a flat sheet directly in the photograph. A single radial lens term
//! must explain all four edge profiles, including short stretches between
//! corners. Curved or poorly supported edges retain the surface estimate.

use super::{
    Bilinear, Grid, Line, Luminance, Side, Xy, advance, dot, junctions::intersection, subtract,
    unit_position,
};
use crate::crease_geometry::Perspective;
use anyhow::Result;
use opencv::prelude::*;
use serde::Serialize;

// Fifteen independent five-point sections on each side, excluding corners.
const SAMPLES: usize = 75;
const SIDES: [Side; 4] = [Side::Top, Side::Bottom, Side::Left, Side::Right];

#[derive(Serialize)]
pub(crate) struct Plane {
    radial: f64,
    inliers: [usize; 4],
    median_error: [f64; 4],
    section_error: f64,
}

#[derive(Clone, Copy)]
struct Observation {
    point: Xy,
    strength: f64,
    weight: f64,
}

fn transition(photo: &Luminance<'_>, point: Xy, normal: Xy, step: f64) -> Observation {
    let profile: [_; 45] = std::array::from_fn(|i| {
        let at = advance(point, normal, (i as f64 - 22.) * step);
        let taps = Bilinear::at(at, photo.width, photo.height);
        taps.inside.then(|| {
            std::array::from_fn::<_, 3, _>(|c| {
                255. * taps.sample(|j| f64::from(photo.pixels[j][c]))
            })
        })
    });
    let norm = |v: [f64; 3]| (v.iter().map(|x| x * x).sum::<f64>() / 3.).sqrt();
    let response = |i: usize| -> Option<(f64, f64)> {
        let difference = |d: usize| -> Option<[f64; 3]> {
            let a = profile[i + d]?;
            let b = profile[i - d]?;
            Some(std::array::from_fn(|c| a[c] - b[c]))
        };
        let near = norm(difference(2)?);
        let [a, b, c] = [difference(4)?, difference(6)?, difference(8)?];
        let far = norm(std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.));
        let position = (i as f64 - 22.) / 11.;
        Some((
            (near + 0.28 * far) * (-0.5 * position * position).exp(),
            far,
        ))
    };
    let scores: [_; 27] = std::array::from_fn(|i| response(i + 9).unwrap_or_default());
    let i = (1..26)
        .max_by(|&a, &b| scores[a].0.total_cmp(&scores[b].0))
        .unwrap();
    let (center, sustained) = scores[i];
    let left = scores[i - 1].0;
    let right = scores[i + 1].0;
    let peak = (0.5 * (right - left) / (2. * center - left - right).max(0.01)).clamp(-0.5, 0.5);
    let strength = (center / 50.).min(1.) * (sustained / 45.).min(1.);
    Observation {
        point: advance(point, normal, (i as f64 - 13. + peak) * step),
        strength,
        weight: strength,
    }
}

fn fine_transition(photo: &Luminance<'_>, point: Xy, normal: Xy, step: f64) -> Observation {
    // A small sheet may have just a few pixels between the paper and
    // its shadow. Average along the tangent before locating the rise
    // onto the lighter side. A shadow by itself has weak support.
    let mut profile = [0.; 49];
    let tangent = [normal[1], -normal[0]];
    for (i, y) in profile.iter_mut().enumerate() {
        let center = advance(point, normal, (i as f64 - 24.) * step);
        for delta in [-2., 0., 2.] {
            let taps = Bilinear::at(
                advance(center, tangent, delta * step),
                photo.width,
                photo.height,
            );
            if !taps.inside {
                return Observation {
                    point,
                    strength: 0.,
                    weight: 0.,
                };
            }
            *y += 85.
                * taps.sample(|j| photo.pixels[j].iter().map(|&v| f64::from(v)).sum::<f64>() / 3.);
        }
    }
    let score = |i: usize| {
        let gradient = profile[i + 2] - profile[i - 2];
        let delta = profile[i + 5] - profile[i - 5];
        let paper = (profile[i + 3].min(profile[i + 5]) / 155.).clamp(0., 1.);
        (gradient + 0.32 * delta) * paper * (-0.5 * ((i as f64 - 24.) / 12.).powi(2)).exp()
    };
    let i = (7..42)
        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
        .unwrap();
    let (a, b, c) = (score(i - 1), score(i), score(i + 1));
    let shift = (0.5 * (c - a) / (2. * b - a - c).max(0.01)).clamp(-0.5, 0.5);
    let strength =
        (b / 25.).clamp(0., 1.) * ((profile[i + 4] - profile[i - 4]) / 19.).clamp(0., 1.);
    Observation {
        point: advance(point, normal, (i as f64 - 24. + shift) * step),
        strength,
        weight: strength,
    }
}

type Edge = [Observation; SAMPLES];

fn observe(grid: &Grid, photo: &Luminance<'_>, step: f64, side: Side, compact: bool) -> Edge {
    let at = |i: usize| {
        let [u, v] = side.coordinates(i as f64 / 80., 0.);
        grid.sample(u, v)
    };
    std::array::from_fn(|i| {
        let index = i + 3;
        let normal = Line::through(at(index - 1), at(index + 1)).normal;
        let point = at(index);
        if compact {
            let sign = dot(normal, subtract(grid.sample(0.5, 0.5), point)).signum();
            fine_transition(photo, point, normal.map(|v| sign * v), step)
        } else {
            transition(photo, point, normal, step)
        }
    })
}

// Normalized coordinates keep both the optical coefficient and its numerical
// derivative independent of the photograph's resolution.
struct Lens {
    center: Xy,
    radius: f64,
}

impl Lens {
    fn normalize(&self, point: Xy) -> Xy {
        subtract(point, self.center).map(|p| p / self.radius)
    }
    fn project(&self, point: Xy, radial: f64) -> Xy {
        advance(
            self.center,
            point,
            self.radius * (1. + radial * dot(point, point)),
        )
    }
}

fn undistort(point: Xy, radial: f64) -> Xy {
    let coefficient = radial * dot(point, point);
    let mut scale = 1.;
    for _ in 0..7 {
        let shift = coefficient * scale * scale;
        scale -= (scale * (1. + shift) - 1.) / (1. + 3. * shift).max(0.16);
        scale = scale.clamp(0.65, 1.52);
    }
    point.map(|p| p * scale)
}

// Weighted orthogonal least squares, allowing arbitrary page rotations.
fn fit(edge: &Edge, radial: f64) -> Option<(Line, [f64; SAMPLES])> {
    let points = edge.map(|s| undistort(s.point, radial));
    let total = edge.iter().map(|s| s.weight).sum::<f64>();
    if total < 3. {
        return None;
    }
    let origin = std::array::from_fn(|i| {
        edge.iter()
            .zip(points)
            .map(|(s, p)| s.weight * p[i])
            .sum::<f64>()
            / total
    });
    let mut diff = 0.;
    let mut cross = 0.;
    for (s, p) in edge.iter().zip(points) {
        let [x, y] = subtract(p, origin);
        diff += s.weight * (x * x - y * y);
        cross += s.weight * 2. * x * y;
    }
    let angle = 0.5 * cross.atan2(diff);
    let mut normal = [-angle.sin(), angle.cos()];
    let [x, y] = subtract(points[SAMPLES - 1], points[0]);
    if dot(normal, [-y, x]) < 0. {
        normal = normal.map(|v| -v);
    }
    let line = Line { origin, normal };
    Some((line, points.map(|p| line.distance(p))))
}

fn estimate(edges: &mut [Edge; 4], scale: f64) -> Option<f64> {
    let mut radial = 0.;
    // Alternate a scalar Gauss-Newton lens fit with robust edge reweighting.
    for radius in [1.5, 0.7, 0.4, 0.35] {
        for _ in 0..6 {
            let mut curvature = 0.015 * 0.015;
            let mut slope = radial * curvature;
            for edge in edges.iter() {
                let (_, errors) = fit(edge, radial)?;
                let (_, next) = fit(edge, radial + 1e-5)?;
                for ((sample, e), n) in edge.iter().zip(errors).zip(next) {
                    let derivative = (n - e) / 1e-5;
                    slope += sample.weight * derivative * e;
                    curvature += sample.weight * derivative * derivative;
                }
            }
            let step = slope / curvature;
            radial = (radial - step).clamp(-0.137, 0.25);
            if step.abs() < 1e-6 {
                break;
            }
        }
        for edge in edges.iter_mut() {
            let (_, errors) = fit(edge, radial)?;
            for (s, e) in edge.iter_mut().zip(errors) {
                s.weight = s.strength / (1. + (e * scale / radius).powi(2));
            }
        }
    }
    Some(radial)
}

fn verify(mut edges: [Edge; 4], span: f64, compact: bool) -> Option<(Perspective, Lens, Plane)> {
    let center = std::array::from_fn(|i| {
        edges.iter().flatten().map(|s| s.point[i]).sum::<f64>() / (4 * SAMPLES) as f64
    });
    let radius = edges
        .iter()
        .flatten()
        .map(|s| {
            let [x, y] = subtract(s.point, center);
            x.hypot(y)
        })
        .fold(0., f64::max);
    let lens = Lens { center, radius };
    if radius < 1. || !radius.is_finite() {
        return None;
    }
    for edge in &mut edges {
        if edge.iter().filter(|s| s.strength > 0.25).count() < 56 {
            return None;
        }
        for sample in edge {
            sample.point = lens.normalize(sample.point);
        }
    }
    // All geometric error limits refer to an 800 px photograph.
    let scale = 800. * radius / span;
    let radial = estimate(&mut edges, scale)?;
    let mut report = Plane {
        radial,
        inliers: [0; 4],
        median_error: [0.; 4],
        section_error: 0.,
    };
    let mut sections = Vec::new();
    let mut lines = Vec::new();
    for (index, edge) in edges.iter().enumerate() {
        let (line, errors) = fit(edge, radial)?;
        // A crease near a corner can fit inside the two sections normally
        // discarded as outliers. Look for an inclined run of strong edge
        // observations. A parallel shadow can have a large constant offset.
        if errors
            .windows(8)
            .zip(edge.windows(8))
            .any(|(run, samples)| {
                let direction = run[0].signum();
                samples.iter().all(|p| p.strength > 0.55)
                    && run.iter().all(|e| direction * e * scale > 0.95)
                    && (run[7] - run[0]).abs() * scale > 1.
            })
        {
            return None;
        }
        lines.push(line);
        let mut distances = errors.map(|e| e.abs() * scale);
        for block in distances.chunks_exact_mut(5) {
            sections.push(*block.select_nth_unstable_by(2, f64::total_cmp).1);
        }
        report.inliers[index] = edge
            .iter()
            .zip(errors)
            .filter(|(s, e)| s.strength > 0.25 && e.abs() * scale < 1.)
            .count();
        report.median_error[index] = *distances
            .select_nth_unstable_by(SAMPLES / 2, f64::total_cmp)
            .1;
        if report.inliers[index] < 56 || report.median_error[index] > 0.4 {
            return None;
        }
    }
    // Reject even a localized kink if it persists over several sections.
    sections.sort_unstable_by(f64::total_cmp);
    report.section_error = sections[sections.len() - 3];
    if compact {
        // At this scale a single unsupported interval matters. Require
        // accurate observations on at least three full edges as well.
        if radial.abs() > 0.03
            || sections.last().copied()? > 0.8
            || report.median_error.iter().filter(|&&e| e <= 0.20).count() < 3
        {
            return None;
        }
    } else if report.section_error > 0.8 {
        return None;
    }
    let corner = |a: usize, b: usize| intersection(lines[a], lines[b], 0.2);
    let transform =
        Perspective::from_corners([corner(0, 2)?, corner(0, 3)?, corner(1, 2)?, corner(1, 3)?])?;
    Some((transform, lens, report))
}

pub(crate) fn refine(grid: &Grid, source: &Mat) -> Result<Option<(Grid, Plane)>> {
    let photo = Luminance {
        pixels: source.data_typed()?,
        width: source.cols() as usize,
        height: source.rows() as usize,
    };
    let span = photo.width.max(photo.height) as f64;
    let step = (0.45 * span / 850.).max(0.4);
    let edges = SIDES.map(|side| observe(grid, &photo, step, side, false));
    let (projection, limit) = if let Some(model) = verify(edges, span, false) {
        (model, 0.04 * span)
    } else {
        let center = grid.sample(0.5, 0.5);
        let extent = grid
            .points
            .iter()
            .map(|&point| {
                let [x, y] = subtract(point, center);
                2. * x.abs().max(y.abs())
            })
            .fold(0., f64::max);
        if extent >= 0.5 * span {
            return Ok(None);
        }
        let step = (0.00072 * extent).max(0.49);
        let edges = SIDES.map(|side| observe(grid, &photo, step, side, true));
        // Normalize to the paper size with a pixel noise floor for small pages.
        let Some(model) = verify(edges, extent.max(1200.), true) else {
            return Ok(None);
        };
        (model, 0.055 * extent)
    };
    let (transform, lens, review) = projection;
    let mut candidate = grid.clone();
    for (i, p) in candidate.points.iter_mut().enumerate() {
        let u = unit_position(i % grid.width, grid.width);
        let v = unit_position(i / grid.width, grid.height);
        let point = lens.project(transform.at(u, v), review.radial);
        let [dx, dy] = subtract(point, *p);
        if dx.hypot(dy) > limit {
            return Ok(None);
        }
        *p = point;
    }
    Ok(candidate.validate().ok().map(|_| (candidate, review)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::Vec3f;

    #[test]
    fn estimates_common_lens_distortion_but_rejects_an_isolated_fold() {
        let lens = Lens {
            center: [320., 400.],
            radius: 400.,
        };
        let radial = -0.052;
        let point = |u: f64, v: f64| lens.project([u - 0.5, 1.6 * (v - 0.5)], radial);
        let mut edges = SIDES.map(|side| {
            std::array::from_fn(|i| {
                let [u, v] = side.coordinates((i + 3) as f64 / 80., 0.);
                Observation {
                    point: point(u, v),
                    weight: 1.,
                    strength: 1.,
                }
            })
        });
        let (transform, estimate, review) = verify(edges, 800., false).unwrap();
        for (u, v) in [(0., 0.), (0.7, 0.2), (1., 1.)] {
            let [x, y] = subtract(
                estimate.project(transform.at(u, v), review.radial),
                point(u, v),
            );
            assert!(x.hypot(y) < 0.15);
        }
        let mut kink = edges;
        for (i, sample) in kink[1][30..40].iter_mut().enumerate() {
            sample.point[1] -= 6. - 0.5 * i as f64;
        }
        assert!(verify(kink, 800., false).is_none());
        for (i, sample) in edges[1].iter_mut().enumerate() {
            sample.point[1] -= (16. - i.abs_diff(37) as f64).max(0.);
        }
        assert!(verify(edges, 800., false).is_none());
    }

    #[test]
    fn small_low_contrast_sheet_needs_all_four_edges() -> Result<()> {
        let mut pixels = vec![Vec3f::from([0.72; 3]); 800 * 800];
        for row in pixels.chunks_exact_mut(800).take(560).skip(240) {
            row[270..530].fill(Vec3f::from([0.78; 3]));
        }
        let grid = Grid {
            width: 2,
            height: 2,
            points: vec![[268., 238.], [531., 238.], [268., 561.], [531., 561.]],
        };
        let input = |pixels: &[Vec3f]| Mat::new_rows_cols_with_data(800, 800, pixels)?.try_clone();
        let (corrected, _) = refine(&grid, &input(&pixels)?)?.expect("small sheet");
        let [x, y] = corrected.sample(0., 0.);
        assert!((x - 269.5).hypot(y - 239.5) < 0.6);
        for row in pixels.chunks_exact_mut(800).take(560).skip(240) {
            row[..270].fill(Vec3f::from([0.78; 3]));
        }
        assert!(refine(&grid, &input(&pixels)?)?.is_none());
        Ok(())
    }

    #[test]
    fn recovers_subpixel_boundary_only_with_four_visible_sides() -> Result<()> {
        let (w, h) = (500, 640);
        let mut pixels = vec![Vec3f::from([0.11; 3]); w * h];
        for row in pixels.chunks_exact_mut(w).take(580).skip(60) {
            row[50..450].fill(Vec3f::from([0.89; 3]));
        }
        let input = |pixels: &[Vec3f]| {
            Mat::new_rows_cols_with_data(h as i32, w as i32, pixels)?.try_clone()
        };
        let grid = Grid {
            width: 11,
            height: 11,
            points: (0..121)
                .map(|i| {
                    let u = unit_position(i % 11, 11);
                    let v = unit_position(i / 11, 11);
                    [51. + 398. * u + 7. * u * (1. - u), 58. + 520. * v]
                })
                .collect(),
        };
        let (corrected, _) = refine(&grid, &input(&pixels)?)?.unwrap();
        let [x, y] = corrected.sample(0.5, 0.5);
        assert!((x - 249.5).hypot(y - 319.5) < 0.5);
        for row in pixels.chunks_exact_mut(w).take(580).skip(60) {
            row[..50].fill(Vec3f::from([0.89; 3]));
        }
        assert!(refine(&grid, &input(&pixels)?)?.is_none());
        Ok(())
    }
}
