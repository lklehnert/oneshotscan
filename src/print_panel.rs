//! Paired print edges constrain local scale as well as translation.

use crate::{geometry::Grid, raster::unit_position};

pub struct Panel {
    start: f64,
    step: f64,
    edges: [f64; 2],
    offsets: Vec<[f64; 2]>,
}

pub struct Observation {
    pub along: f64,
    pub edges: [f64; 2],
    pub strength: f64,
    pub solid: bool,
}

impl Panel {
    pub fn fit(
        points: &[Observation],
        along_size: usize,
        across_size: usize,
        spacing: f64,
    ) -> Option<(Self, f64)> {
        let start = points.first()?.along;
        let span = points.last()?.along - start;
        let along = (along_size - 1) as f64;
        let across = (across_size - 1) as f64;
        if span < 0.67 * along || (points.len() as f64) < 0.82 * span / spacing {
            return None;
        }

        let mut widths: Vec<_> = points.iter().map(|p| p.edges[1] - p.edges[0]).collect();
        widths.sort_unstable_by(f64::total_cmp);
        let width = widths[widths.len() / 2];
        if !(0.075 * across..=0.27 * across).contains(&width)
            || widths[0] < 0.74 * width
            || widths[widths.len() - 1] > 1.26 * width
        {
            return None;
        }

        let solid = points.iter().filter(|p| p.solid).count();
        let score = points.iter().map(|p| p.strength).sum::<f64>();
        if solid * 10 < 9 * points.len() || score < 47.0 * points.len() as f64 {
            return None;
        }

        let target = std::array::from_fn(|i| {
            let mut values: Vec<_> = points.iter().map(|p| p.edges[i]).collect();
            values.sort_unstable_by(f64::total_cmp);
            values[values.len() / 2]
        });

        // Withhold alternate samples. The shape of each flank and, critically,
        // the width between them must be predictable independently of noise.
        let mut before = [0.0; 3];
        let mut after = [0.0; 3];
        for (i, point) in points.iter().enumerate().skip(1).take(points.len() - 2) {
            let fit = local_fit(
                points.iter().skip(1 - i % 2).step_by(2),
                point.along,
                2.5 * spacing,
            );
            for (errors, prediction) in [(&mut before, target), (&mut after, fit)] {
                let a = point.edges[0] - prediction[0];
                let b = point.edges[1] - prediction[1];
                errors[0] += a * a;
                errors[1] += b * b;
                errors[2] += (b - a).powi(2);
            }
        }

        let count = (points.len() - 2) as f64;
        if before[2] < 4.0 * count
            || after[2] >= 0.72 * before[2]
            || (0..2).any(|i| after[i] > (0.88 * before[i]).max(3.0 * count))
        {
            return None;
        }

        let steps = (2.0 * span / spacing).ceil() as usize;
        let offsets = (0..=steps)
            .map(|i| {
                let position = start + span * unit_position(i, steps + 1);
                let edges = local_fit(points.iter(), position, 1.7 * spacing);
                std::array::from_fn(|j| ((edges[j] - target[j]) / across).clamp(-0.026, 0.026))
            })
            .collect();

        Some((
            Self {
                start: start / along,
                step: span / (along * steps as f64),
                edges: target.map(|p| p / across),
                offsets,
            },
            score,
        ))
    }

    pub fn displacement(&self, along: f64, across: f64) -> f64 {
        let t = ((along - self.start) / self.step).clamp(0.0, (self.offsets.len() - 1) as f64);
        let i = (t as usize).min(self.offsets.len() - 2);
        let a = t - i as f64;
        let offsets: [f64; 2] =
            std::array::from_fn(|j| self.offsets[i][j] * (1.0 - a) + self.offsets[i + 1][j] * a);

        let [left, right] = self.edges;
        let u = ((across - left) / (right - left)).clamp(0.0, 1.0);
        let delta = offsets[0] * (1.0 - u) + offsets[1] * u;
        let outside = (along - self.start - t * self.step).abs();
        let away = (left - across).max(across - right).max(0.0);
        let local = (-0.5 * ((outside / 0.045).powi(2) + (away / 0.095).powi(2))).exp();
        let taper = |p: f64| ((p.min(1.0 - p) - 0.003) / 0.018).clamp(0.0, 1.0);
        delta * local * taper(across) * taper(along)
    }
}

fn local_fit<'a>(
    points: impl Iterator<Item = &'a Observation>,
    position: f64,
    radius: f64,
) -> [f64; 2] {
    let (mut weight, mut x, mut xx) = (0.0, 0.0, 0.0);
    let (mut y, mut xy) = ([0.0; 2], [0.0; 2]);
    for point in points {
        let d = (point.along - position) / radius;
        let k = (-2.0 * d * d).exp();
        weight += k;
        x += k * d;
        xx += k * d * d;
        for (i, edge) in point.edges.into_iter().enumerate() {
            y[i] += k * edge;
            xy[i] += k * d * edge;
        }
    }

    let determinant = weight * xx - x * x;
    std::array::from_fn(|i| {
        if determinant > 1e-8 {
            (xx * y[i] - x * xy[i]) / determinant
        } else {
            y[i] / weight.max(1e-12)
        }
    })
}

pub fn compose(grid: &Grid, field: impl Fn(f64, f64) -> [f64; 2]) -> Option<Grid> {
    compose_subdivided(grid, [3, 3], field)
}

pub(crate) fn compose_at_least(
    grid: &Grid,
    [minimum_width, minimum_height]: [usize; 2],
    field: impl Fn(f64, f64) -> [f64; 2],
) -> Option<Grid> {
    let columns = (minimum_width - 1).div_ceil(grid.width - 1).max(1);
    let rows = (minimum_height - 1).div_ceil(grid.height - 1).max(1);
    compose_subdivided(grid, [columns, rows], field)
}

fn compose_subdivided(
    grid: &Grid,
    [columns, rows]: [usize; 2],
    field: impl Fn(f64, f64) -> [f64; 2],
) -> Option<Grid> {
    // Integer subdivisions retain the original edge nodes and leave
    // rendering to the final pass.
    let (width, height) = (columns * (grid.width - 1) + 1, rows * (grid.height - 1) + 1);
    let mut offsets = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (unit_position(x, width), unit_position(y, height));
            let offset = if x == 0 || y == 0 || x == width - 1 || y == height - 1 {
                [0.0; 2]
            } else {
                field(u, v)
            };
            offsets.push(offset);
        }
    }

    // Bound the extra compression and shear introduced in the output chart.
    let mut strain: f64 = 0.53;
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            let [a, b] = offsets[i];
            let mut bound = |j, cells| {
                let [c, d]: [f64; 2] = offsets[j];
                strain = strain.max((a - c).abs().max((b - d).abs()) * cells as f64);
            };
            if x + 1 < width {
                bound(i + 1, width - 1);
            }
            if y + 1 < height {
                bound(i + width, height - 1);
            }
        }
    }

    let strength = 0.53 / strain;
    let points = offsets
        .into_iter()
        .enumerate()
        .map(|(i, [dx, dy])| {
            let (u, v) = (
                unit_position(i % width, width),
                unit_position(i / width, height),
            );
            grid.sample(u + strength * dx, v + strength * dy)
        })
        .collect();
    let mesh = Grid {
        width,
        height,
        points,
    };
    mesh.validate().ok()?;
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn printed_points() -> Vec<Observation> {
        (2..46)
            .map(|i| {
                let along = f64::from(i * 25);
                let bend = (-0.5 * ((along - 1000.0) / 70.0).powi(2)).exp();
                Observation {
                    along,
                    edges: [301.0 + 13.0 * bend, 421.0 + 2.0 * bend],
                    strength: 80.0,
                    solid: true,
                }
            })
            .collect()
    }

    #[test]
    fn restores_width_at_a_local_fold_without_altering_the_boundary() {
        let (width, height) = (31, 45);
        let grid = Grid {
            width,
            height,
            points: (0..height)
                .flat_map(|y| {
                    (0..width).map(move |x| [unit_position(x, width), unit_position(y, height)])
                })
                .collect(),
        };
        let (panel, _) = Panel::fit(&printed_points(), 1201, 801, 25.0).expect("coherent fold");
        let corrected = compose(&grid, |u, v| [panel.displacement(v, u), 0.0]).unwrap();

        let features = |y| {
            [301.0, 331.0, 391.0, 421.0].map(|x| corrected.sample(x / 800.0, y / 1200.0)[0] * 800.0)
        };
        let flat = features(500.0);
        let folded = features(1000.0);
        for (p, x) in flat.into_iter().zip([301.0, 331.0, 391.0, 421.0]) {
            assert!((p - x).abs() < 0.4);
        }
        for (p, x) in folded.into_iter().zip([314.0, 341.25, 395.75, 423.0]) {
            assert!((p - x).abs() < 1.3);
        }

        for i in 0..=120 {
            let t = unit_position(i, 121);
            for [u, v] in [[0.0, t], [1.0, t], [t, 0.0], [t, 1.0]] {
                let [x, y] = corrected.sample(u, v);
                assert!((x - u).abs() < 1e-12 && (y - v).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn declines_flat_or_incoherently_varying_width() {
        let mut points = printed_points();
        for point in &mut points {
            point.edges = [301.0, 421.0];
        }
        assert!(Panel::fit(&points, 1201, 801, 25.0).is_none());

        for point in points.iter_mut().step_by(2) {
            point.edges[0] += 10.0;
        }
        assert!(Panel::fit(&points, 1201, 801, 25.0).is_none());
    }
}
