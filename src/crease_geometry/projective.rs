//! Recover two planar paper faces when a single measured crease spans the page.

use super::panels::Perspective;
use crate::{
    geometry::Grid,
    raster::{Xy, unit_position},
};

type Xyz = [f64; 3];

struct Rail {
    normal: Xy,
    offset: f64,
}

impl Rail {
    fn fit(points: &[Xy]) -> Option<Self> {
        let center = points.iter().fold([0.0; 2], |a, &b| add(a, b));
        let center = scale(center, 1.0 / points.len() as f64);
        let [xx, yy, xy] = points
            .iter()
            .map(|&p| {
                let [x, y] = sub(p, center);
                [x * x, y * y, x * y]
            })
            .fold([0.0; 3], |a, b| std::array::from_fn(|i| a[i] + b[i]));
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        let normal = [-angle.sin(), angle.cos()];
        (xx + yy > 1e-8).then_some(Self {
            normal,
            offset: dot(normal, center),
        })
    }

    fn distance(&self, p: Xy) -> f64 {
        dot(self.normal, p) - self.offset
    }

    fn intersection(&self, other: &Self) -> Option<Xy> {
        let [a, b] = self.normal;
        let [c, d] = other.normal;
        let determinant = a * d - b * c;
        (determinant.abs() >= 0.04).then_some([
            (self.offset * d - b * other.offset) / determinant,
            (a * other.offset - self.offset * c) / determinant,
        ])
    }
}

struct Faces {
    corners: [[Xy; 2]; 2],
    crease: [Xy; 2],
    previous: Xy,
    horizontal: bool,
}

impl Faces {
    fn observe(grid: &Grid, source: &[Xy], chart: &[Xy]) -> Option<Self> {
        let change = sub(*chart.last()?, chart[0]);
        let horizontal = change[0].abs() > change[1].abs();
        let axes = |[u, v]: Xy| if horizontal { [v, u] } else { [u, v] };
        let chart: Vec<_> = chart
            .iter()
            .copied()
            .map(axes)
            .filter(|p| (0.05..=0.95).contains(&p[1]))
            .collect();
        if chart.len() < 15 {
            return None;
        }
        let ([x, y], count) = (
            chart.iter().fold([0.0; 2], |a, &b| add(a, b)),
            chart.len() as f64,
        );
        let variance: f64 = chart.iter().map(|p| (p[1] - y / count).powi(2)).sum();
        let slope = chart
            .iter()
            .map(|p| (p[0] - x / count) * (p[1] - y / count))
            .sum::<f64>()
            / variance;
        let start = (x - slope * y) / count;
        let previous = [start, start + slope];
        if previous.iter().any(|p| !(0.085..=0.915).contains(p)) || slope.abs() > 0.44 {
            return None;
        }
        let length = norm(sub(source[0], *source.last()?));
        let crease = Rail::fit(source)?;
        if length < 100.0
            || source
                .iter()
                .any(|&p| crease.distance(p).abs() > 0.015 * length)
        {
            return None;
        }
        let mut corners = [[[0.0; 2]; 2]; 2];
        let mut ends = [[0.0; 2]; 2];
        for i in 0..2 {
            let at = |t| {
                let [u, v] = axes([t, i as f64]);
                grid.sample(u, v)
            };
            let now = previous[i];
            let mut candidates = [[0.0; 2]; 2];
            for j in 0..2 {
                let [start, end] = if j == 0 { [0.0, now] } else { [now, 1.0] };
                let samples: [_; 21] = std::array::from_fn(|k| {
                    let t = 0.10 + 0.80 * unit_position(k, 21);
                    at(start + (end - start) * t)
                });
                let rail = Rail::fit(&samples)?;
                let rms = (samples
                    .iter()
                    .map(|&p| rail.distance(p).powi(2))
                    .sum::<f64>()
                    / 21.0)
                    .sqrt();
                if rms > 0.004 * length {
                    return None;
                }
                let corner = at(j as f64);
                corners[i][j] = sub(corner, scale(rail.normal, rail.distance(corner)));
                candidates[j] = rail.intersection(&crease)?;
            }
            if norm(sub(candidates[0], candidates[1])) > 0.055 * length
                || candidates
                    .iter()
                    .any(|&p| norm(sub(p, at(now))) > 0.055 * length)
            {
                return None;
            }
            ends[i] = mix(candidates[0], candidates[1], 0.5);
        }
        Some(Self {
            corners,
            crease: ends,
            previous,
            horizontal,
        })
    }

    fn camera(&self, center: Xy, focal: f64) -> Option<(Xy, f64)> {
        let ray = |[x, y]: Xy| [(x - center[0]) / focal, (y - center[1]) / focal, 1.0];
        let mut spans = [[0.0; 2]; 2];
        let mut sides = [0.0; 2];
        for j in 0..2 {
            let [a, b] = self.corners.map(|row| ray(row[j]));
            let [c, d] = self.crease.map(ray);
            // The parallel rails determine one direction in each face.
            // Its other direction is perpendicular to it and lies in the
            // plane through the camera and the observed outer side.
            let across = unit(cross(cross(a, c), cross(b, d)))?;
            let along = unit(cross(cross(a, b), across))?;
            let normal = cross(across, along);
            let depths = [a, b, c, d].map(|p| dot3(p, normal));
            if depths
                .iter()
                .any(|x| x.abs() < 0.15 || x.signum() != depths[0].signum())
            {
                return None;
            }
            let [a, b, c, d]: [Xyz; 4] =
                std::array::from_fn(|i| [a, b, c, d][i].map(|x| x / depths[i]));
            let seam = length3(c, d);
            if seam < 0.05 {
                return None;
            }
            sides[j] = length3(a, b) / seam;
            spans[0][j] = length3(a, c) / seam;
            spans[1][j] = length3(b, d) / seam;
        }
        // The common fold length puts both reconstructions on one scale.
        // Opposite edges of the unfolded sheet should then agree in length.
        let rails = spans.map(|p| p[0] + p[1]);
        let mismatch = (rails[0] / rails[1]).ln().hypot((sides[0] / sides[1]).ln());
        let positions = std::array::from_fn(|i| spans[i][0] / rails[i]);
        mismatch.is_finite().then_some((positions, mismatch))
    }

    fn positions(&self, width: usize, height: usize) -> Option<Xy> {
        let span = width.max(height) as f64;
        let center = [width as f64 * 0.5, height as f64 * 0.5];
        let mut fits = Vec::new();
        for f in 0..16 {
            let focal = 0.6 * 4.0_f64.powf(f as f64 / 15.0);
            for x in [-0.12_f64, -0.06, 0.0, 0.06, 0.12] {
                for y in [-0.12_f64, -0.06, 0.0, 0.06, 0.12] {
                    if let Some((positions, error)) =
                        self.camera(add(center, scale([x, y], span)), focal * span)
                    {
                        let cost = error + 0.09 * x.hypot(y) + 0.005 * (focal / 1.2).ln().abs();
                        fits.push((cost, positions));
                    }
                }
            }
        }
        let best = fits.iter().map(|f| f.0).min_by(f64::total_cmp)?;
        if best > 0.048 {
            return None;
        }
        let mut positions = [0.0; 2];
        for (i, value) in positions.iter_mut().enumerate() {
            let mut candidates: Vec<_> = fits
                .iter()
                .filter(|f| f.0 < best + 0.012)
                .map(|f| f.1[i])
                .collect();
            candidates.sort_unstable_by(f64::total_cmp);
            if candidates.last()? - candidates.first()? > 0.045 {
                return None;
            }
            *value =
                0.5 * (candidates[candidates.len() / 2] + candidates[(candidates.len() - 1) / 2]);
        }
        let delta = sub(positions, self.previous);
        if delta[0] * delta[1] <= 0.0
            || delta.iter().any(|x| !(0.009..=0.155).contains(&x.abs()))
            || positions.iter().any(|x| !(0.09..=0.91).contains(x))
        {
            return None;
        }
        Some(positions)
    }

    fn render(&self, base: &Grid, [a, b]: Xy) -> Option<Grid> {
        let [[ll, lr], [rl, rr]] = self.corners;
        let [p, q] = self.crease;
        let maps = [
            Perspective::from_corners([ll, p, rl, q])?,
            Perspective::from_corners([p, lr, q, rr])?,
        ];
        let charts = [
            Perspective::from_corners([[0.0, 0.0], [a, 0.0], [0.0, 1.0], [b, 1.0]])?,
            Perspective::from_corners([[a, 0.0], [1.0, 0.0], [b, 1.0], [1.0, 1.0]])?,
        ];
        let axes = |[u, v]: Xy| if self.horizontal { [v, u] } else { [u, v] };
        let width = base.width.max(241);
        let height = base.height.max(241);
        let mut field = Grid {
            width,
            height,
            points: Vec::with_capacity(width * height),
        };
        let mut before = field.clone();
        for y in 0..height {
            for x in 0..width {
                let uv = [unit_position(x, width), unit_position(y, height)];
                let [u, v] = axes(uv);
                let cut = a + (b - a) * v;
                let side = usize::from(u > cut);
                let map = |i: usize, x: Xy| charts[i].inverse(x).map(|[t, s]| maps[i].at(t, s));
                let at = map(side, [u, v])?;
                let here = map(side, [cut, v])?;
                let other = map(1 - side, [cut, v])?;
                let weight = if side == 0 {
                    u / cut
                } else {
                    (1.0 - u) / (1.0 - cut)
                };
                field
                    .points
                    .push(add(at, scale(sub(other, here), 0.5 * weight)));
                before.points.push(base.sample(uv[0], uv[1]));
            }
        }
        preserve_outline(&mut field, base);
        let minimum = before.validate().ok()?;
        let candidate = field.points;
        for strength in [1.0, 0.65] {
            field.points = before
                .points
                .iter()
                .zip(&candidate)
                .map(|(&a, &b)| mix(a, b, strength))
                .collect();
            if field.validate().is_ok_and(|value| value >= 0.20 * minimum) {
                return Some(field);
            }
        }
        None
    }
}

fn preserve_outline(field: &mut Grid, base: &Grid) {
    let edge = |g: &Grid, vertical: bool, far: bool| -> Vec<Xy> {
        let count = if vertical { g.height } else { g.width };
        (0..count)
            .map(|i| {
                if vertical {
                    g.get(usize::from(far) * (g.width - 1), i)
                } else {
                    g.get(i, usize::from(far) * (g.height - 1))
                }
            })
            .collect()
    };
    let offsets = |vertical, far| {
        let old = edge(base, vertical, far);
        let new = edge(field, vertical, far);
        let count = new.len();
        let mut last = 0.0_f64;
        new.into_iter()
            .enumerate()
            .map(|(i, point)| {
                let t = unit_position(i, count);
                let position = if i == 0 || i + 1 == count {
                    t
                } else {
                    let (index, fraction, _) = old
                        .windows(2)
                        .enumerate()
                        .map(|(i, p)| {
                            let d = sub(p[1], p[0]);
                            let k =
                                (dot(sub(point, p[0]), d) / dot(d, d).max(1e-8)).clamp(0.0, 1.0);
                            (i, k, norm(sub(point, mix(p[0], p[1], k))))
                        })
                        .min_by(|a, b| a.2.total_cmp(&b.2))
                        .unwrap();
                    last = last.max((index as f64 + fraction) / (old.len() - 1) as f64);
                    0.92 * last + 0.08 * t
                };
                let p = position * (old.len() - 1) as f64;
                let k = (p as usize).min(old.len() - 2);
                sub(mix(old[k], old[k + 1], p - k as f64), point)
            })
            .collect::<Vec<_>>()
    };
    let [top, bottom, left, right] = [
        offsets(false, false),
        offsets(false, true),
        offsets(true, false),
        offsets(true, true),
    ];
    for y in 0..field.height {
        let v = unit_position(y, field.height);
        for x in 0..field.width {
            let u = unit_position(x, field.width);
            let corners = mix(
                mix(top[0], *top.last().unwrap(), u),
                mix(bottom[0], *bottom.last().unwrap(), u),
                v,
            );
            let residual = sub(
                add(mix(top[x], bottom[x], v), mix(left[y], right[y], u)),
                corners,
            );
            let i = y * field.width + x;
            field.points[i] = add(field.points[i], residual);
        }
    }
}

pub(super) fn refine(grid: &Grid, source: &[Xy], chart: &[Xy], size: [usize; 2]) -> Option<Grid> {
    let faces = Faces::observe(grid, source, chart)?;
    faces.render(grid, faces.positions(size[0], size[1])?)
}

fn add(a: Xy, b: Xy) -> Xy {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: Xy, b: Xy) -> Xy {
    [a[0] - b[0], a[1] - b[1]]
}
fn scale(a: Xy, s: f64) -> Xy {
    [a[0] * s, a[1] * s]
}
fn mix(a: Xy, b: Xy, t: f64) -> Xy {
    add(a, scale(sub(b, a), t))
}
fn dot(a: Xy, b: Xy) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}
fn norm(a: Xy) -> f64 {
    a[0].hypot(a[1])
}
fn cross(a: Xyz, b: Xyz) -> Xyz {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot3(a: Xyz, b: Xyz) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}
fn length3(a: Xyz, b: Xyz) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        .sqrt()
}
fn unit(a: Xyz) -> Option<Xyz> {
    let n = dot3(a, a).sqrt();
    (n > 1e-9).then(|| a.map(|x| x / n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_two_face_scales_at_the_crease() {
        let center = [480.0, 360.0];
        let focal = 850.0;
        let project = |[x, y, z]: Xyz| add(center, scale([x, y], focal / z));
        let corner =
            |length, angle: f64, y| project([length * angle.cos(), y, 3.0 + length * angle.sin()]);
        let faces = Faces {
            corners: [-0.5, 0.5].map(|y| [corner(-0.31, 0.5, y), corner(0.69, -0.3, y)]),
            crease: [-0.5, 0.5].map(|y| project([0.0, y, 3.0])),
            previous: [0.42, 0.42],
            horizontal: false,
        };
        let (positions, mismatch) = faces.camera(center, focal).unwrap();
        assert!(positions.iter().all(|p| (p - 0.31).abs() < 1e-8));
        assert!(mismatch < 1e-8);
    }
}
