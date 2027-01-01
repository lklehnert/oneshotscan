//! Estimate paper aspect on a surface swept out by parallel straight lines.
//! Their direction on the page is unknown. A fold can therefore run diagonally.
use super::{Camera, Xy, least_squares, unit_position};

const N: usize = 13;
const ANGLES: usize = 36;
type Vector = [f64; 3];

struct Ruling {
    across: f64,
    samples: [(f64, Xy); N],
}

// Clip a line to the unit page, omitting the very ends where the page
// boundary may have been corrected independently of its interior.
fn lines(camera: &Camera<'_>, [c, s]: Xy) -> [Ruling; N] {
    std::array::from_fn(|i| {
        let across = (unit_position(i, N) - 0.5) * 0.89 * (c.abs() + s.abs());
        let mut start = -1_f64;
        let mut end = 1_f64;
        for (center, direction) in [(-s * across, c), (c * across, s)] {
            if direction.abs() > 1e-8 {
                let a = (-0.5 - center) / direction;
                let b = (0.5 - center) / direction;
                start = start.max(a.min(b));
                end = end.min(a.max(b));
            }
        }
        let samples = std::array::from_fn(|j| {
            let along = start + (end - start) * (0.025 + 0.95 * unit_position(j, N));
            let xy = camera.point(0.5 + c * along - s * across, 0.5 + s * along + c * across);
            (along, xy)
        });
        Ruling { across, samples }
    })
}

struct Surface {
    direction: Vector,
    centers: [Vector; N],
    residual: f64,
}

// A point on ruling i has depth d_i + k*t at position t. After multiplying
// its image coordinates by depth, subtract each ruling's mean to eliminate
// its unknown origin. What remains must equal the same 3D slope on every line.
fn fit(lines: &[Ruling; N]) -> Option<Surface> {
    let mut rows = Vec::with_capacity(2 * N * N + 2);
    let mut variance = 0.;
    for (i, line) in lines.iter().enumerate() {
        let samples = &line.samples;
        let middle = samples[N / 2].0;
        for axis in 0..2 {
            let mean = samples.iter().map(|(_, p)| p[axis]).sum::<f64>() / N as f64;
            let moment = samples.iter().map(|(t, p)| t * p[axis]).sum::<f64>() / N as f64;
            for &(t, p) in samples {
                let mut row = [0.; N + 3];
                row[i] = p[axis] - mean;
                row[N + axis] = middle - t;
                row[N + 2] = t * p[axis] - moment;
                variance += row[i].powi(2);
                rows.push(row);
            }
        }
    }
    // Regularize the depth slope and fix the otherwise arbitrary global scale.
    let mut slope = [0.; N + 3];
    slope[N + 2] = (0.0003 * variance).sqrt();
    rows.push(slope);
    let mut scale = [0.; N + 3];
    scale[..N].fill(1.);
    rows.push(scale);
    let mut target = vec![0.; rows.len()];
    *target.last_mut()? = N as f64;
    let (params, _) = least_squares(&rows, &target)?;
    let mean_depth = params[..N].iter().sum::<f64>() / N as f64;
    let params = params.map(|p| p / mean_depth);
    let [dx, dy, slope] = [params[N], params[N + 1], params[N + 2]];
    let mut centers = [[0.; 3]; N];
    let mut error = 0.;
    for (i, line) in lines.iter().enumerate() {
        let mut points = [[0.; 2]; N];
        for (p, (t, [x, y])) in points.iter_mut().zip(line.samples) {
            let depth = params[i] + t * slope;
            if !(0.36..1.8).contains(&depth) {
                return None;
            }
            *p = [depth * x - t * dx, depth * y - t * dy];
        }
        let x = points.iter().map(|p| p[0]).sum::<f64>() / N as f64;
        let y = points.iter().map(|p| p[1]).sum::<f64>() / N as f64;
        centers[i] = [x, y, params[i]];
        error += points
            .iter()
            .map(|p| (p[0] - x).powi(2) + (p[1] - y).powi(2))
            .sum::<f64>();
    }
    let residual = error.sqrt() / (N as f64 * dx.hypot(dy));
    (residual < 0.025).then_some(Surface {
        direction: [dx, dy, slope],
        centers,
        residual,
    })
}

struct Metric {
    change: f64,
    drift: f64,
    scatter: f64,
    skew: f64,
}

impl Surface {
    fn metric(&self, lines: &[Ruling; N], [c, s]: Xy, focal: f64, current: f64) -> Metric {
        let dot = |a: Vector, b: Vector| a[0] * b[0] + a[1] * b[1] + focal * focal * a[2] * b[2];
        let length2 = dot(self.direction, self.direction);
        let along = |p| dot(p, self.direction) / length2;
        let projected = self.centers.map(along);
        let mean = projected.iter().sum::<f64>() / N as f64;
        // In the flat sheet, movement across the rulings has a constant
        // component parallel to them and a constant orthogonal arc length.
        let parallel = lines
            .iter()
            .zip(projected)
            .map(|(line, p)| line.across * p)
            .sum::<f64>()
            / lines.iter().map(|l| l.across * l.across).sum::<f64>();
        let drift = (lines
            .iter()
            .zip(projected)
            .map(|(line, p)| (p - mean - parallel * line.across).powi(2))
            .sum::<f64>()
            / N as f64)
            .sqrt();
        let step = |pair: &[Vector]| {
            let delta = std::array::from_fn(|i| pair[1][i] - pair[0][i]);
            (dot(delta, delta) / length2 - along(delta).powi(2))
                .max(0.)
                .sqrt()
        };
        let arc = self.centers.windows(2).map(step).sum::<f64>();
        let scatter = (self
            .centers
            .windows(2)
            .map(|p| (step(p) * (N - 1) as f64 / arc - 1.).powi(2))
            .sum::<f64>()
            / (N - 1) as f64)
            .sqrt();
        let across = arc / (lines[N - 1].across - lines[0].across);
        // Rotate the reconstructed basis back to the original page axes.
        let x = c - s * parallel;
        let y = s + c * parallel;
        let width = x.hypot(s * across);
        let height = y.hypot(c * across);
        Metric {
            change: (width / height / current).ln(),
            drift,
            scatter,
            skew: (x * y - c * s * across * across) / (width * height),
        }
    }
}

// An unknown focal length affects the recovered depth. Prefer lengths that
// produce orthogonal page axes, uniform spacing and little transverse drift.
fn estimate(camera: &Camera<'_>, axis: Xy, current: f64) -> Option<(f64, f64, f64)> {
    let lines = lines(camera, axis);
    let surface = fit(&lines)?;
    let mut mass = 0.;
    let mut change = 0.;
    let mut squared = 0.;
    let mut mismatch = 0.;
    for focal in [1.12, 0.85, 1.4] {
        let m = surface.metric(&lines, axis, focal, current);
        let cost =
            (m.drift / 0.018).powi(2) + (m.scatter / 0.105).powi(2) + (m.skew / 0.065).powi(2);
        let weight = (-0.5 * ((focal - 1.12) / 0.27).powi(2) - cost).exp();
        mass += weight;
        change += weight * m.change;
        squared += weight * m.change * m.change;
        mismatch += weight * cost;
    }
    if mass < 1e-10 {
        return None;
    }
    change /= mass;
    let uncertainty = (squared / mass - change * change).max(0.);
    let trust = 1.
        / (1.
            + (surface.residual / 0.009).powi(2)
            + mismatch / mass
            + uncertainty / 0.05_f64.powi(2));
    let m = surface.metric(&lines, axis, 1.12, current);
    let penalty = surface.residual + 0.16 * m.drift + 0.02 * m.scatter;
    Some((change, trust, penalty.max(1e-6)))
}

// Combine directions by fit quality. Inconsistent directions are evidence
// against a single family of rulings, as on a crumpled or cross-folded sheet.
pub(super) fn adjustment(camera: &Camera<'_>, current: f64) -> f64 {
    let mut mass = 0.;
    let mut mean = 0.;
    let mut squared = 0.;
    let mut change = 0.;
    for i in 0..ANGLES {
        let (s, c) = (std::f64::consts::PI * i as f64 / ANGLES as f64).sin_cos();
        if let Some((offset, trust, penalty)) = estimate(camera, [c, s], current) {
            let weight = (trust / penalty).powi(2);
            mass += weight;
            mean += weight * offset;
            squared += weight * offset * offset;
            change += weight * trust * offset.clamp(-0.15, 0.15);
        }
    }
    if mass == 0. {
        return 0.;
    }
    let variance = (squared / mass - (mean / mass).powi(2)).max(0.);
    let delta = change / mass / (1. + variance / 0.12_f64.powi(2));
    if delta.is_finite() && delta.abs() >= 0.012 {
        delta.clamp(-0.04, 0.04)
    } else {
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Grid;

    #[test]
    fn unfolds_a_diagonal_hinge_in_the_page_basis() {
        let aspect = 0.72_f64;
        let length = aspect.hypot(1.);
        let (sin, cos) = 0.54_f64.sin_cos();
        let mut points = Vec::new();
        // The crease follows the page diagonal, so its physical direction
        // differs from its direction in the square sampling domain.
        for row in 0..49 {
            for col in 0..49 {
                let x = (unit_position(col, 49) - 0.5) * aspect;
                let y = unit_position(row, 49) - 0.5;
                let along = (aspect * x + y) / length;
                let across = (aspect * y - x) / length;
                let scale = 1.12 / (1.7 + across.abs() * sin);
                points.push([along * scale, across * cos * scale]);
            }
        }
        let grid = Grid {
            width: 49,
            height: 49,
            points,
        };
        let camera = Camera {
            grid: &grid,
            center: [0.; 2],
            scale: 1.,
        };
        let axis = [std::f64::consts::FRAC_1_SQRT_2; 2];
        let family = lines(&camera, axis);
        let surface = fit(&family).unwrap();
        let estimate = surface.metric(&family, axis, 1.12, 1.);
        assert!((estimate.change.exp() - aspect).abs() < 0.003);
        assert!(estimate.skew.abs() < 0.003);
        let adjustment = adjustment(&camera, 0.8);
        assert!((-0.04..=-0.01).contains(&adjustment));
    }
}
