//! Estimate paper width/height from the unit viewing rays of the final map.
//! All lengths are normalized to a sheet height of one. No paper-size lookup.
mod rulings;

use super::{Grid, Xy, distance, least_squares, median, unit_position};

struct Camera<'a> {
    grid: &'a Grid,
    center: Xy,
    scale: f64,
}

struct PlanarFit {
    horizontal: [f64; 3],
    vertical: [f64; 3],
    residual: f64,
}

impl PlanarFit {
    fn ratio(&self) -> f64 {
        let squared = |v: [f64; 3]| v.iter().map(|x| x * x).sum::<f64>();
        (squared(self.horizontal) / squared(self.vertical)).sqrt()
    }

    // On a plane the two homography columns represent orthogonal axes after
    // undoing camera intrinsics. Fit their angle with a weak focal prior so
    // near-parallel image edges never require division by a vanishing slope.
    fn offset(&self, estimate: f64, center: Xy, prior: f64) -> f64 {
        let shift = |[x, y, z]: [f64; 3]| [x - center[0] * z, y - center[1] * z, z];
        let [a, d, g] = shift(self.horizontal);
        let [b, e, h] = shift(self.vertical);
        let xx = a * a + d * d;
        let yy = b * b + e * e;
        let xy = a * b + d * e;
        let mut best = (f64::INFINITY, estimate);
        for step in 0..=64 {
            let focal_squared = (-1.3 + 0.05 * f64::from(step)).exp();
            let x = xx + focal_squared * g * g;
            let y = yy + focal_squared * h * h;
            let angle = (xy + focal_squared * g * h).powi(2) / (x * y);
            let score = angle + (prior * (focal_squared / 1.35).ln()).powi(2);
            if score < best.0 {
                best = (score, (x / y).sqrt());
            }
        }
        let error = self.residual / (0.002 * (xx * yy).sqrt().sqrt());
        let confidence = (-best.0 / 0.007 - error * error).exp();
        (best.1 / estimate).ln() * confidence
    }

    fn adjustment(&self, estimate: f64) -> f64 {
        // Cropping moves the principal point. Reduce the correction if moving
        // that point or changing the focal prior gives inconsistent answers.
        let mut changes = vec![self.offset(estimate, [0.; 2], 0.05)];
        for center in [[0., 0.], [-0.07, 0.], [0.07, 0.], [0., -0.07], [0., 0.07]] {
            changes.push(self.offset(estimate, center, 0.018));
        }
        let mean = changes.iter().sum::<f64>() / changes.len() as f64;
        let variance =
            changes.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / changes.len() as f64;
        let adjustment = median(changes) / (1. + variance / 0.03_f64.powi(2));
        if adjustment.is_finite() && adjustment.abs() >= 0.012 {
            adjustment.clamp(-0.075, 0.075)
        } else {
            0.
        }
    }
}

impl Camera<'_> {
    fn point(&self, u: f64, v: f64) -> Xy {
        let [x, y] = self.grid.sample(u, v);
        [
            (x - self.center[0]) / self.scale,
            (y - self.center[1]) / self.scale,
        ]
    }

    fn projected_aspect(&self) -> f64 {
        let line = |fixed: f64, horizontal: bool| {
            let at = |i: usize| {
                let t = unit_position(i, 21);
                if horizontal {
                    self.point(t, fixed)
                } else {
                    self.point(fixed, t)
                }
            };
            (1..21).map(|i| distance(at(i), at(i - 1))).sum::<f64>()
        };
        let span = |horizontal| {
            median(
                (0..21)
                    .map(|i| line(unit_position(i, 21), horizontal))
                    .collect(),
            )
        };
        span(true) / span(false)
    }

    // Independent check under a single plane approximation: the first two
    // homography columns represent the projected horizontal and vertical axes.
    fn planar_fit(&self) -> Option<PlanarFit> {
        let mut rows = Vec::with_capacity(450);
        let mut target = Vec::with_capacity(450);
        for i in 0..15 {
            for j in 0..15 {
                let u = unit_position(j, 15) - 0.5;
                let v = unit_position(i, 15) - 0.5;
                let [x, y] = self.point(u + 0.5, v + 0.5);
                rows.push([u, v, 1., 0., 0., 0., -x * u, -x * v]);
                rows.push([0., 0., 0., u, v, 1., -y * u, -y * v]);
                target.extend([x, y]);
            }
        }
        let ([a, b, _, c, d, _, g, h], error) = least_squares(&rows, &target)?;
        Some(PlanarFit {
            horizontal: [a, c, g],
            vertical: [b, d, h],
            residual: (error / target.len() as f64).sqrt(),
        })
    }

    fn log_correction(&self, n: usize, focal: f64, arc: f64) -> f64 {
        let rays: Vec<_> = (0..n * n)
            .map(|i| {
                let [x, y] = self.point(unit_position(i % n, n), unit_position(i / n, n));
                let r = (x * x + y * y + focal * focal).sqrt();
                [x / r, y / r, focal / r]
            })
            .collect();
        let step = 0.5 * (n - 1) as f64;
        let mut metric = vec![[0.; 3]; n * n];
        for y in 1..n - 1 {
            for x in 1..n - 1 {
                let i = y * n + x;
                let diff = |stride: usize| {
                    std::array::from_fn(|c| (rays[i + stride][c] - rays[i - stride][c]) * step)
                };
                let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| a[k] * b[k]).sum::<f64>();
                let u = diff(1);
                let v = diff(n);
                metric[i] = [dot(u, u), dot(u, v), dot(v, v)];
            }
        }
        // For each possible aspect, infer distance D at each ray r. A locally
        // unstretched sheet satisfies I = D² J(r)ᵀJ(r) + grad(D) grad(D)ᵀ.
        // Since the second term has rank one, the largest eigenvalue of the
        // ray metric must be 1 / D². Compare its spatial derivative with the
        // remaining component of the metric, excluding the boundary stencil.
        let mut depth = vec![0.; n * n];
        let mut best = (0., f64::INFINITY);
        for k in -20..=20 {
            let offset = 0.018 * f64::from(k);
            let ratio = arc * offset.exp();
            let scaled = |[xx, xy, yy]: [f64; 3]| [xx / (ratio * ratio), xy / ratio, yy];
            for y in 1..n - 1 {
                for x in 1..n - 1 {
                    let i = y * n + x;
                    let [a, b, c] = scaled(metric[i]);
                    let eigen = 0.5 * (a + c + ((a - c).powi(2) + 4. * b * b).sqrt());
                    depth[i] = 1. / eigen.sqrt();
                }
            }
            let mut error = 0.;
            for y in 2..n - 2 {
                for x in 2..n - 2 {
                    let i = y * n + x;
                    let [a, b, c] = scaled(metric[i]);
                    let gx = (depth[i + 1] - depth[i - 1]) * step / ratio;
                    let gy = (depth[i + n] - depth[i - n]) * step;
                    let d = depth[i] * depth[i];
                    let residual = (1. - a * d - gx * gx).powi(2)
                        + (1. - c * d - gy * gy).powi(2)
                        + 2. * (b * d + gx * gy).powi(2);
                    error += (8. * residual.sqrt()).ln_1p();
                }
            }
            let score = error / (n - 4).pow(2) as f64 + 0.43 * offset * offset;
            if score < best.1 {
                best = (offset, score);
            }
        }
        best.0
    }
}

/// Corrections are measured relative to the projected arc lengths on the final
/// map. The original size still drives all print and fold measurements. Only
/// the sampling density of the final render changes.
pub(crate) fn render_size(
    grid: &Grid,
    [width, height]: [usize; 2],
    original: (usize, usize),
    flat_sheet: bool,
) -> Option<(usize, usize)> {
    let camera = Camera {
        grid,
        center: [width as f64 / 2., height as f64 / 2.],
        scale: width.max(height) as f64,
    };
    let arc = camera.projected_aspect();
    let current = original.0 as f64 / original.1 as f64;
    // Large changes in projected length between localization and the final
    // map make the metric unreliable, e.g. after rescuing a partial crop.
    if !(0.1..=10.).contains(&arc) || (arc / current).ln().abs() > 0.07 {
        return None;
    }
    let fit = camera.planar_fit()?;
    let planar = (fit.ratio() / arc).ln();
    // Focal length is unknown. Use two spatial scales and a bracket around
    // one photo length. Reduce the correction if the inferred shape changes
    // with resolution or disagrees with the projective approximation.
    let mut offsets = [
        camera.log_correction(11, 1., arc),
        camera.log_correction(21, 0.85, arc),
        camera.log_correction(21, 1.1, arc),
    ];
    offsets.sort_unstable_by(f64::total_cmp);
    let mean = offsets.iter().sum::<f64>() / 3.;
    let variance = offsets.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.;
    let disagreement = (planar - offsets[1]) / 0.11;
    let correction = offsets[1] / (1. + variance / 0.05_f64.powi(2) + disagreement.powi(2));
    let change = (arc / current).ln() + correction;
    let mut change = if correction.abs() >= 0.012 && change.abs() >= 0.012 {
        change.clamp(-0.19, 0.19)
    } else {
        0.
    };
    if flat_sheet {
        change += fit.adjustment(current * change.exp());
    } else {
        change += rulings::adjustment(&camera, current * change.exp());
    }
    if !change.is_finite() || change.abs() < 0.012 {
        return None;
    }
    let ratio = current * change.clamp(-0.19, 0.19).exp();
    let size = super::size_for_aspect(original.0.max(original.1), ratio).ok()?;
    (size.0.min(size.1) >= 5 && size != original).then_some(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(yaw: f64, transpose: bool) -> Grid {
        let mut points = Vec::new();
        for row in 0..31 {
            for col in 0..31 {
                let (u, v) = if transpose { (row, col) } else { (col, row) };
                let x = (unit_position(u, 31) - 0.5) * 0.72;
                let y = unit_position(v, 31) - 0.5;
                let depth = 1.48 + x * yaw.sin();
                let a = 500. + 1000. * x * yaw.cos() / depth;
                let b = 500. + 1000. * y / depth;
                points.push(if transpose { [b, a] } else { [a, b] });
            }
        }
        Grid {
            width: 31,
            height: 31,
            points,
        }
    }

    #[test]
    fn keeps_an_orthogonal_scan_at_its_original_size() {
        let grid = page(0., false);
        assert_eq!(
            render_size(&grid, [1000, 1000], grid.output_size(1200).unwrap(), true),
            None
        );
    }

    #[test]
    fn recovers_oblique_plane_with_long_focal_length() {
        let mut grid = page(0., false);
        let (sin_yaw, cos_yaw) = 0.63_f64.sin_cos();
        let (sin_pitch, cos_pitch) = 0.41_f64.sin_cos();
        for (index, point) in grid.points.iter_mut().enumerate() {
            let x = (unit_position(index % grid.width, grid.width) - 0.5) * 0.72;
            let y = unit_position(index / grid.width, grid.height) - 0.5;
            let z = 3.0 + sin_pitch * y - cos_pitch * sin_yaw * x;
            *point = [
                500. + 2400. * cos_yaw * x / z,
                500. + 2400. * (cos_pitch * y + sin_pitch * sin_yaw * x) / z,
            ];
        }
        let start = grid.output_size(2000).unwrap();
        let error = |flat| {
            let (w, h) = render_size(&grid, [1000, 1000], start, flat).unwrap_or(start);
            (w as f64 / h as f64 - 0.72).abs()
        };
        assert!(
            error(true) < error(false),
            "{} vs {}",
            error(true),
            error(false)
        );
    }

    #[test]
    fn corrects_foreshortening_in_either_orientation() {
        for transpose in [false, true] {
            let grid = page(0.52, transpose);
            let start = grid.output_size(2000).unwrap();
            let result = render_size(&grid, [1000, 1000], start, false).unwrap();
            let error = |(w, h): (usize, usize)| (w.min(h) as f64 / w.max(h) as f64 - 0.72).abs();
            assert!(
                error(result) < 0.5 * error(start),
                "{start:?} -> {result:?}"
            );
            assert_eq!(result.0 > result.1, transpose);
            assert_eq!(result.0.max(result.1), 2000);
        }
    }
}
