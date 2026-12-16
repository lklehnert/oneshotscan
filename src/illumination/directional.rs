//! Continue a shadow through print when the exposed paper supports a common
//! direction. Model log light as a 1D profile plus slow drift along the shadow.

use super::{Rgb, smoothstep};
use crate::geometry::least_squares;

// The dominant eigenvector of the structure tensor is normal to the shadow.
// Bound the contribution of strong edges left over from ink or page borders.
fn normal(light: &[Rgb], fixed: &[bool], cols: usize, rows: usize) -> Option<f64> {
    let step = (cols.min(rows) / 70).clamp(1, 5);
    let mut xx = 0.0;
    let mut yy = 0.0;
    let mut xy = 0.0;
    let mut n = 0;
    for y in step..rows - step {
        for x in step..cols - step {
            let i = y * cols + x;
            if ![i, i - step, i + step, i - step * cols, i + step * cols]
                .iter()
                .all(|&j| fixed[j])
            {
                continue;
            }
            for c in 0..3 {
                let delta = |d: usize| {
                    let a = light[i - d][c];
                    let b = light[i + d][c];
                    f64::from((b - a) / (a + b + 0.008))
                };
                let (dx, dy) = (delta(step), delta(step * cols));
                let weight = 1.0 / (1.0 + 30.0 * (dx * dx + dy * dy));
                xx += weight * dx * dx;
                yy += weight * dy * dy;
                xy += weight * dx * dy;
                n += 1;
            }
        }
    }
    let energy = xx + yy;
    if n == 0
        || energy < f64::from(n) * 0.006_f64.powi(2)
        || (xx - yy).hypot(2.0 * xy) < 0.24 * energy
    {
        return None;
    }
    Some(0.5 * (2.0 * xy).atan2(xx - yy))
}

#[derive(Clone, Copy)]
struct Projection {
    transpose: bool,
    slope: f64,
    origin: f64,
    bins: usize,
}

impl Projection {
    fn new(angle: f64, cols: usize, rows: usize) -> Self {
        // Shear along the shorter component so the profile retains pixel spacing.
        let (sin, cos) = angle.sin_cos();
        let transpose = sin.abs() > cos.abs();
        let (slope, width, length) = if transpose {
            (cos / sin, rows, cols)
        } else {
            (sin / cos, cols, rows)
        };
        let span = slope * (length - 1) as f64;
        Self {
            transpose,
            slope,
            origin: (-span).max(0.0),
            bins: width + span.abs().ceil() as usize + 1,
        }
    }

    fn coordinates(self, x: f64, y: f64) -> (f64, f64) {
        let (across, along) = if self.transpose { (y, x) } else { (x, y) };
        (self.origin + across + self.slope * along, along)
    }
}

#[derive(Default, Clone)]
struct Bin {
    color: [f64; 3],
    along: f64,
    count: f64,
    first: f64,
    last: f64,
}

struct Sample {
    x: f64,
    y: f64,
    color: [f64; 3],
}

struct Fit {
    bins: Vec<Bin>,
    drift: [f64; 3],
    mse: f64,
}

fn fit(samples: &[Sample], axis: Projection) -> Fit {
    let mut bins = vec![Bin::default(); axis.bins];
    let mut variance = 0.0;
    let mut covariance = [0.0; 3];
    let mut error = 0.0;
    for sample in samples {
        let (across, along) = axis.coordinates(sample.x, sample.y);
        let bin = &mut bins[across.round() as usize];
        if bin.count == 0.0 || along < bin.first {
            bin.first = along;
        }
        bin.last = bin.last.max(along);
        bin.count += 1.0;
        bin.along += along;
        variance += along * along;
        for (c, value) in sample.color.into_iter().enumerate() {
            bin.color[c] += value;
            error += value * value;
            covariance[c] += value * along;
        }
    }
    // Subtract the per-bin means before fitting the common slope. Otherwise
    // the profile itself biases the slope when paper is missing on one side.
    for bin in bins.iter_mut().filter(|b| b.count > 0.0) {
        bin.along /= bin.count;
        variance -= bin.along * bin.along * bin.count;
        for (cross, value) in covariance.iter_mut().zip(&mut bin.color) {
            *value /= bin.count;
            error -= *value * *value * bin.count;
            *cross -= *value * bin.along * bin.count;
        }
    }
    let drift = covariance.map(|v| v / variance.max(1.0));
    for (cross, d) in covariance.into_iter().zip(drift) {
        error -= cross * d;
    }
    Fit {
        bins,
        drift,
        mse: error.max(0.0) / (3 * samples.len()) as f64,
    }
}

impl Fit {
    fn profile(&self) -> Vec<[f64; 3]> {
        let mut profile = vec![[0.0; 3]; self.bins.len()];
        let mut previous = None;
        for (i, bin) in self.bins.iter().enumerate() {
            if bin.count == 0.0 {
                continue;
            }
            let value = std::array::from_fn(|c| bin.color[c] - bin.along * self.drift[c]);
            if let Some(start) = previous {
                let left: [f64; 3] = profile[start];
                let gap = &mut profile[start + 1..=i];
                for (j, v) in gap.iter_mut().enumerate() {
                    let t = (j + 1) as f64 / (i - start) as f64;
                    *v = std::array::from_fn(|c| left[c] + t * (value[c] - left[c]));
                }
            } else {
                profile[..=i].fill(value);
            }
            previous = Some(i);
        }
        if let Some(last) = previous {
            let value = profile[last];
            profile[last + 1..].fill(value);
        }
        profile
    }
}

pub(super) fn estimate(
    light: &[Rgb],
    fixed: &[bool],
    cols: usize,
    rows: usize,
) -> Option<Vec<Rgb>> {
    let known = fixed.iter().filter(|&&b| b).count();
    if cols.min(rows) < 24 || known * 14 < light.len() || (light.len() - known) * 40 < light.len() {
        return None;
    }
    let mut angle = normal(light, fixed, cols, rows)?;
    let observations = |step| {
        fixed
            .iter()
            .enumerate()
            .filter(|&(_, &v)| v)
            .step_by(step)
            .map(|(i, _)| Sample {
                x: (i % cols) as f64,
                y: (i / cols) as f64,
                color: light[i].map(|v| f64::from(v.max(0.009).ln())),
            })
            .collect::<Vec<_>>()
    };
    let sample = observations((known / 5600).max(1));
    // Compare against a plain gradient, which diffusion already handles well.
    let design: Vec<_> = sample.iter().map(|p| [1.0, p.x, p.y]).collect();
    let mut variance = 0.0;
    for c in 0..3 {
        let target: Vec<_> = sample.iter().map(|p| p.color[c]).collect();
        variance += least_squares(&design, &target)?.1;
    }
    variance /= (3 * sample.len()) as f64;
    let contrast = variance.sqrt();
    if contrast < 0.04 {
        return None;
    }

    // Small orientation errors smear a narrow shadow over a long gap.
    let mut best = f64::INFINITY;
    let mut radius = 0.15;
    for steps in [9, 5, 3] {
        let center = angle;
        radius /= f64::from(steps);
        for i in -steps..=steps {
            let trial = center + radius * f64::from(i);
            let mse = fit(&sample, Projection::new(trial, cols, rows)).mse;
            if mse < best {
                best = mse;
                angle = trial;
            }
        }
    }
    if best >= 0.42 * variance {
        return None;
    }
    let axis = Projection::new(angle, cols, rows);
    let model = fit(&observations(1), axis);
    // A long thin margin can fit a profile perfectly, even when it is a
    // printed stripe. Require observations far apart along the inferred
    // shadow before using that profile to predict the opposite side.
    let (width, length) = if axis.transpose {
        (rows, cols)
    } else {
        (cols, rows)
    };
    let supported = model
        .bins
        .iter()
        .filter(|b| b.last - b.first > 0.49 * length as f64)
        .count();
    let span_weight = smoothstep((supported as f32 / width as f32 - 0.32) / 0.38);
    let covered = model.bins.iter().filter(|b| b.count >= 2.0).count();
    // A very dark print leaking into paper samples can easily beat a plane
    // in relative terms. Also require a small absolute prediction error.
    let improvement = 1.0 - model.mse / variance;
    let weight = span_weight
        * smoothstep(((improvement - 0.58) / 0.32) as f32)
        * smoothstep(((0.086 - model.mse.sqrt()) / 0.047) as f32);
    if weight == 0.0
        || covered * 100 < 82 * (axis.bins - 1)
        || model
            .drift
            .iter()
            .any(|d| d.abs() * cols.min(rows) as f64 > 1.3)
    {
        return None;
    }
    let mut profile = model.profile();
    // At low contrast, a single noisy bin can draw a line all the way
    // through an illustration. Smooth across about one grid cell. Keep
    // sharp transitions when the measured shadow is pronounced.
    let blur = smoothstep(((0.12 - contrast) / 0.05) as f32) as f64;
    if blur > 0.0 {
        for _ in 0..3 {
            let original = profile.clone();
            for (p, target) in original.windows(3).zip(&mut profile[1..]) {
                for (c, v) in target.iter_mut().enumerate() {
                    *v += 0.25 * blur * (p[0][c] + p[2][c] - 2.0 * p[1][c]);
                }
            }
        }
    }
    Some(
        (0..light.len())
            .map(|i| {
                let (across, along) = axis.coordinates((i % cols) as f64, (i / cols) as f64);
                let k = across as usize;
                std::array::from_fn(|c| {
                    let value =
                        profile[k][c] + (across - k as f64) * (profile[k + 1][c] - profile[k][c]);
                    let log_light = value + along * model.drift[c];
                    (weight * log_light.clamp(-4.5, 0.12) as f32).exp()
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_narrow_margin_cannot_establish_a_page_wide_shadow() {
        let (cols, rows) = (100, 140);
        let mut light = vec![[0.0; 3]; cols * rows];
        let mut fixed = vec![false; light.len()];
        for (i, pixel) in light.iter_mut().enumerate() {
            if i / cols < rows / 6 {
                *pixel = [0.65 + 0.22 * (0.17 * (i % cols) as f32).sin(); 3];
                fixed[i] = true;
            }
        }
        assert!(estimate(&light, &fixed, cols, rows).is_none());
    }
}
