use super::Pair;
use crate::{
    geometry::Grid,
    raster::{Xy, unit_position},
};
use serde::Serialize;
use std::f64::consts::PI;

// The horizontal derivative is a cosine series. Its antiderivative is
// pinned at both paper edges, irrespective of the fitted coefficients.
struct Basis {
    cols: usize,
    rows: usize,
}
impl Basis {
    fn row(&self, [x, y]: Xy, sign: f64, values: &mut [f64]) {
        let mut vertical = [0.; 10];
        for (i, v) in vertical.iter_mut().take(self.rows).enumerate() {
            *v = (y * PI * i as f64).cos();
        }
        for (j, chunk) in values.chunks_exact_mut(self.rows).enumerate() {
            let c = sign * (x * PI * (j + 1) as f64).cos();
            for (p, w) in chunk.iter_mut().zip(vertical) {
                *p += w * c;
            }
        }
    }
    fn weights(&self, pairs: usize, uniform: bool) -> Vec<f64> {
        // Integrating a scale term divides its amplitude by the horizontal
        // frequency. Penalize the resulting displacement and its vertical
        // derivative, so matched widths cannot slide whole columns sideways.
        // A long block of full-width rows also constrains the left margin.
        let (position, shear) = if uniform { (8., 5.) } else { (140., 55.) };
        let evidence = pairs as f64 / 1000.;
        let mut weights = Vec::with_capacity(self.cols * self.rows);
        for col in 1..=self.cols {
            let x2 = (col * col) as f64;
            for row in 0..self.rows {
                let y2 = (row * row) as f64;
                let smooth = 3. * (1. + x2 / 9. + y2 / 6.).powf(1.5);
                weights.push(smooth + evidence * (position + shear * y2) / x2);
            }
        }
        weights
    }
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn fit(design: &[f64], pairs: &[Pair], penalty: &[f64]) -> Option<Vec<f64>> {
    let n = penalty.len();
    let mut result = vec![0.; n];
    let mut system = vec![0.; n * n];
    let mut target = vec![0.; n];
    // Reweight uncertain matches at progressively smaller log-scale errors.
    for radius in [0.045, 0.022, 0.012, 0.008] {
        system.fill(0.);
        target.fill(0.);
        for (i, (row, pair)) in design.chunks_exact(n).zip(pairs).enumerate() {
            // Reserve every third pair for reviewing the fitted field.
            if i % 3 == 1 {
                continue;
            }
            let prior = ((pair.similarity - 0.8) / 0.13).min(1.) * (pair.length / 27.).min(1.);
            let error = (inner(row, &result) - pair.distance) / radius;
            let weight = prior / (1. + error * error).sqrt();
            for (j, entries) in system.chunks_exact_mut(n).enumerate() {
                let a = weight * row[j];
                target[j] += a * pair.distance;
                for (value, b) in entries[j..].iter_mut().zip(&row[j..]) {
                    *value += a * b;
                }
            }
        }
        // Ridge regularization keeps the normal matrix positive definite.
        for k in 0..n {
            let diag = system[k * n + k] + penalty[k];
            if diag <= 0. {
                return None;
            }
            for i in k + 1..n {
                let m = system[k * n + i] / diag;
                target[i] -= m * target[k];
                for j in i..n {
                    system[i * n + j] -= m * system[k * n + j];
                }
            }
        }
        for k in (0..n).rev() {
            let tail = inner(&system[k * n + k + 1..(k + 1) * n], &result[k + 1..]);
            result[k] = (target[k] - tail) / (system[k * n + k] + penalty[k]);
        }
    }
    Some(result)
}

#[derive(Default, Serialize)]
pub(crate) struct Review {
    pairs: usize,
    distance: f64,
    shape: f64,
    aspect: f64,
    wins: f64,
    peak: f64,
    coverage: [f64; 2],
    support: f64,
}

fn check(design: &[f64], pairs: &[Pair], coeff: &[f64]) -> Review {
    let mut review = Review {
        pairs: pairs.len(),
        ..Review::default()
    };
    let mut low = [1_f64; 2];
    let mut high = [0_f64; 2];
    let mut count = 0.;
    let mut regions = [0_f64; 36];
    for (row, pair) in design
        .chunks_exact(coeff.len())
        .zip(pairs)
        .skip(1)
        .step_by(3)
    {
        let predicted = inner(row, coeff);
        let gain = |d: f64| d.abs() - (d - predicted).abs();
        review.distance += gain(pair.distance);
        review.shape += gain(pair.width);
        review.aspect += gain(pair.distance - pair.height);
        review.wins += f64::from(gain(pair.distance) > 0.);
        for i in 0..2 {
            low[i] = low[i].min(pair.a[i]).min(pair.b[i]);
            high[i] = high[i].max(pair.a[i]).max(pair.b[i]);
        }
        for [u, v] in [pair.a, pair.b] {
            let x = ((u * 6.) as usize).min(5);
            let y = ((v * 6.) as usize).min(5);
            regions[6 * y + x] += 1.;
        }
        count += 1.;
    }
    // A dense cluster of matches on a small graphic must not determine
    // the horizontal scale of an entire page. Use the effective number
    // of occupied regions so that a few scattered matches do not suffice.
    review.support = 4. * count * count / inner(&regions, &regions);
    review.coverage = std::array::from_fn(|i| high[i] - low[i]);
    review.distance /= count;
    review.shape /= count;
    review.aspect /= count;
    review.wins /= count;
    review
}

impl Review {
    pub(crate) fn reliable(&self, uniform: bool, fine: bool) -> bool {
        let min_gain = if self.pairs < 200 { 0.02 } else { 0.006 };
        let min_shape = if uniform { 0.43 } else { 0.55 };
        let aspect_floor = if uniform {
            -0.0015
        } else {
            0.22 * self.distance
        };
        self.pairs >= 120
            && self.support >= 9.
            && self.coverage[0] >= 0.55
            && self.coverage[1] >= 0.33
            && self.peak < 0.22
            && self.distance > min_gain
            && self.shape > min_shape * self.distance
            && self.wins > 0.61
            && self.aspect > aspect_floor
            && if fine {
                self.shape > 0.005
            } else {
                self.aspect > 0.0025 && self.distance > 0.012
            }
    }
}
pub(crate) fn correct(
    grid: &Grid,
    pairs: &[Pair],
    fine: bool,
    uniform: bool,
) -> Option<(Grid, Review)> {
    if pairs.len() < 120 {
        return None;
    }
    let (cols, rows) = if fine { (14, 8) } else { (4, 4) };
    let basis = Basis { cols, rows };
    let n = cols * rows;
    let mut design = vec![0.; n * pairs.len()];
    for (pair, row) in pairs.iter().zip(design.chunks_exact_mut(n)) {
        basis.row(pair.a, 1., row);
        basis.row(pair.b, -1., row);
    }
    let coeff = fit(&design, pairs, &basis.weights(pairs.len(), uniform))?;
    let mut review = check(&design, pairs, &coeff);
    let mut horizontal = vec![0.; cols * grid.width];
    for (x, chunk) in horizontal.chunks_exact_mut(cols).enumerate() {
        for (j, v) in chunk.iter_mut().enumerate() {
            let frequency = PI * (j + 1) as f64;
            *v = (frequency * unit_position(x, grid.width)).sin() / frequency;
        }
    }
    let mut result = grid.clone();
    let mut section = vec![0.; cols];
    for row in 0..grid.height {
        let y = unit_position(row, grid.height);
        for (v, chunk) in section.iter_mut().zip(coeff.chunks_exact(rows)) {
            *v = chunk
                .iter()
                .enumerate()
                .map(|(k, f)| f * (PI * k as f64 * y).cos())
                .sum();
        }
        let mut previous = 0.;
        for (col, chunk) in horizontal.chunks_exact(cols).enumerate() {
            let delta = inner(chunk, &section);
            let strain = (delta - previous) * (grid.width - 1) as f64;
            review.peak = review.peak.max(strain.abs());
            previous = delta;
            if col > 0 && col + 1 < grid.width {
                let x = unit_position(col, grid.width) + delta;
                if !(0.0..1.0).contains(&x) {
                    return None;
                }
                result.points[row * grid.width + col] = grid.sample(x, y);
            }
        }
    }
    result.validate().ok()?;
    Some((result, review))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matching_intervals_correct_width_but_respect_type_size_and_location() {
        let sheet = Grid {
            width: 41,
            height: 31,
            points: (0..41 * 31)
                .map(|i| [(i % 41) as f64, (i / 41) as f64])
                .collect(),
        };
        let mut pairs = Vec::new();
        for i in 0..400 {
            let x = (i % 20) as f64 / 20. + 0.025;
            let y = (i / 20) as f64 / 20. + 0.025;
            let distance = 0.1 * (PI * x).cos();
            pairs.push(Pair {
                a: [x, y],
                b: [1. - x, 1. - y],
                distance,
                height: 0.,
                width: distance,
                similarity: 0.99,
                length: 32.,
            });
        }
        let (corrected, review) = correct(&sheet, &pairs, false, true).unwrap();
        assert!(review.reliable(true, false));
        let (columns, constrained) = correct(&sheet, &pairs, false, false).unwrap();
        assert!(constrained.reliable(false, false));
        assert!(constrained.peak < review.peak);
        assert!(columns.sample(0.5, 0.5)[0] > 20.);
        assert!((corrected.sample(0.5, 0.5)[0] - 20. - 2. / PI).abs() < 0.05);
        for col in [0, 40] {
            for row in 0..31 {
                assert_eq!(corrected.get(col, row), sheet.get(col, row));
            }
        }
        for pair in &mut pairs {
            pair.height = pair.distance;
        }
        let (_, scaled) = correct(&sheet, &pairs, false, false).unwrap();
        assert!(!scaled.reliable(false, false));
        for pair in &mut pairs[6..] {
            pair.height = 0.;
            pair.a[1] = 0.1;
            pair.b[1] = 0.1;
        }
        let (_, clustered) = correct(&sheet, &pairs, false, false).unwrap();
        assert!(clustered.coverage[1] > 0.75);
        assert!(clustered.support < 9.);
        assert!(!clustered.reliable(false, false));
    }
}
