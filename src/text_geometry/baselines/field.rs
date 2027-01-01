//! Fit one forward displacement field normal to the tracks. Each observed line has its
//! own unknown output height, eliminated as a weighted mean at every solve.
use super::Line;
use crate::{
    geometry::Grid,
    raster::{Bilinear, unit_position},
};

pub(super) enum Resolution {
    Detail,
    Shared,
    Columns,
}

pub(super) struct Field {
    pub(super) cols: usize,
    pub(super) rows: usize,
    pub(super) values: Vec<f64>,
}

struct Sample {
    taps: Bilinear,
    y: f64,
    confidence: f64,
    weight: f64,
}

struct Equation {
    indices: [usize; 4],
    weights: [f64; 4],
    strength: f64,
}

impl Equation {
    fn add(&self, x: &[f64], y: &mut [f64]) {
        let value = (0..4)
            .map(|k| x[self.indices[k]] * self.weights[k])
            .sum::<f64>()
            * self.strength;
        for k in 0..4 {
            y[self.indices[k]] += self.weights[k] * value;
        }
    }
}

fn smoothness(cols: usize, rows: usize, dense: bool) -> Vec<Equation> {
    let mut terms = Vec::new();
    let [horizontal, vertical] = if dense { [0.288, 0.375] } else { [0.64, 1.5] };
    for i in 0..cols * rows {
        let x = i % cols;
        let y = i / cols;
        for (start, end, stride, first, second) in [
            (x, cols, 1, 0.055, horizontal),
            (y, rows, cols, 0.24, vertical),
        ] {
            if start + 1 < end {
                terms.push(Equation {
                    indices: [i, i + stride, i, i],
                    weights: [1., -1., 0., 0.],
                    strength: first * first,
                });
            }
            if start + 2 < end {
                terms.push(Equation {
                    indices: [i, i + stride, i + 2 * stride, i],
                    weights: [1., -2., 1., 0.],
                    strength: second * second,
                });
            }
        }
        if x + 1 < cols && y + 1 < rows {
            terms.push(Equation {
                indices: [i, i + 1, i + cols, i + cols + 1],
                weights: [1., -1., -1., 1.],
                strength: 1.15 * 1.15,
            });
        }
    }
    terms
}

fn project(lines: &[Vec<Sample>], values: Option<&[f64]>, result: &mut [f64]) {
    for line in lines {
        let read = |s: &Sample| values.map_or(s.y, |x| s.taps.sample(|j| x[j]));
        let mean = line.iter().map(|s| s.weight * read(s)).sum::<f64>()
            / line.iter().map(|s| s.weight).sum::<f64>();
        for s in line {
            let residual = s.weight * (read(s) - mean);
            s.taps.scatter(result, residual);
        }
    }
}

/// Matrix-free conjugate gradients with fixed top and bottom boundaries.
fn solve(lines: &[Vec<Sample>], terms: &[Equation], cols: usize, values: &mut [f64]) {
    let size = values.len();
    let fixed = |i: usize| i < cols || i >= size - cols;
    let apply = |x: &[f64], y: &mut [f64]| {
        for (v, &u) in y.iter_mut().zip(x) {
            *v = 0.0004 * u;
        }
        for term in terms {
            term.add(x, y);
        }
        project(lines, Some(x), y);
        y[..cols].fill(0.);
        y[size - cols..].fill(0.);
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut residual = vec![0.; size];
    let mut work = vec![0.; size];
    project(lines, None, &mut residual);
    apply(values, &mut work);
    for (i, r) in residual.iter_mut().enumerate() {
        *r = if fixed(i) { 0. } else { *r - work[i] };
    }
    let mut direction = residual.clone();
    let mut norm = dot(&residual, &residual);
    let tolerance = (norm * 1e-8).max(1e-12);
    for _ in 0..96 {
        if norm < tolerance {
            break;
        }
        apply(&direction, &mut work);
        let step = norm / dot(&direction, &work);
        for i in 0..size {
            values[i] += step * direction[i];
            residual[i] -= step * work[i];
        }
        let next = dot(&residual, &residual);
        for i in 0..size {
            direction[i] = residual[i] + (next / norm) * direction[i];
        }
        norm = next;
    }
}

impl Field {
    pub(super) fn fit(
        tracks: &[Line],
        [width, height]: [usize; 2],
        resolution: Resolution,
    ) -> Self {
        // Sparse column rules need a stiffer field than closely spaced print.
        let scale = match resolution {
            Resolution::Detail => 12.,
            Resolution::Shared => 19.,
            Resolution::Columns => 39.,
        };
        let cols = ((width - 1) as f64 / scale).round() as usize + 1;
        let rows = ((height - 1) as f64 / (scale * 1.35)).round() as usize + 1;
        let mut lines = tracks
            .iter()
            .map(|track| {
                track
                    .iter()
                    .map(|point| {
                        let [u, v] = point.uv;
                        let taps = Bilinear::at(
                            [u * (cols - 1) as f64, v * (rows - 1) as f64],
                            cols,
                            rows,
                        );
                        let confidence = point.confidence.powi(2);
                        Sample {
                            taps,
                            y: v * (height - 1) as f64,
                            confidence,
                            weight: confidence,
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let terms = smoothness(cols, rows, matches!(resolution, Resolution::Detail));
        let mut values = vec![0.; cols * rows];
        for radius in [2., 0.8, 0.43] {
            solve(&lines, &terms, cols, &mut values);
            let adjusted = |s: &Sample| s.y - s.taps.sample(|j| values[j]);
            for line in &mut lines {
                let mean = line.iter().map(|s| s.weight * adjusted(s)).sum::<f64>()
                    / line.iter().map(|s| s.weight).sum::<f64>();
                for s in line {
                    s.weight = s.confidence / (1. + ((adjusted(s) - mean) / radius).powi(2)).sqrt();
                }
            }
        }
        for x in &mut values {
            *x /= (height - 1) as f64;
        }
        Self { cols, rows, values }
    }

    pub(super) fn gradient(&self) -> f64 {
        self.values
            .iter()
            .zip(&self.values[self.cols..])
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max)
            * (self.rows - 1) as f64
    }

    pub(super) fn offset(&self, [u, v]: [f64; 2]) -> f64 {
        Bilinear::at(
            [u * (self.cols - 1) as f64, v * (self.rows - 1) as f64],
            self.cols,
            self.rows,
        )
        .sample(|i| self.values[i])
    }

    pub(super) fn compose(&self, grid: &Grid) -> Option<Grid> {
        self.compose_axis(grid, false)
    }

    pub(super) fn compose_axis(&self, grid: &Grid, transposed: bool) -> Option<Grid> {
        let scale = (0.27 / self.gradient().max(1e-8)).min(1.);
        let orient = |[x, y]: [f64; 2]| if transposed { [y, x] } else { [x, y] };
        let [cols, rows] = if transposed {
            [self.rows, self.cols]
        } else {
            [self.cols, self.rows]
        };
        let width = grid.width.max(2 * cols - 1);
        let height = grid.height.max(2 * rows - 1);
        let mut points = Vec::with_capacity(width * height);
        for row in 0..height {
            let y = unit_position(row, height);
            for col in 0..width {
                let x = unit_position(col, width);
                let [u, start] = orient([x, y]);
                let mut v = start;
                // The derivative bound makes the inverse a contraction.
                for _ in 0..6 {
                    v = (start + scale * self.offset([u, v])).clamp(0., 1.);
                }
                let [a, b] = orient([u, v]);
                points.push(grid.sample(a, b));
            }
        }
        let updated = Grid {
            width,
            height,
            points,
        };
        updated.validate().ok()?;
        Some(updated)
    }
}
