//! Estimate row slopes as a function of their height at the page centre.
//! Use the output height as parameter, keeping extrapolated lines straight
//! even where print stops well before the left and right paper edges.
use super::{Field, Line};
use crate::raster::unit_position;
use std::f64::consts::PI;
const TERMS: usize = 6;

struct Slope {
    basis: [f64; TERMS],
    value: f64,
    width: f64,
}

fn basis(y: f64) -> [f64; TERMS] {
    std::array::from_fn(|i| (y * PI * (i + 1) as f64).sin())
}

fn dot(a: [f64; TERMS], b: [f64; TERMS]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn slope(line: &Line) -> Option<Slope> {
    let width = line.last()?.uv[0] - line[0].uv[0];
    if width < 0.16 {
        return None;
    }
    let size = line.len() as f64;
    let x = line.iter().map(|p| p.uv[0]).sum::<f64>() / size;
    let y = line.iter().map(|p| p.uv[1]).sum::<f64>() / size;
    let xx = line.iter().map(|p| (p.uv[0] - x).powi(2)).sum::<f64>();
    let xy = line
        .iter()
        .map(|p| (p.uv[0] - x) * (p.uv[1] - y))
        .sum::<f64>();
    let value = xy / xx;
    let center = y + value * (0.5 - x);
    (0.0..1.0).contains(&center).then(|| Slope {
        basis: basis(center),
        value,
        width,
    })
}

pub(super) fn estimate(lines: &[Line]) -> Option<Field> {
    let slopes = lines.iter().filter_map(slope).collect::<Vec<_>>();
    if slopes.len() < 6 {
        return None;
    }
    let mut weights = [0.; TERMS];
    for threshold in [0.08, 0.024, 0.008, 0.003] {
        let mut rows = Vec::new();
        let mut targets = Vec::new();
        for s in &slopes {
            let distance = (s.value - dot(s.basis, weights)) / threshold;
            let w = s.width / (1. + distance * distance).sqrt().sqrt();
            rows.push(s.basis.map(|x| x * w));
            targets.push(s.value * w);
        }
        for i in 0..TERMS {
            let mut damping = [0.; TERMS];
            damping[i] = 0.012 * ((i + 1) as f64).powi(2);
            rows.push(damping);
            targets.push(0.);
        }
        weights = crate::geometry::least_squares(&rows, &targets)?.0;
    }
    let (cols, rows) = (25, 97);
    let mut values = vec![0.; cols * rows];
    for row in 1..rows - 1 {
        let y = unit_position(row, rows);
        for col in 0..cols {
            let x = unit_position(col, cols);
            let mut offset = 0.;
            for _ in 0..6 {
                offset = (x - 0.5) * dot(basis(y - offset), weights);
            }
            values[row * cols + col] = offset;
        }
    }
    let field = Field { cols, rows, values };
    (field.gradient() < 0.27).then_some(field)
}
