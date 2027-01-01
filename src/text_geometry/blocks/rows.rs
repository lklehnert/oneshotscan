//! Follow the baseline of a corroborated text row through local waviness.

mod components;
pub(super) mod detail;
pub(super) mod paragraphs;

use crate::text_geometry::Baseline;
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

const RADIUS: usize = 7;
const STATES: usize = 2 * RADIUS + 1;

pub(super) struct Row {
    y: f64,
    left: f64,
    right: f64,
    offsets: Vec<f64>,
}

impl Row {
    fn offset(&self, u: f64) -> f64 {
        let t = ((u - self.left) / (self.right - self.left)).clamp(0.0, 1.0)
            * (self.offsets.len() - 1) as f64;
        let i = (t as usize).min(self.offsets.len() - 2);
        let f = t - i as f64;
        self.offsets[i] + f * (self.offsets[i + 1] - self.offsets[i])
    }
}

pub(super) fn displacement(rows: &[Row], u: f64, v: f64) -> (f64, f64) {
    let (mut value, mut total, mut strongest): (f64, f64, f64) = (0.0, 0.0, 0.0);
    for row in rows {
        let outside = (row.left - u).max(u - row.right).max(0.0);
        let distance = v - row.y;
        let fade = |a: f64| {
            let t = (1.0 - a).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        // Seeds are centered on glyphs. Extend the nearest displacement
        // through the complete end glyph before tapering into the margin.
        let wx = fade((outside - 0.012).max(0.0) / 0.033);
        // Keep the displacement through the height of the glyphs. The
        // falloff below the baseline fits within the interline space.
        let wy = fade(((-distance - 0.009).max(distance - 0.001)) / 0.009);
        let weight = wx * wy;
        if weight > 0.0 {
            value += weight * row.offset(u);
            total += weight;
            strongest = strongest.max(weight);
        }
    }
    let edge = (v.min(1.0 - v) / 0.032).min(1.0) * (u.min(1.0 - u) / 0.03).min(1.0);
    (edge * value / total.max(1.0e-8), strongest)
}

fn outer_row(left: f64, y: f64) -> bool {
    (0.16..0.467).contains(&y) && (y >= 0.42 || left < 0.5) || (0.76..0.975).contains(&y)
}

pub(super) fn measure(gray: &[u8], w: usize, h: usize, lines: &[Baseline]) -> Result<Vec<Row>> {
    let integral = row_profiles(gray, w, h)?;
    let (mut rows, components) = components::measure(gray, w, h)?;
    let additional = components
        .iter()
        .filter(|line| {
            let overlaps = |left: f64, right: f64, y: f64| {
                let shared = line.right.min(right) - line.left.max(left);
                (line.y - y).abs() < 0.0075
                    && shared > 0.55 * (line.right - line.left).min(right - left)
            };
            !lines.iter().any(|b| overlaps(b.left, b.right, b.y))
                && !rows.iter().any(|b| overlaps(b.left, b.right, b.y))
        })
        .collect::<Vec<_>>();
    for line in lines.iter().chain(additional.iter().copied()) {
        if !outer_row(line.left, line.y) {
            continue;
        }
        let peer = |peer: &Baseline| {
            let shared = line.right.min(peer.right) - line.left.max(peer.left);
            (0.005..=0.052).contains(&(line.y - peer.y).abs())
                && shared >= 0.62 * (line.right - line.left).min(peer.right - peer.left)
        };
        if line.right - line.left < 0.18
            && !lines.iter().chain(additional.iter().copied()).any(peer)
        {
            continue;
        }
        let span = (line.right - line.left) * (w - 1) as f64;
        let probes = (span as usize / 10 + 1).max(10);
        let Some(shape) = trace(line, &integral, w, h, probes) else {
            continue;
        };
        let mean = shape.iter().sum::<f64>() / shape.len() as f64;
        let rms =
            (shape.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / shape.len() as f64).sqrt();
        if !(0.85..=14.0).contains(&rms) {
            continue;
        }
        let offsets = shape
            .iter()
            .enumerate()
            .map(|(i, &y)| {
                let prev = shape[i.saturating_sub(1)];
                let next = shape[(i + 1).min(shape.len() - 1)];
                (0.15 * prev + 0.70 * y + 0.15 * next - mean) / (h - 1) as f64
            })
            .collect();
        rows.push(Row {
            y: mean / (h - 1) as f64,
            left: line.left,
            right: line.right,
            offsets,
        });
    }
    Ok(rows)
}

fn row_profiles(gray: &[u8], w: usize, h: usize) -> Result<Vec<f32>> {
    let input = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        Size::new(1, (h / 58).max(13) as i32 | 1),
    )?;
    let mut ink = Mat::default();
    imgproc::morphology_ex_def(&input, &mut ink, imgproc::MORPH_BLACKHAT, &kernel)?;
    let ink = ink.data_typed::<u8>()?;
    let mut integral = vec![0.0_f32; (w + 1) * h];
    for (row, ink) in integral.chunks_exact_mut(w + 1).zip(ink.chunks_exact(w)) {
        for (x, &value) in ink.iter().enumerate() {
            row[x + 1] = row[x] + ((f32::from(value) - 5.0) / 35.0).clamp(0.0, 1.0);
        }
    }

    Ok(integral)
}

fn trace(line: &Baseline, integral: &[f32], w: usize, h: usize, probes: usize) -> Option<Vec<f64>> {
    let row: Vec<_> = (0..probes)
        .map(|i| {
            let x = line.left + (line.right - line.left) * i as f64 / (probes - 1) as f64;
            let col = (x * (w - 1) as f64).round() as usize;
            let top = ((line.y + line.displacement(x)) * (h - 1) as f64).round() as usize;
            let profile = |j: usize| {
                let left = col.saturating_sub(5);
                let right = (col + 6).min(w);
                let p = &integral[j * (w + 1)..(j + 1) * (w + 1)];
                (p[right] - p[left]) / (right - left) as f32
            };
            if top < RADIUS + 2 || top + RADIUS + 2 >= h {
                return (top as f64, [0.0; STATES]);
            }
            let scores = std::array::from_fn(|j| {
                let y = top + j - RADIUS;
                (profile(y - 2) + profile(y - 1) - profile(y + 1) - profile(y + 2)) * 0.50
            });
            (top as f64, scores)
        })
        .collect();

    let supported = row
        .iter()
        .filter(|(_, s)| s.iter().any(|&a| a >= 0.15))
        .count();
    if supported < 8 || supported * 5 < probes * 3 {
        return None;
    }

    // Two independent sets of columns must agree on the baseline
    // rather than on a coincidental descender or edge inside a letter.
    let paths = [follow(&row, Some(0)), follow(&row, Some(1))];
    if !(0..2).all(|parity| confirm(&row, &paths[parity], parity)) {
        return None;
    }
    Some(follow(&row, None))
}

fn follow(row: &[(f64, [f32; STATES])], parity: Option<usize>) -> Vec<f64> {
    let mut parents = vec![[0; STATES]; row.len()];
    let mut previous = [0.0_f32; STATES];
    for (i, ((center, scores), parent)) in row.iter().zip(&mut parents).enumerate() {
        let drift = if i == 0 {
            0.0
        } else {
            (center - row[i - 1].0) as f32
        };
        let mut current = [0.0; STATES];
        for (j, out) in current.iter_mut().enumerate() {
            let cost = |k| previous[k] - 0.023 * (drift + j as f32 - k as f32).powi(2);
            let best = (0..STATES)
                .max_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                .unwrap_or(j);
            parent[j] = best;
            let evidence = if parity.is_none_or(|p| i % 2 == p) {
                scores[j].max(0.0)
            } else {
                0.0
            };
            *out = cost(best) + evidence - 0.003 * j.abs_diff(RADIUS) as f32;
        }
        previous = current;
    }
    let mut state = (0..STATES)
        .max_by(|&a, &b| previous[a].total_cmp(&previous[b]))
        .unwrap_or(RADIUS);
    let mut path = vec![0.0; row.len()];
    for (i, (out, (center, _))) in path.iter_mut().zip(row).enumerate().rev() {
        *out = center + state as f64 - RADIUS as f64;
        state = parents[i][state];
    }
    path
}

fn confirm(row: &[(f64, [f32; STATES])], predicted: &[f64], parity: usize) -> bool {
    let mut errors = Vec::new();
    for (i, ((center, scores), &y)) in row.iter().zip(predicted).enumerate() {
        if i % 2 == parity {
            continue;
        }
        let best = (0..STATES)
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap_or(RADIUS);
        if scores[best] >= 0.15 {
            errors.push((y - center + RADIUS as f64 - best as f64).abs());
        }
    }
    errors.len() >= 4 && errors.iter().filter(|&&e| e <= 2.0).count() * 5 >= errors.len() * 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_geometry::poly;

    #[test]
    fn keeps_an_entire_end_glyph_inside_the_warp() {
        let row = Row {
            y: 0.38,
            left: 0.10,
            right: 0.30,
            offsets: vec![-0.004, 0.004],
        };
        let row = [row];
        let first = displacement(&row, 0.100, 0.38);
        assert_eq!(displacement(&row, 0.089, 0.38), first);
        assert!(displacement(&row, 0.075, 0.38).1 < first.1);
        assert_eq!(displacement(&row, 0.052, 0.38), (0.0, 0.0));
    }

    #[test]
    fn nearby_rows_can_have_different_slopes_and_bends() -> Result<()> {
        let (w, h) = (800, 1200);
        let (left, right) = (96, 600);
        let mut gray = vec![227; w * h];
        let lines = [
            (1020.0, [0.0, 7.0, -4.0, 0.0]),
            (1049.0, [0.0, -6.0, 3.0, 0.0]),
        ];
        let mut seeds = Vec::new();
        for (row, curve) in lines {
            for x in left..=right {
                // Impose word gaps on both column subsets.
                if x % 9 < 6 && x % 61 < 50 {
                    let t = 2.0 * (x - left) as f64 / (right - left) as f64 - 1.0;
                    let bottom = (row + poly(curve, t)).round() as usize;
                    for y in bottom - 9..=bottom {
                        gray[y * w + x] = 45;
                    }
                }
            }
            seeds.push(Baseline {
                y: row / (h - 1) as f64,
                left: left as f64 / (w - 1) as f64,
                right: right as f64 / (w - 1) as f64,
                curve: curve.map(|v| v / (h - 1) as f64),
            });
        }
        let rows = measure(&gray, w, h, &seeds)?;
        assert_eq!(rows.len(), 2);
        for (row, (_, curve)) in rows.iter().zip(lines) {
            for t in [-0.75, -0.25, 0.25, 0.75] {
                let x = row.left + (row.right - row.left) * (t + 1.0) * 0.5;
                let expected = poly(curve, t) - curve[2] / 3.0;
                let observed = row.offset(x) * (h - 1) as f64;
                assert!(
                    (observed - expected).abs() <= 1.3,
                    "{observed} vs {expected}"
                );
                assert!(displacement(&rows, x, row.y).1 > 0.95);
            }
        }
        assert_eq!(displacement(&rows, 0.5, 0.5), (0.0, 0.0));
        Ok(())
    }
}
