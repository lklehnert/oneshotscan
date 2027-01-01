//! Check proposed fold warps against the same observed text in source space.

use super::{ANALYSIS_EDGE, detect_baselines};
use crate::{
    crease_geometry,
    geometry::Grid,
    raster::{Xy, unit_position},
};
use anyhow::Result;
use opencv::core::Mat;
use serde::Serialize;

const PROBES: usize = 15;

struct ObservedLine {
    chart: [Xy; PROBES],
    source: [Xy; PROBES],
}

pub(crate) struct PrintEvidence {
    lines: Vec<ObservedLine>,
    preview_height: f64,
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct PrintComparison {
    pub matched_rows: usize,
    pub affected_rows: usize,
    pub straighter_rows: usize,
    pub more_bent_rows: usize,
    pub distorted_spacing_rows: usize,
    pub before_px: f64,
    pub after_px: f64,
}

impl PrintComparison {
    pub(crate) fn improvement(&self) -> Option<f64> {
        let gain = self.before_px - self.after_px;
        (self.affected_rows >= 3
            && self.straighter_rows >= 3
            && self.straighter_rows > self.more_bent_rows
            && self.distorted_spacing_rows == 0
            && gain >= 0.18
            && self.after_px <= 0.88 * self.before_px)
            .then_some(gain * (self.affected_rows as f64).sqrt())
    }
}

impl PrintEvidence {
    pub(super) fn row_count(&self) -> usize {
        self.lines.len()
    }

    pub(crate) fn read(grid: &Grid, source: &Mat, [width, height]: [usize; 2]) -> Result<Self> {
        let scale = ANALYSIS_EDGE as f64 / width.max(height) as f64;
        let [w, h] = [width, height].map(|n| (n as f64 * scale).round() as usize);
        let mut lines = Vec::new();
        if w.min(h) >= 205 {
            let gray = crease_geometry::preview(grid, source, w, h, 0)?;
            let mut rows = detect_baselines(&gray, w, h, false)?;
            if rows.len() < 6 {
                rows = detect_baselines(&gray, w, h, true)?;
            }
            for row in rows {
                let left = row.left.max(0.055);
                let right = row.right.min(0.945);
                if right - left < 0.14 || !(0.07..=0.93).contains(&row.y) {
                    continue;
                }
                let chart = std::array::from_fn(|i| {
                    let u = left + unit_position(i, PROBES) * (right - left);
                    [u, row.y + row.displacement(u)]
                });
                let source = chart.map(|[u, v]| grid.sample(u, v));
                lines.push(ObservedLine { chart, source });
                if lines.len() == 220 {
                    break;
                }
            }
        }
        Ok(Self {
            lines,
            preview_height: h as f64,
        })
    }

    pub(crate) fn compare(&self, candidate: &Grid) -> Option<PrintComparison> {
        let mut result = PrintComparison {
            matched_rows: 0,
            affected_rows: 0,
            straighter_rows: 0,
            more_bent_rows: 0,
            distorted_spacing_rows: 0,
            before_px: 0.0,
            after_px: 0.0,
        };
        let row_error = |points: &[Xy]| {
            let mean = points.iter().map(|p| p[1]).sum::<f64>() / points.len() as f64;
            let variance =
                points.iter().map(|p| (p[1] - mean).powi(2)).sum::<f64>() / points.len() as f64;
            variance.sqrt() * self.preview_height
        };
        for line in &self.lines {
            let Some(mapped) = line
                .source
                .iter()
                .zip(line.chart)
                .map(|(&source, uv)| candidate.unproject(source, uv, 0.35))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            result.matched_rows += 1;
            // Each interval starts at the same observed pair. A sudden change
            // in its width can cut into letters even when their row is level.
            if mapped
                .windows(2)
                .zip(line.chart.windows(2))
                .any(|(after, before)| {
                    let ratio = (after[1][0] - after[0][0]) / (before[1][0] - before[0][0]);
                    !(0.68..=1.48).contains(&ratio)
                })
            {
                result.distorted_spacing_rows += 1;
            }

            let before = row_error(&line.chart);
            let after = row_error(&mapped);
            if (before - after).abs() < 0.12 {
                continue;
            }
            result.affected_rows += 1;
            result.before_px += before;
            result.after_px += after;
            result.straighter_rows += usize::from(before > after + 0.20);
            result.more_bent_rows += usize::from(after > before + 0.20);
        }
        if result.affected_rows == 0 || result.matched_rows * 5 < self.lines.len() * 4 {
            return None;
        }
        result.before_px /= result.affected_rows as f64;
        result.after_px /= result.affected_rows as f64;
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_the_same_rows_and_rejects_text_compression() {
        let curve = |u: f64| 0.012 * (u - 0.5).abs();
        let evidence = PrintEvidence {
            preview_height: 900.0,
            lines: (0..5)
                .map(|row| {
                    let chart = std::array::from_fn(|i| {
                        let u = 0.16 + 0.67 * unit_position(i, PROBES);
                        [u, 0.3 + row as f64 * 0.03 + curve(u)]
                    });
                    ObservedLine {
                        chart,
                        source: chart.map(|[u, v]| [900.0 * u, 900.0 * v]),
                    }
                })
                .collect(),
        };
        let grid = |strength: f64, compress: bool| Grid {
            width: 41,
            height: 41,
            points: (0..41)
                .flat_map(|y| {
                    (0..41).map(move |x| {
                        let [u, v] = [unit_position(x, 41), unit_position(y, 41)];
                        let x = if compress {
                            u + 0.10 * (u * std::f64::consts::TAU).sin()
                        } else {
                            u
                        };
                        [900.0 * x, 900.0 * (v + strength * curve(x))]
                    })
                })
                .collect(),
        };
        assert!(
            evidence
                .compare(&grid(1.0, false))
                .unwrap()
                .improvement()
                .is_some()
        );
        assert!(
            evidence
                .compare(&grid(-1.0, false))
                .unwrap()
                .improvement()
                .is_none()
        );
        let compressed = evidence.compare(&grid(1.0, true)).unwrap();
        assert!(compressed.distorted_spacing_rows > 0);
        assert!(compressed.improvement().is_none());
    }
}
