//! Correct shallow residual waves measured on adjacent long printed rules.

mod frame;

pub(crate) use frame::refine_header;

use super::{BINS, Trace, fade, traces};
use crate::{crease_geometry, geometry::Grid};
use anyhow::Result;
use opencv::core::Mat;

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> Result<Option<Grid>> {
    let edge = 1600.0 / width.max(height) as f64;
    let w = (width as f64 * edge).round() as usize;
    let h = (height as f64 * edge).round() as usize;
    if w.min(h) < 300 {
        return Ok(None);
    }
    let gray = crease_geometry::preview(grid, source, w, h, 0)?;
    let Some(profile) = measure(&gray, w, h)? else {
        return Ok(None);
    };
    let mut result = grid.clone();
    crease_geometry::apply_local_warp(&mut result, |u, v| [0.0, profile.offset(u, v, w, h)]);
    Ok(Some(result))
}

struct Rule {
    left: f64,
    right: f64,
    row: f64,
    samples: [(f64, f64); BINS],
}

impl Rule {
    fn new(trace: Trace) -> Option<Self> {
        if trace.samples.len() != BINS {
            return None;
        }
        let samples: [(f64, f64); BINS] = trace.samples.try_into().ok()?;
        let row = samples.iter().map(|p| p.1).sum::<f64>() / BINS as f64;
        let mut values = samples.map(|(x, y)| {
            (
                (x + 1.0) * (trace.right - trace.left) * 0.5 + trace.left,
                y - row,
            )
        });
        let raw = values;
        for (i, p) in values.iter_mut().enumerate().skip(1).take(BINS - 2) {
            p.1 = 0.16 * raw[i - 1].1 + 0.68 * raw[i].1 + 0.16 * raw[i + 1].1;
        }
        Some(Self {
            left: trace.left,
            right: trace.right,
            row,
            samples: values,
        })
    }

    fn at(&self, x: f64) -> f64 {
        let j = self.samples.partition_point(|p| p.0 < x).clamp(1, BINS - 1);
        let [(a, y), (b, z)] = [self.samples[j - 1], self.samples[j]];
        y + (z - y) * ((x - a) / (b - a)).clamp(0.0, 1.0)
    }
}

struct Profile {
    rules: [Rule; 3],
}

impl Profile {
    fn offset(&self, u: f64, v: f64, w: usize, h: usize) -> f64 {
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let [a, b, c] = &self.rules;
        let (lo, hi) = if y <= b.row { (a, b) } else { (b, c) };
        let t = ((y - lo.row) / (hi.row - lo.row)).clamp(0.0, 1.0);
        let outside = (a.row - y).max(y - c.row).max(0.0);
        let delta = |rule: &Rule| {
            let outside = (rule.left - x).max(x - rule.right).max(0.0);
            rule.at(x) * fade(outside / (0.062 * w as f64))
        };
        let edge = (u.min(1.0 - u) / 0.035).min(1.0);
        (delta(lo) * (1.0 - t) + delta(hi) * t) * fade(outside / (0.062 * h as f64)) * edge
            / (h - 1) as f64
    }
}

fn measure(gray: &[u8], w: usize, h: usize) -> Result<Option<Profile>> {
    let mut rules: Vec<_> = traces(gray, w, h, w * 3 / 4)?
        .into_iter()
        .filter_map(Rule::new)
        .collect();
    rules.sort_unstable_by(|a, b| a.row.total_cmp(&b.row));
    let best = rules
        .windows(3)
        .enumerate()
        .filter_map(|(i, set)| {
            let [a, b, c] = set else { return None };
            let separation = |span| (0.016 * h as f64..=0.105 * h as f64).contains(&span);
            if !separation(b.row - a.row) || !separation(c.row - b.row) {
                return None;
            }
            let start = a.left.max(b.left).max(c.left);
            let end = a.right.min(b.right).min(c.right);
            if end - start < 0.72 * w as f64 {
                return None;
            }
            let mut energy = 0.0;
            let mut error = 0.0;
            for j in 0..BINS {
                let x = start + (end - start) * j as f64 / (BINS - 1) as f64;
                let values = [a.at(x), b.at(x), c.at(x)];
                let mean = values.iter().sum::<f64>() / 3.0;
                energy += values.iter().map(|y| y * y).sum::<f64>();
                error += values.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
            }
            let rms = (energy / (3 * BINS) as f64).sqrt();
            // Require independent lines with a shared residual. Subpixel
            // sampling noise and large, unmodelled folds are left alone.
            ((0.00038 * h as f64..=0.0034 * h as f64).contains(&rms) && error < 0.70 * energy)
                .then_some((i, energy - error))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1));
    Ok(best.map(|(i, _)| Profile {
        rules: std::array::from_fn(|_| rules.remove(i)),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrects_shared_small_waves_on_three_rules() -> Result<()> {
        let w = 824;
        let h = 1200;
        let make = |rows: &[(usize, f64)]| {
            let mut pixels = vec![237; w * h];
            for &(row, amplitude) in rows {
                for x in 82..775 {
                    let phase = (x - 82) as f64 / 693.0;
                    let shift = amplitude * (phase * std::f64::consts::TAU * 2.4).sin();
                    let y = (row as f64 + shift).round() as usize;
                    pixels[y * w + x] = 38;
                    pixels[(y + 1) * w + x] = 38;
                }
            }
            pixels
        };
        let observed = [(390, 1.8), (443, 2.4), (505, 2.1)];
        let profile = measure(&make(&observed), w, h)?.expect("multiple rules share the wave");
        let u = (82.0 + 0.104 * 693.0) / (w - 1) as f64;
        let v = 443.0 / (h - 1) as f64;
        assert!(profile.offset(u, v, w, h) * h as f64 > 1.1);
        assert_eq!(profile.offset(1.0, v, w, h), 0.0);
        assert_eq!(profile.offset(u, 0.8, w, h), 0.0);
        assert!(measure(&make(&observed[..2]), w, h)?.is_none());
        assert!(measure(&make(&[(390, 0.0), (443, 0.0), (505, 0.0)]), w, h)?.is_none());
        Ok(())
    }
}
