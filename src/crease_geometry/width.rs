//! Estimate horizontal foreshortening from repeated glyph shapes.

use super::{Bilinear, Fold, components};
use opencv::prelude::*;

const GLYPH_W: usize = 12;
const GLYPH_H: usize = 16;
const GLYPH_SIZE: usize = GLYPH_W * GLYPH_H;

struct Glyph {
    x: f64,
    y: f64,
    height: f64,
    aspect: f64,
    shape: [f32; GLYPH_SIZE],
}

#[derive(Clone, Copy)]
struct Observation {
    x: f64,
    y: f64,
    relative_x: f64,
    ratio: f64,
}

pub(super) struct Guide {
    center: f64,
    top: f64,
    bottom: f64,
    ratio: f64,
    score: f64,
}

impl Guide {
    pub(super) fn offset(&self, u: f64, v: f64) -> f64 {
        // Reduce the sampling step across the compressed strip. Distribute
        // the compensating expansion over the wider shoulders.
        let dx = u - self.center;
        let distance = dx.abs();
        let core = 0.009;
        let end = 0.039;
        let displacement = if distance <= core {
            distance
        } else {
            let t = ((distance - core) / (end - core)).min(1.0);
            (1.0 - t).powi(2) * (core * (1.0 + 2.0 * t) + (end - core) * t)
        };
        let outside = (self.top - v).max(v - self.bottom).max(0.0);
        let fade = (1.0 - outside / 0.039).clamp(0.0, 1.0);
        let fade = fade * fade * (3.0 - 2.0 * fade);
        let margin = (v.min(1.0 - v) / 0.025).min(1.0);
        0.9 * (self.ratio - 1.0) * dx.signum() * displacement * fade * margin
    }
}

pub(super) fn measure(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
) -> anyhow::Result<Vec<Guide>> {
    let (labels, stats) = components(w, h, pixels)?;
    let labels = labels.data_typed::<i32>()?;
    let scale = w.max(h) as f64 / 1600.0;
    let glyphs: Vec<_> = stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
        .filter_map(|(id, s)| {
            let (left, top, width, height, area) = (s[0], s[1], s[2], s[3], s[4]);
            let (ww, hh) = (f64::from(width), f64::from(height));
            let x = (f64::from(left) + 0.5 * ww) / (w - 1) as f64;
            let y = (f64::from(top) + 0.5 * hh) / (h - 1) as f64;
            let relative = x - fold.shape(y).0;
            if relative.abs() > 0.085
                || !(8.0 * scale..=22.0 * scale).contains(&hh)
                || ww < 4.0 * scale
                || ww > 1.35 * hh
                || !(0.22 * ww * hh..0.92 * ww * hh).contains(&f64::from(area))
            {
                return None;
            }

            let shape = std::array::from_fn(|i| {
                let x = (i % GLYPH_W) as f64;
                let y = (i / GLYPH_W) as f64;
                let xy = [
                    (x + 0.5) * ww / GLYPH_W as f64 - 0.5,
                    (y + 0.5) * hh / GLYPH_H as f64 - 0.5,
                ];
                Bilinear::at(xy, width as usize, height as usize).sample(|i| {
                    let x = left as usize + i % width as usize;
                    let y = top as usize + i / width as usize;
                    f64::from(labels[y * w + x] == id as i32)
                }) as f32
            });
            Some((
                relative,
                Glyph {
                    x,
                    y,
                    height: hh,
                    aspect: ww / hh,
                    shape,
                },
            ))
        })
        .collect();

    // Compare the same shapes at similar type sizes from outside the fold.
    // Agreement among three exemplars helps reject another letter or font.
    let mut references: Vec<_> = glyphs
        .iter()
        .filter(|(relative, _)| relative.abs() >= 0.037)
        .map(|(_, glyph)| glyph)
        .collect();
    references.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));
    let observed: Vec<_> = glyphs
        .iter()
        .filter(|(relative, _)| relative.abs() <= 0.047)
        .filter_map(|&(relative_x, ref glyph)| {
            let first = references.partition_point(|g| g.y < glyph.y - 0.10);
            let last = references.partition_point(|g| g.y <= glyph.y + 0.10);
            let ratio = compare_glyph(glyph, &references[first..last], scale)?;
            Some(Observation {
                x: glyph.x,
                y: glyph.y,
                relative_x,
                ratio,
            })
        })
        .collect();

    Ok(guides(&observed))
}

fn compare_glyph(target: &Glyph, references: &[&Glyph], scale: f64) -> Option<f64> {
    let mut best = [(f32::INFINITY, 0.0); 3];
    for reference in references {
        if (reference.height - target.height).abs() > 2.0 * scale
            || (reference.x - target.x).abs() < 0.020
            || !(0.55..1.60).contains(&(target.aspect / reference.aspect))
        {
            continue;
        }
        let error = target
            .shape
            .iter()
            .zip(reference.shape)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / GLYPH_SIZE as f32;
        let j = best.partition_point(|(e, _)| *e <= error);
        if j < best.len() {
            best.copy_within(j..2, j + 1);
            best[j] = (error, reference.aspect);
        }
    }

    let [a, b, c] = best;
    let aspects = [a.1, b.1, c.1];
    let spread =
        aspects.into_iter().fold(f64::MIN, f64::max) - aspects.into_iter().fold(f64::MAX, f64::min);
    (a.0 <= 0.065 && c.0 <= 0.095 && spread <= 0.22)
        .then(|| target.aspect / median(aspects.to_vec()))
}

fn guides(observations: &[Observation]) -> Vec<Guide> {
    let mut candidates = Vec::new();
    for row in 2..19 {
        let v = f64::from(row) * 0.05;
        for i in -6..=6 {
            let x = f64::from(i) * 0.006;
            let samples: Vec<_> = observations
                .iter()
                .filter(|o| (o.relative_x - x).abs() <= 0.012 && (o.y - v).abs() <= 0.085)
                .copied()
                .collect();
            if let Some(guide) = corroborated(samples) {
                candidates.push(guide);
            }
        }
    }

    candidates.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut accepted: Vec<Guide> = Vec::new();
    for guide in candidates {
        if accepted.iter().all(|other| {
            (other.center - guide.center).abs() >= 0.076
                || other.bottom + 0.078 < guide.top
                || guide.bottom + 0.078 < other.top
        }) {
            accepted.push(guide);
        }
    }
    accepted
}

fn corroborated(mut samples: Vec<Observation>) -> Option<Guide> {
    if samples.len() < 5 {
        return None;
    }
    samples.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));
    let top = samples.first()?.y;
    let bottom = samples.last()?.y;
    let mut breaks = vec![0];
    let mut last = top;
    for (i, glyph) in samples.iter().enumerate().skip(1) {
        if glyph.y - last >= 0.009 {
            breaks.push(i);
            last = glyph.y;
        }
    }
    if breaks.len() < 3 || bottom - top < 0.030 {
        return None;
    }
    breaks.push(samples.len());

    let ratio = median(samples.iter().map(|glyph| glyph.ratio).collect());
    if !(0.70..=0.91).contains(&ratio) {
        return None;
    }

    // Test the scale on each printed row using only glyphs from other rows.
    let mut gain = 0.0;
    for row in breaks.windows(2) {
        let start = row[0];
        let end = row[1];
        if samples.len() - (end - start) < 3 {
            return None;
        }
        let estimate = median(
            samples[..start]
                .iter()
                .chain(&samples[end..])
                .map(|glyph| glyph.ratio)
                .collect(),
        );
        if (estimate - ratio).abs() > 0.09 {
            return None;
        }
        let (before, after) = samples[start..end]
            .iter()
            .map(|glyph| {
                (
                    (glyph.ratio - 1.0).abs(),
                    (glyph.ratio / estimate - 1.0).abs(),
                )
            })
            .fold((0.0, 0.0), |(a, b), (c, d)| (a + c, b + d));
        if after >= 0.67 * before {
            return None;
        }
        gain += before - after;
    }

    Some(Guide {
        center: median(samples.iter().map(|p| p.x).collect()),
        top,
        bottom,
        ratio,
        score: gain,
    })
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stretches_only_when_widths_agree_across_distinct_rows() {
        let observations = |ratio| {
            (0..8)
                .map(|i| Observation {
                    x: 0.479 + f64::from(i % 2) * 0.003,
                    y: 0.62 + f64::from(i / 2) * 0.015,
                    relative_x: -0.021 + f64::from(i % 2) * 0.003,
                    ratio: ratio + 0.01 * f64::from(i % 3),
                })
                .collect::<Vec<_>>()
        };
        let observed = observations(0.78);
        let selected = guides(&observed);
        assert_eq!(selected.len(), 1);
        let guide = &selected[0];
        let u = guide.center;
        let v = 0.64;
        let slope = 1.0 + (guide.offset(u + 0.004, v) - guide.offset(u - 0.004, v)) / 0.008;
        assert!((0.79..0.83).contains(&slope));
        assert_eq!(guide.offset(u + 0.005, 0.54), 0.0);
        assert_eq!(guide.offset(u + 0.05, v), 0.0);
        assert!(guides(&observations(0.99)).is_empty());

        let repeated_row = observed
            .iter()
            .map(|glyph| Observation { y: 0.64, ..*glyph })
            .collect::<Vec<_>>();
        assert!(guides(&repeated_row).is_empty());
    }
}
