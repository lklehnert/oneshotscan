//! Use glyph baselines to refine a visible fold across isolated lines of type.

use super::{Fold, hat};
use opencv::prelude::*;

#[derive(Clone, Copy)]
struct Glyph {
    x: f64,
    bottom: f64,
    height: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Guide {
    row: f64,
    center: f64,
    left: f64,
    right: f64,
    amplitude: f64,
    quality: f64,
}

impl Guide {
    fn shape(self, u: f64) -> f64 {
        hat((u - self.center)
            / if u < self.center {
                self.left
            } else {
                self.right
            })
    }

    pub(super) fn offset(self, u: f64, v: f64) -> f64 {
        // Fade into the neighboring rows and hold the recovered page edge.
        let distance = (((v - self.row).abs() - 0.006) / 0.015).clamp(0.0, 1.0);
        let fade = (1.0 - distance).powi(2) * (1.0 + 2.0 * distance);
        self.shape(u) * self.amplitude * fade * (v.min(1.0 - v) / 0.023).min(1.0)
    }
}

pub(super) fn measure(
    w: usize,
    h: usize,
    fold: &Fold,
    pixels: &[u8],
) -> anyhow::Result<Vec<Guide>> {
    let (_, stats) = super::components(w, h, pixels)?;
    let scale = h as f64 / 946.0;
    let mut glyphs: Vec<_> = stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .skip(1)
        .filter_map(|s| {
            let width = f64::from(s[2]);
            let height = f64::from(s[3]);
            let bottom = f64::from(s[1]) + height - 0.5;
            let x = (f64::from(s[0]) + width * 0.5) / (w - 1) as f64;
            let center = fold.shape(bottom / (h - 1) as f64).0;
            ((8.0 * scale..=22.0 * scale).contains(&height)
                && width >= 2.0 * scale
                && width <= 1.4 * height
                && f64::from(s[4]) > 0.20 * width * height
                && (-0.11..0.078).contains(&(x - center)))
            .then_some(Glyph { x, bottom, height })
        })
        .collect();
    glyphs.sort_unstable_by(|a, b| a.bottom.total_cmp(&b.bottom));

    let mut candidates = Vec::new();
    for row in (h / 18..h - 5).step_by(2) {
        let v = row as f64 / (h - 1) as f64;
        if fold.guides.iter().any(|g| (g.row - v).abs() < 0.022) {
            continue;
        }
        let start = glyphs.partition_point(|g| g.bottom < row as f64 - 5.0 * scale);
        let end = glyphs.partition_point(|g| g.bottom <= row as f64 + 2.0 * scale);
        let mut line = glyphs[start..end].to_vec();
        line.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
        let center = fold.shape(v).0;
        candidates.extend(
            line.chunk_by(|a, b| b.x - a.x <= 0.023)
                .filter_map(|line| fit(line, center, h)),
        );
    }

    candidates.sort_unstable_by(|a, b| b.quality.total_cmp(&a.quality));
    let mut guides: Vec<Guide> = Vec::new();
    for candidate in candidates {
        if guides
            .iter()
            .all(|other| (other.row - candidate.row).abs() >= 0.046)
        {
            guides.push(candidate);
        }
    }
    Ok(guides)
}

fn fit(line: &[Glyph], center: f64, h: usize) -> Option<Guide> {
    if line.len() < 13
        || line.last()?.x - line.first()?.x < 0.079
        || line.windows(2).any(|p| p[1].x - p[0].x > 0.023)
    {
        return None;
    }

    let row = line
        .iter()
        .map(|glyph| glyph.bottom - 0.5 * glyph.height)
        .sum::<f64>()
        / (line.len() * (h - 1)) as f64;
    let mut best: Option<Guide> = None;
    for center in [-0.015, -0.010, -0.005, 0.0, 0.005, 0.010, 0.015].map(|d| center + d) {
        if line.partition_point(|p| p.x < center) < 5
            || line.iter().filter(|p| p.x > center + 0.010).count() < 4
        {
            continue;
        }
        for left in [0.031, 0.048, 0.067] {
            for right in [0.019, 0.029, 0.046, 0.067] {
                let mut guide = Guide {
                    row,
                    center,
                    left,
                    right,
                    amplitude: 0.0,
                    quality: 0.0,
                };
                if line.iter().filter(|p| p.x < center - 0.5 * left).count() < 3
                    || line.iter().filter(|p| p.x > center + 0.5 * right).count() < 3
                {
                    continue;
                }

                let mut amplitudes: [f64; 2] = [0.0; 2];
                let mut valid = true;
                let mut gain = 0.0;
                for (parity, amplitude) in amplitudes.iter_mut().enumerate() {
                    let training = || line.iter().skip(parity).step_by(2);
                    let axis = |p: &Glyph| 20.0 * (p.x - center);
                    let baseline = linear(training().map(|p| (axis(p), p.bottom)));
                    let shape = linear(training().map(|p| (axis(p), guide.shape(p.x))));
                    let dot = |p: &Glyph| {
                        let x = axis(p);
                        (p.bottom - baseline(x), guide.shape(p.x) - shape(x))
                    };
                    let (xy, xx) = training()
                        .map(dot)
                        .fold((0.0, 0.0), |(xy, xx), (y, x)| (xy + x * y, xx + x * x));
                    *amplitude = xy / xx.max(1.0e-8);
                    let (before, after) = line
                        .iter()
                        .skip(1 - parity)
                        .step_by(2)
                        .map(dot)
                        .fold((0.0, 0.0), |(a, b), (y, x)| {
                            (a + y * y, b + (y - x * *amplitude).powi(2))
                        });
                    if after > 0.52 * before || after > 0.70 * line.len() as f64 {
                        valid = false;
                        break;
                    }
                    gain += before - after;
                }

                let amplitude = 0.5 * (amplitudes[0] + amplitudes[1]);
                if valid
                    && (0.0022..=0.0075).contains(&(amplitude.abs() / h as f64))
                    && (amplitudes[0] - amplitudes[1]).abs() < 0.45 * amplitude.abs()
                {
                    guide.amplitude = amplitude / (h - 1) as f64;
                    guide.quality = gain / line.len() as f64;
                    if best.is_none_or(|b| guide.quality > b.quality) {
                        best = Some(guide);
                    }
                }
            }
        }
    }
    best
}

fn linear(points: impl Iterator<Item = (f64, f64)>) -> impl Fn(f64) -> f64 {
    let (n, x, y, xx, xy) = points.fold((0.0, 0.0, 0.0, 0.0, 0.0), |(n, x, y, xx, xy), (u, v)| {
        (n + 1.0, x + u, y + v, xx + u * u, xy + u * v)
    });
    let slope = (n * xy - x * y) / (n * xx - x * x).max(1.0e-8);
    move |u| y / n + slope * (u - x / n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_an_asymmetric_heading_kink_and_keeps_a_straight_line() {
        let expected = Guide {
            row: 0.79,
            center: 0.489,
            left: 0.067,
            right: 0.029,
            amplitude: -0.004,
            quality: 0.0,
        };
        let line = |folded: bool| {
            (0..27)
                .map(|i| {
                    let x = 0.42 + 0.0049 * f64::from(i);
                    let baseline = 760.0 + 13.0 * (x - 0.5) + 0.13 * f64::from(i % 3);
                    let bottom = baseline
                        + if folded {
                            -3.8 * expected.shape(x)
                        } else {
                            0.0
                        };
                    Glyph {
                        x,
                        bottom,
                        height: 11.0,
                    }
                })
                .collect::<Vec<_>>()
        };

        let measured = fit(&line(true), 0.5, 946).expect("glyphs on both faces support the kink");
        assert!((measured.center - expected.center).abs() <= 0.009);
        assert!(measured.amplitude < -0.003);
        assert_eq!(measured.offset(measured.center, 0.0), 0.0);
        assert_eq!(measured.offset(measured.center, 1.0), 0.0);
        assert!(fit(&line(false), 0.5, 946).is_none());
    }
}
