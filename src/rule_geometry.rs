//! Neighboring hairline rules can reveal residual shear on sparse forms.

pub(crate) mod residual;

use anyhow::Result;
use opencv::{
    core::{self, Mat, Point, Scalar},
    imgproc,
    prelude::*,
};

use crate::text_geometry::{cubic_fit, poly};

const BINS: usize = 24;

#[derive(Clone, Copy)]
struct Rule {
    left: f64,
    right: f64,
    y: f64,
    curve: [f64; 4],
}

impl Rule {
    fn offset(&self, x: f64) -> f64 {
        let t = (x - self.left) / (self.right - self.left);
        poly(self.curve, 2.0 * t.clamp(0.0, 1.0) - 1.0)
    }
}

pub struct Rules {
    rules: Vec<Rule>,
    frames: Vec<(Rule, Rule)>,
    w: f64,
    h: f64,
}

impl Rules {
    pub fn displacement(&self, u: f64, v: f64, fallback: f64) -> f64 {
        let (x, y) = (u * self.w, v * self.h);
        let mut offsets = 0.0;
        let mut weights = 0.0;
        let mut support: f64 = 0.0;
        let mut coverage: f64 = 0.0;

        for rule in &self.rules {
            let distance = (y - rule.y) / (0.045 * self.h);
            let weight = (-0.5 * distance * distance).exp();
            let outside = (rule.left - x).max(x - rule.right).max(0.0);
            let fade = (1.0 - outside / (0.06 * self.w)).max(0.0);
            offsets += weight * rule.offset(x) * fade;
            weights += weight;
            support = support.max(weight);
            coverage = coverage.max(weight * fade);
        }

        let edge = (u.min(1.0 - u) / 0.035).min(1.0) * (v.min(1.0 - v) / 0.06).min(1.0);
        let broad = support * offsets / weights.max(1e-12);
        let (local, local_support) = self.frame_displacement(x, y);
        // Preserve the other guide where the printed rules have no evidence.
        let coverage = local_support + (1.0 - local_support) * coverage;
        let measured = (broad * (1.0 - local_support) + local * local_support) / self.h;
        edge * measured + (1.0 - edge * coverage) * fallback
    }

    fn frame_displacement(&self, x: f64, y: f64) -> (f64, f64) {
        let mut local = 0.0;
        let mut support = 0.0;
        for (top, bottom) in &self.frames {
            let left = top.left.max(bottom.left);
            let right = top.right.min(bottom.right);
            let outside_x = (left - x).max(x - right).max(0.0);
            let outside_y = (top.y - y).max(y - bottom.y).max(0.0);
            let weight = fade(outside_x / (0.085 * self.w)) * fade(outside_y / (0.065 * self.h));
            if weight > support {
                let t = ((y - top.y) / (bottom.y - top.y)).clamp(0.0, 1.0);
                local = top.offset(x) * (1.0 - t) + bottom.offset(x) * t;
                support = weight;
            }
        }

        (local, support)
    }
}

fn fade(distance: f64) -> f64 {
    let t = (1.0 - distance).max(0.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn detect(preview: &[u8], w: usize, h: usize) -> Result<Option<Rules>> {
    let rules = candidates(preview, w, h, w * 2 / 3, 0.0015)?;

    // One long line could be a deliberately slanted graphic. Require nearby
    // independent rules to show the same displacement on the overlapping span.
    let agree = |a: &Rule, b: &Rule| {
        let separation = (a.y - b.y).abs() / h as f64;
        if !(0.008..=0.105).contains(&separation) {
            return false;
        }

        let start = a.left.max(b.left);
        let end = a.right.min(b.right);
        let samples = std::array::from_fn::<_, 7, _>(|i| start + (end - start) * i as f64 / 6.0);
        let (mut signal, mut difference) = (0.0, 0.0);
        for x in samples {
            let (a, b) = (a.offset(x), b.offset(x));
            signal += (a * a + b * b) * 0.5;
            difference += (a - b).powi(2);
        }

        difference < 0.55 * signal
    };

    let supported: Vec<_> = rules
        .iter()
        .map(|rule| rules.iter().filter(|other| agree(rule, other)).count() >= 2)
        .collect();
    let rules: Vec<_> = rules
        .into_iter()
        .zip(supported)
        .filter_map(|(rule, keep)| keep.then_some(rule))
        .collect();
    if rules.len() < 3 {
        return Ok(None);
    }

    let narrow: Vec<_> = candidates(preview, w, h, w * 3 / 10, 0.0)?
        .into_iter()
        .filter(|rule| ((rule.right - rule.left) as usize + 1) < w * 2 / 3)
        .collect();
    let frames = frames(&narrow, &rules, w as f64, h as f64);
    Ok(Some(Rules {
        rules,
        frames,
        w: (w - 1) as f64,
        h: (h - 1) as f64,
    }))
}

fn frames(shorter: &[Rule], broad: &[Rule], w: f64, h: f64) -> Vec<(Rule, Rule)> {
    let mut frames = Vec::new();
    for (i, a) in shorter.iter().enumerate() {
        for b in &shorter[i + 1..] {
            let (top, bottom) = if a.y < b.y { (a, b) } else { (b, a) };
            if !(0.10 * h..=0.28 * h).contains(&(bottom.y - top.y))
                || (top.left - bottom.left).abs() > 0.035 * w
                || (top.right - bottom.right).abs() > 0.035 * w
                || broad
                    .iter()
                    .any(|rule| rule.y > top.y - 0.055 * h && rule.y < bottom.y + 0.055 * h)
            {
                continue;
            }

            // Matching extents could be coincidental. Require both borders to
            // bow the same way after removing their individual slopes.
            let left = top.left.max(bottom.left);
            let right = top.right.min(bottom.right);
            let bow = |rule: &Rule, t: f64| {
                rule.offset(left + (right - left) * t)
                    - ((1.0 - t) * rule.offset(left) + t * rule.offset(right))
            };
            let (mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0);
            for t in [0.2, 0.35, 0.5, 0.65, 0.8] {
                let (x, y) = (bow(top, t), bow(bottom, t));
                aa += x * x;
                bb += y * y;
                ab += x * y;
            }

            if aa.min(bb) >= 5.0 * (0.0014 * h).powi(2) && ab >= 0.8 * (aa * bb).sqrt() {
                frames.push((*top, *bottom));
            }
        }
    }

    frames
}

fn candidates(
    preview: &[u8],
    w: usize,
    h: usize,
    min_width: usize,
    min_offset: f64,
) -> Result<Vec<Rule>> {
    Ok(traces(preview, w, h, min_width)?
        .iter()
        .filter_map(|trace| {
            fit(
                &trace.samples,
                trace.left,
                trace.right,
                h as f64,
                min_offset,
            )
        })
        .collect())
}

struct Trace {
    left: f64,
    right: f64,
    samples: Vec<(f64, f64)>,
}

fn traces(preview: &[u8], w: usize, h: usize, min_width: usize) -> Result<Vec<Trace>> {
    traces_with_margin(preview, w, h, min_width, w / 25)
}

fn traces_with_margin(
    preview: &[u8],
    w: usize,
    h: usize,
    min_width: usize,
    margin: usize,
) -> Result<Vec<Trace>> {
    let gap = (h / 300).max(2);
    let mut ridges = vec![0_u8; preview.len()];
    let edge_y = (h / 20).max(gap);
    for y in edge_y..h - edge_y {
        for x in margin..w - margin {
            let i = y * w + x;
            let background = preview[i - gap * w].min(preview[i + gap * w]);
            if background.saturating_sub(preview[i]) >= 22 {
                ridges[i] = 255;
            }
        }
    }

    // Reconnect dropout in thin rules, not the spaces between words or columns.
    let image = Mat::new_rows_cols_with_data(h as i32, w as i32, &ridges)?;
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        core::Size::new((w / 100).max(3) as i32 | 1, 3),
    )?;
    let mut closed = Mat::default();
    imgproc::morphology_ex(
        &image,
        &mut closed,
        imgproc::MORPH_CLOSE,
        &kernel,
        Point::new(-1, -1),
        1,
        core::BORDER_CONSTANT,
        Scalar::all(0.0),
    )?;

    let (mut labels, mut stats, mut centers) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&closed, &mut labels, &mut stats, &mut centers)?;
    let labels = labels.data_typed::<i32>()?;
    let mut rules = Vec::new();
    for (id, stat) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let (left, top, width, height) = (
            stat[0] as usize,
            stat[1] as usize,
            stat[2] as usize,
            stat[3] as usize,
        );
        if width < min_width || height > h / 27 || stat[4] as usize > 4 * width {
            continue;
        }

        let mut bins: [Vec<f64>; BINS] = std::array::from_fn(|_| Vec::new());
        for x in left..left + width {
            // Use only measured ink, not the pixels added by closing.
            let mut rows = (top..top + height).filter(|&y| {
                let i = y * w + x;
                ridges[i] != 0 && labels[i] == id as i32
            });
            if let Some(first) = rows.next() {
                let last = rows.next_back().unwrap_or(first);
                if last - first < gap {
                    bins[(x - left) * BINS / width].push(0.5 * (first + last) as f64);
                }
            }
        }

        let samples: Vec<_> = bins
            .iter_mut()
            .enumerate()
            .filter_map(|(i, rows)| {
                if rows.len() < (width / (2 * BINS)).max(1) {
                    return None;
                }

                rows.sort_unstable_by(f64::total_cmp);
                Some((
                    2.0 * (i as f64 + 0.5) / BINS as f64 - 1.0,
                    rows[rows.len() / 2],
                ))
            })
            .collect();
        rules.push(Trace {
            left: left as f64,
            right: (left + width - 1) as f64,
            samples,
        });
    }

    Ok(rules)
}

fn fit(
    samples: &[(f64, f64)],
    left: f64,
    right: f64,
    height: f64,
    min_offset: f64,
) -> Option<Rule> {
    if samples.len() < BINS - 4 {
        return None;
    }

    let mut curve = cubic_fit(samples.iter().copied())?;
    let center = curve[0] + curve[2] / 3.0;
    for fold in 0..2 {
        let model = cubic_fit(samples.iter().copied().skip(fold).step_by(2))?;
        let mut flat = 0.0;
        let mut residual = 0.0;
        for &(x, y) in samples.iter().skip(1 - fold).step_by(2) {
            flat += (y - center).powi(2);
            residual += (y - poly(model, x)).powi(2);
        }

        if residual >= 0.52 * flat && (min_offset > 0.0 || residual > 0.30 * samples.len() as f64) {
            return None;
        }
    }

    curve[0] -= center;
    let amplitude = samples
        .iter()
        .map(|&(x, _)| poly(curve, x).abs())
        .fold(0.0, f64::max);
    if !(min_offset * height..=0.019 * height).contains(&amplitude) {
        return None;
    }

    Some(Rule {
        left,
        right,
        y: center,
        curve,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 560;
    const H: usize = 800;

    fn preview(lines: &[(usize, f64)]) -> Vec<u8> {
        let mut pixels = vec![220; W * H];
        for &(center, amplitude) in lines {
            for x in 44..W - 44 {
                let t = (x as f64 - 0.5 * W as f64) / (0.5 * W as f64);
                let offset = amplitude * (t + 0.4 * (t * t - 0.24));
                let y = (center as f64 + offset).round() as usize;
                pixels[y * W + x] = 45;
                pixels[(y + 1) * W + x] = 45;
            }
        }

        pixels
    }

    #[test]
    fn follows_matching_rules_without_moving_remote_content() -> Result<()> {
        let image = preview(&[(300, 11.0), (340, 11.0), (380, 11.0)]);
        let rules = detect(&image, W, H)?.expect("three nearby rules agree");
        let row = 340.0 / (H - 1) as f64;
        assert!(rules.displacement(0.82, row, 0.0) * H as f64 > 5.0);
        assert!(rules.displacement(0.18, row, 0.0) * (H as f64) < -5.0);
        assert!(rules.displacement(0.82, 0.80, 0.0).abs() * (H as f64) < 0.01);
        assert_eq!(rules.displacement(1.0, row, 0.0), 0.0);
        let fallback = 0.008;
        assert!((rules.displacement(0.82, 0.80, fallback) - fallback).abs() < 1e-5);
        assert!(
            (rules.displacement(0.82, row, fallback) - rules.displacement(0.82, row, 0.0)).abs()
                < 0.001
        );

        Ok(())
    }

    #[test]
    fn corrects_a_separate_frame_only_when_both_borders_bow_together() -> Result<()> {
        for bottom_amplitude in [9.0, -9.0] {
            let mut image = preview(&[(430, 11.0), (470, 11.0), (510, 11.0)]);
            for (center, amplitude) in [(110, 9.0), (260, bottom_amplitude)] {
                for x in 270..500 {
                    let t = (x - 270) as f64 / 229.0;
                    let y = (f64::from(center) + amplitude * (1.0 - (2.0 * t - 1.0).powi(2)))
                        .round() as usize;
                    image[y * W + x] = 45;
                    image[(y + 1) * W + x] = 45;
                }
            }

            let rules = detect(&image, W, H)?.expect("the three table rules always agree");
            let row = 185.0 / (H - 1) as f64;
            let center = rules.displacement(385.0 / (W - 1) as f64, row, 0.0) * H as f64;
            if bottom_amplitude > 0.0 {
                assert_eq!(rules.frames.len(), 1);
                assert!(center > 2.0, "frame center displacement: {center}");
            } else {
                assert!(rules.frames.is_empty());
                assert!(center.abs() < 0.01);
            }
            assert!(rules.displacement(0.25, row, 0.0).abs() * (H as f64) < 0.01);
        }

        Ok(())
    }

    #[test]
    fn ignores_flat_isolated_or_disagreeing_rules() -> Result<()> {
        for lines in [
            &[(300, 0.0), (340, 0.0), (380, 0.0)][..],
            &[(340, 11.0)],
            &[(300, 11.0), (340, -11.0), (380, 11.0)],
        ] {
            assert!(detect(&preview(lines), W, H)?.is_none());
        }

        Ok(())
    }
}
