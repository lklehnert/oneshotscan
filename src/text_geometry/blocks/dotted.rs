//! Straighten printed dotted rules from the centers of the individual marks.

use anyhow::Result;
use opencv::{core::Mat, imgproc, prelude::*};

#[derive(Clone, Copy)]
struct Dot {
    x: f64,
    y: f64,
}

pub(super) struct Rule {
    dots: Vec<Dot>,
    center: f64,
}

impl Rule {
    pub(super) fn displacement(&self, u: f64, v: f64, w: usize, h: usize) -> (f64, f64) {
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let left = self.dots[0].x;
        let right = self.dots[self.dots.len() - 1].x;
        let outside = (left - x).max(x - right).max(0.0);
        let fade = |distance: f64| {
            let t = (1.0 - distance).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let wx = fade(outside / (0.023 * w as f64));
        // Carry the rule's displacement through the label printed below it.
        // Taper before the next paragraph and keep the silhouette fixed.
        let dy = y - self.center;
        let wy = fade(((-dy - 0.006 * h as f64).max(dy - 0.014 * h as f64)) / (0.022 * h as f64));
        let offset = interpolate(&self.dots, x) - self.center;
        (offset / (h - 1) as f64, wx * wy)
    }
}

pub(super) fn measure(gray: &[u8], w: usize, h: usize) -> Result<Vec<Rule>> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        (h / 57).max(15) as i32 | 1,
        9.0,
    )?;
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centers = Mat::default();
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centers)?;
    let mut dots: Vec<_> = stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .zip(centers.data_typed::<f64>()?.chunks_exact(2))
        .skip(1)
        .filter_map(|(s, p)| {
            let [x, y] = [p[0], p[1]];
            let (ww, hh, area) = (f64::from(s[2]), f64::from(s[3]), f64::from(s[4]));
            let size = h as f64 / 1800.0;
            ((0.69..0.89).contains(&(y / h as f64))
                && (0.045..0.975).contains(&(x / w as f64))
                && (2.0 * size..=9.0 * size).contains(&ww)
                && (2.0 * size..=6.0 * size).contains(&hh)
                && (0.48..=3.0).contains(&(ww / hh))
                && area >= 4.0 * size * size
                && area >= 0.45 * ww * hh)
                .then_some(Dot { x, y })
        })
        .collect();
    dots.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    Ok(fit_rules(&dots, w as f64, h as f64))
}

fn fit_rules(dots: &[Dot], width: f64, height: f64) -> Vec<Rule> {
    let min_pitch = width * 0.0035;
    let max_pitch = width * 0.0092;
    let mut predecessor = vec![None; dots.len()];
    let mut used = vec![false; dots.len()];
    for (i, b) in dots.iter().enumerate() {
        let start = dots[..i].partition_point(|a| a.x < b.x - max_pitch);
        let end = dots[..i].partition_point(|a| a.x <= b.x - min_pitch);
        predecessor[i] = (start..end)
            .filter_map(|j| {
                let a = dots[j];
                let dx = b.x - a.x;
                let dy = (b.y - a.y).abs();
                // Follow neighboring marks with roughly constant spacing.
                let pitch = predecessor[j].map_or(dx, |k: usize| a.x - dots[k].x);
                let change = (dx - pitch).abs() / pitch;
                (dy < 0.31 * dx + 0.5 && change < 0.34).then_some((j, dy / dx + change))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|pair| pair.0);
    }
    let mut output = Vec::new();
    for i in (0..dots.len()).rev() {
        if used[i] {
            continue;
        }
        let mut path = vec![i];
        let mut next = predecessor[i];
        while let Some(j) = next.filter(|&j| !used[j]) {
            path.push(j);
            next = predecessor[j];
        }
        if path.len() < 24 || dots[i].x - dots[*path.last().unwrap_or(&i)].x < 0.21 * width {
            continue;
        }
        for &j in &path {
            used[j] = true;
        }
        let points: Vec<_> = path.iter().rev().map(|&j| dots[j]).collect();
        if let Some(rule) = fit(&points, height) {
            output.push(rule);
        }
    }
    output
}

fn interpolate(dots: &[Dot], x: f64) -> f64 {
    let i = dots.partition_point(|p| p.x < x).clamp(1, dots.len() - 1);
    let [a, b] = [dots[i - 1], dots[i]];
    let t = ((x - a.x) / (b.x - a.x)).clamp(0.0, 1.0);
    a.y + t * (b.y - a.y)
}

fn fit(points: &[Dot], height: f64) -> Option<Rule> {
    let center = points.iter().map(|p| p.y).sum::<f64>() / points.len() as f64;
    let rms =
        (points.iter().map(|p| (p.y - center).powi(2)).sum::<f64>() / points.len() as f64).sqrt();
    if !(0.0011 * height..=0.010 * height).contains(&rms) {
        return None;
    }
    // Predict every interior dot from its two neighbors. This guards
    // against punctuation and isolated components in adjoining rows.
    let supported = points
        .windows(3)
        .filter(|p| {
            let expected = interpolate(&[p[0], p[2]], p[1].x);
            (p[1].y - expected).abs() < 0.00072 * height
        })
        .count();
    if supported * 10 < (points.len() - 2) * 9 {
        return None;
    }
    let dots = points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let y = if i == 0 || i + 1 == points.len() {
                p.y
            } else {
                let around = interpolate(&[points[i - 1], points[i + 1]], p.x);
                0.5 * (around + p.y)
            };
            Dot { x: p.x, y }
        })
        .collect();
    Some(Rule { dots, center })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_a_dotted_rule_that_curves_downward() -> Result<()> {
        let (w, h) = (1240, 1800);
        let mut pixels = vec![220; w * h];
        for i in 0..68 {
            let x = 660 + 7 * i;
            let y = 1428 + (0.026 * (i as f64 - 34.0).max(0.0).powi(2)).round() as usize;
            for dy in 0..3 {
                for dx in 0..4 {
                    pixels[(y + dy) * w + x + dx] = 45;
                }
            }
        }
        let rules = measure(&pixels, w, h)?;
        assert_eq!(rules.len(), 1);
        let rule = &rules[0];
        let at = |x: f64, y: f64| rule.displacement(x / (w - 1) as f64, y / (h - 1) as f64, w, h);
        let left = at(661.0, rule.center);
        let right = at(1128.0, rule.center);
        assert!(left.1 > 0.99 && right.1 > 0.99);
        assert!((right.0 - left.0) * (h - 1) as f64 > 25.0);
        assert_eq!(at(1128.0, 1520.0).1, 0.0);
        Ok(())
    }
}
