mod baselines;
mod blocks;
mod directions;
mod fold_review;

pub(crate) use baselines::{BaselineCorrection, refine as refine_baselines};
pub(crate) use blocks::{
    ParagraphSpacing, refine_fold_text, refine_outer_text, refine_paragraph_spacing,
    refine_paragraphs, refine_text_detail,
};
pub(crate) use directions::refine as refine_directions;
pub(crate) use fold_review::{PrintComparison, PrintEvidence};

use anyhow::Result;
use opencv::{
    core::{self, Mat},
    imgproc,
    prelude::*,
};

use crate::{
    geometry::Grid,
    raster::{Bilinear, unit_position},
    structure_geometry,
};

const ANALYSIS_EDGE: usize = 1200;

pub enum Refinement {
    Text(Grid),
    Structure { grid: Grid, text_used: bool },
}

pub fn refine(
    grid: &Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> Result<Option<Refinement>> {
    let scale = ANALYSIS_EDGE as f64 / width.max(height) as f64;
    let width = (width as f64 * scale).round() as usize;
    let height = (height as f64 * scale).round() as usize;
    if width.min(height) < 128 {
        return Ok(None);
    }

    let mut gray = Mat::default();
    imgproc::cvt_color_def(source, &mut gray, imgproc::COLOR_RGB2GRAY)?;
    let mut gray8 = Mat::default();
    gray.convert_to(&mut gray8, core::CV_8U, 255.0, 0.0)?;

    let (source_w, source_h) = (source.cols() as usize, source.rows() as usize);
    let data = gray8.data_typed::<u8>()?;
    let mut preview = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let point = grid.sample(unit_position(x, width), unit_position(y, height));
            let taps = Bilinear::at(point, source_w, source_h);
            let pixel = if taps.inside {
                taps.sample(|i| f64::from(data[i])).round() as u8
            } else {
                255
            };
            preview.push(pixel);
        }
    }

    let baselines = detect_baselines(&preview, width, height, false)?;
    if let Some(grid) = refine_from_lines(grid, &baselines, height) {
        return Ok(Some(Refinement::Text(grid)));
    }

    // Work from an explicitly typed RGB image regardless of the source Mat format.
    let mut rgb8 = Mat::default();
    source.convert_to(&mut rgb8, core::CV_8UC3, 255.0, 0.0)?;
    let rgb = rgb8.data_typed::<core::Vec3b>()?;
    let mut chroma = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let point = grid.sample(unit_position(x, width), unit_position(y, height));
            let taps = Bilinear::at(point, source_w, source_h);
            let opponent = if taps.inside {
                let [r, g, b] = std::array::from_fn(|c| taps.sample(|i| f64::from(rgb[i][c])));
                // Relative color is less sensitive to lighting than a raw channel difference.
                (150.0 - 180.0 * (r + g - 2.0 * b) / (r + g + b).max(51.0))
                    .round()
                    .clamp(0.0, 255.0) as u8
            } else {
                150
            };
            chroma.push(opponent);
        }
    }

    let local_text = local_text_field(grid, &baselines, height);
    let supplement = |u: f64, v: f64| {
        local_text.as_ref().map_or(0.0, |field| {
            let point = [u * (grid.width - 1) as f64, v * (grid.height - 1) as f64];
            Bilinear::at(point, grid.width, grid.height).sample(|i| field[i])
        })
    };

    Ok(
        structure_geometry::refine(grid, &preview, &chroma, width, height, supplement)?.map(
            |(grid, panel_used)| Refinement::Structure {
                grid,
                text_used: panel_used && local_text.is_some(),
            },
        ),
    )
}

pub(crate) fn orient_recovered_grid(grid: Grid, source: &Mat) -> Result<Grid> {
    // Only the axis is judged from print. The direction within that
    // axis follows the input image's top-to-bottom orientation.
    let choice = {
        let mid = grid.height / 2;
        let left = grid.get(0, mid);
        let right = grid.get(grid.width - 1, mid);
        let reverse_rows = left[1] > right[1];
        Grid {
            width: grid.height,
            height: grid.width,
            points: (0..grid.width)
                .flat_map(|v| (0..grid.height).map(move |u| (u, v)))
                .map(|(u, v)| {
                    if reverse_rows {
                        grid.get(grid.width - 1 - v, u)
                    } else {
                        grid.get(v, grid.height - 1 - u)
                    }
                })
                .collect(),
        }
    };
    let support = |grid: &Grid| -> Result<(usize, f64)> {
        let (w, h) = grid.output_size(ANALYSIS_EDGE)?;
        if w.min(h) < 280 {
            return Ok((0, 0.0));
        }
        let gray = crate::crease_geometry::preview(grid, source, w, h, 0)?;
        let rows = detect_baselines(&gray, w, h, true)?;
        Ok((
            rows.len(),
            rows.iter().map(|line| line.right - line.left).sum(),
        ))
    };
    let old = support(&grid)?;
    let new = support(&choice)?;
    if new.0 >= 3 && new.1 >= old.1 * 1.8 + 0.6 && choice.validate().is_ok() {
        Ok(choice)
    } else {
        Ok(grid)
    }
}

#[derive(Clone, Copy)]
struct Glyph {
    x: f64,
    bottom: f64,
    width: f64,
    height: f64,
}

fn detect_baselines(
    preview: &[u8],
    width: usize,
    height: usize,
    small_type: bool,
) -> Result<Vec<Baseline>> {
    let gray = Mat::new_rows_cols_with_data(height as i32, width as i32, preview)?;
    let block = ((width.min(height) as f64 * 0.034) as i32).max(15) | 1;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &gray,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        block,
        12.0,
    )?;

    let (mut labels, mut stats, mut centers) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centers)?;
    let scale = height as f64 / ANALYSIS_EDGE as f64;
    let mut glyphs = Vec::new();
    for row in stats.data_typed::<i32>()?.chunks_exact(5).skip(1) {
        let (left, top, w, h, area) = (row[0], row[1], row[2], row[3], row[4]);
        let (w, h) = (f64::from(w), f64::from(h));
        let min_height = if small_type { 4.0 } else { 6.0 };
        if (min_height * scale..=25.0 * scale).contains(&h)
            && w >= 2.0 * scale
            && w <= 1.4 * h
            && f64::from(area) > 0.12 * w * h
        {
            glyphs.push(Glyph {
                x: f64::from(left) + 0.5 * w,
                bottom: f64::from(top) + h - 0.5,
                width: w,
                height: h,
            });
        }
    }

    // Extremely dense texture is not reliable evidence of a line of type.
    if glyphs.len() > 15_000 {
        return Ok(Vec::new());
    }

    glyphs.sort_unstable_by(|a, b| a.x.total_cmp(&b.x));
    let lines = chain_glyphs(&glyphs, scale);
    let mut baselines: Vec<_> = lines
        .iter()
        .filter_map(|line| Baseline::fit(line, width, height, small_type))
        .collect();
    baselines.sort_unstable_by(|a, b| a.y.total_cmp(&b.y));
    Ok(baselines)
}

fn chain_glyphs(glyphs: &[Glyph], scale: f64) -> Vec<Vec<Glyph>> {
    let mut next = vec![None; glyphs.len()];
    let mut previous = vec![None::<(usize, f64)>; glyphs.len()];
    for (i, a) in glyphs.iter().enumerate() {
        let first = glyphs.partition_point(|b| b.x < a.x + 2.0 * scale);
        let mut best = None::<(usize, f64)>;
        for (j, b) in glyphs.iter().enumerate().skip(first) {
            let dx = b.x - a.x;
            if dx >= 3.0 * a.height {
                break;
            }

            let gap = dx - 0.5 * (a.width + b.width);
            let dy = (b.bottom - a.bottom).abs();
            let dh = (b.height - a.height).abs();
            if dy > 0.16 * dx + 0.22 * a.height || dh > 0.42 * a.height || gap < -0.1 * a.height {
                continue;
            }

            let score = gap + 2.2 * dy + 1.2 * dh + 0.1 * dx;
            if best.is_none_or(|(_, s)| score < s) {
                best = Some((j, score));
            }
        }

        let Some((j, score)) =
            best.filter(|&(j, score)| previous[j].is_none_or(|(_, old_score)| score < old_score))
        else {
            continue;
        };

        if let Some((k, _)) = previous[j] {
            next[k] = None;
        }

        previous[j] = Some((i, score));
        next[i] = Some(j);
    }

    let mut lines: Vec<Vec<Glyph>> = Vec::new();
    for i in 0..glyphs.len() {
        if previous[i].is_some() || next[i].is_none() {
            continue;
        }

        let mut line = vec![glyphs[i]];
        let mut at = i;
        while let Some(j) = next[at] {
            line.push(glyphs[j]);
            at = j;
        }

        if line.len() < 3 {
            continue;
        }

        // Bridge word spaces, but not a gutter or a move across text rows.
        let first = line[0];
        let best = lines
            .iter()
            .enumerate()
            .filter_map(|(j, earlier)| {
                let end = *earlier.last()?;
                let dx = first.x - end.x;
                let height = 0.5 * (first.height + end.height);
                if dx <= 0.0
                    || dx >= 4.0 * height
                    || (first.height - end.height).abs() > 0.38 * height
                {
                    return None;
                }

                let back = earlier[earlier.len().saturating_sub(6)];
                let slope = ((end.bottom - back.bottom) / (end.x - back.x)).clamp(-0.15, 0.15);
                let error = (first.bottom - end.bottom - slope * dx).abs();
                (error < 0.43 * height).then_some((j, dx + 2.0 * error))
            })
            .min_by(|(_, a), (_, b)| a.total_cmp(b));

        if let Some((j, _)) = best {
            lines[j].extend(line);
        } else {
            lines.push(line);
        }
    }

    lines
}

struct Baseline {
    left: f64,
    right: f64,
    y: f64,
    curve: [f64; 4],
}

impl Baseline {
    fn fit(line: &[Glyph], width: usize, height: usize, small_type: bool) -> Option<Self> {
        let (left, right) = (line.first()?.x, line.last()?.x);
        let span = right - left;
        let (minimum_glyphs, minimum_span) = if small_type { (8, 0.08) } else { (12, 0.14) };
        if line.len() < minimum_glyphs || span < minimum_span * width as f64 {
            return None;
        }

        let coords = || {
            line.iter()
                .map(|g| (2.0 * (g.x - left) / span - 1.0, g.bottom))
        };
        let first = cubic_fit(coords())?;
        let glyph_height = line.iter().map(|g| g.height).sum::<f64>() / line.len() as f64;
        let tolerance = (0.22 * glyph_height).max(1.5 * height as f64 / ANALYSIS_EDGE as f64);
        let inliers = || coords().filter(|&(x, y)| (poly(first, x) - y).abs() < tolerance);
        let n = inliers().count();
        if n * 3 < line.len() * 2 {
            return None;
        }

        let curve = cubic_fit(inliers())?;
        let noise = (inliers()
            .map(|(x, y)| (poly(curve, x) - y).powi(2))
            .sum::<f64>()
            / n as f64)
            .sqrt();
        let mean = curve[0] + curve[2] / 3.0;
        if noise > 1.65 * height as f64 / ANALYSIS_EDGE as f64
            || (poly(curve, 1.0) - poly(curve, -1.0)).abs() > 0.12 * span
        {
            return None;
        }

        Some(Self {
            left: left / (width - 1) as f64,
            right: right / (width - 1) as f64,
            y: mean / (height - 1) as f64,
            curve: [curve[0] - mean, curve[1], curve[2], curve[3]].map(|v| v / (height - 1) as f64),
        })
    }

    fn displacement(&self, x: f64) -> f64 {
        let t = ((x - self.left) / (self.right - self.left)).clamp(0.0, 1.0);
        poly(self.curve, 2.0 * t - 1.0)
    }
}

pub(crate) fn poly([a, b, c, d]: [f64; 4], x: f64) -> f64 {
    a + x * (b + x * (c + x * d))
}

pub(crate) fn cubic_fit(points: impl Iterator<Item = (f64, f64)>) -> Option<[f64; 4]> {
    let mut matrix = [[0.0; 5]; 4];
    for (x, y) in points {
        let basis = [1.0, x, x * x, x * x * x];
        for (row, &v) in matrix.iter_mut().zip(&basis) {
            for (cell, &w) in row.iter_mut().zip(&basis) {
                *cell += v * w;
            }
            row[4] += v * y;
        }
    }

    for col in 0..4 {
        let pivot =
            (col..4).max_by(|&a, &b| matrix[a][col].abs().total_cmp(&matrix[b][col].abs()))?;
        matrix.swap(pivot, col);
        let value = matrix[col][col];
        if value.abs() < 1e-9 {
            return None;
        }

        matrix[col] = matrix[col].map(|v| v / value);
        let pivot = matrix[col];
        for (i, row) in matrix.iter_mut().enumerate() {
            if i != col {
                let factor = row[col];
                for j in col..=4 {
                    row[j] -= factor * pivot[j];
                }
            }
        }
    }

    Some(matrix.map(|row| row[4]))
}

fn displacement_field<'a>(
    grid: &Grid,
    lines: impl Iterator<Item = &'a Baseline> + Clone,
) -> Vec<f64> {
    let mut field = vec![0.0; grid.points.len()];
    for y in 1..grid.height - 1 {
        let v = unit_position(y, grid.height);
        for x in 1..grid.width - 1 {
            let u = unit_position(x, grid.width);
            let (mut sum, mut weight, mut magnitude) = (0.0, 0.0, 0.0);
            for line in lines.clone() {
                let vertical = (v - line.y) / 0.042;
                let horizontal = (line.left - u).max(u - line.right).max(0.0) / 0.036;
                if vertical.abs() > 3.5 || horizontal > 3.5 {
                    continue;
                }

                let k = (-0.5 * vertical.powi(2) - horizontal.powi(2)).exp();
                let displacement = line.displacement(u).clamp(-0.02, 0.02);
                sum += k * displacement;
                weight += k;
                magnitude += k * displacement.abs();
            }

            if weight <= 1.0 || magnitude < 1e-9 {
                continue;
            }

            let confidence = ((weight - 1.0) / 2.0).clamp(0.0, 1.0);
            let coherence = ((sum.abs() / magnitude - 0.25) / 0.55).clamp(0.0, 1.0);
            let taper = (u.min(1.0 - u) / 0.07).min(1.0) * (v.min(1.0 - v) / 0.075).min(1.0);
            field[y * grid.width + x] = (sum / weight) * confidence * coherence * taper;
        }
    }

    field
}

fn refine_from_lines(grid: &Grid, lines: &[Baseline], height: usize) -> Option<Grid> {
    if lines.len() < 8 {
        return None;
    }

    // An isolated or decorative line must not pull the rest of the page.
    // Fit alternating text rows separately and require each to predict the
    // curvature of the held-out rows before composing the final warp.
    for first in 0..=1 {
        let field = displacement_field(grid, lines.iter().skip(first).step_by(2));
        let (mut before, mut after) = (0.0, 0.0);
        for line in lines.iter().skip(1 - first).step_by(2) {
            let mut sampled = [(0.0, 0.0); 12];
            for (i, pair) in sampled.iter_mut().enumerate() {
                let x = line.left + (line.right - line.left) * unit_position(i, 12);
                let pt = [
                    x * (grid.width - 1) as f64,
                    line.y * (grid.height - 1) as f64,
                ];
                let dy = Bilinear::at(pt, grid.width, grid.height).sample(|j| field[j]);
                let original = line.displacement(x);
                *pair = (original, original - dy);
            }

            let mean = sampled.iter().map(|p| p.1).sum::<f64>() / sampled.len() as f64;
            before += sampled.iter().map(|p| p.0.powi(2)).sum::<f64>();
            after += sampled.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>();
        }

        if before <= 1e-8 || after >= 0.94 * before {
            return None;
        }
    }

    let field = displacement_field(grid, lines.iter());
    if !field.iter().any(|d| d.abs() * height as f64 >= 1.0) {
        return None;
    }

    let mut refined = grid.clone();
    for (i, pt) in refined.points.iter_mut().enumerate() {
        if field[i] != 0.0 {
            let u = unit_position(i % grid.width, grid.width);
            let v = unit_position(i / grid.width, grid.height);
            *pt = grid.sample(u, v + field[i]);
        }
    }

    refined.validate().ok()?;
    Some(refined)
}

fn local_text_field(grid: &Grid, lines: &[Baseline], height: usize) -> Option<Vec<f64>> {
    let mut consensus = Vec::new();
    for line in lines {
        let peers: Vec<_> = lines
            .iter()
            .filter(|peer| {
                let overlap = line.right.min(peer.right) - line.left.max(peer.left);
                let separation = (line.y - peer.y).abs();
                (0.003..0.05).contains(&separation) && overlap >= 0.62 * (line.right - line.left)
            })
            .collect();
        if peers.len() < 2 {
            continue;
        }

        let probes: [(f64, f64, f64); 12] = std::array::from_fn(|i| {
            let t = unit_position(i, 12);
            let x = line.left + (line.right - line.left) * t;
            let predicted =
                peers.iter().map(|peer| peer.displacement(x)).sum::<f64>() / peers.len() as f64;
            (2.0 * t - 1.0, line.displacement(x), predicted)
        });
        let variance = |values: [f64; 12]| {
            let mean = values.iter().sum::<f64>() / values.len() as f64;
            values
                .iter()
                .map(|v| ((v - mean) * height as f64).powi(2))
                .sum::<f64>()
                / values.len() as f64
        };

        let before = variance(probes.map(|(_, measured, _)| measured));
        let after = variance(probes.map(|(_, measured, predicted)| measured - predicted));
        if before < 0.42 || after > 0.7 * before {
            continue;
        }

        // Store the neighbors' prediction, not the tested line's measurement.
        // A local column can then help even when unrelated rows elsewhere disagree.
        let mut curve = cubic_fit(probes.into_iter().map(|(t, _, predicted)| (t, predicted)))?;
        curve[0] = -curve[2] / 3.0;
        consensus.push(Baseline {
            left: line.left,
            right: line.right,
            y: line.y,
            curve,
        });
    }

    if consensus.len() < 2 {
        return None;
    }

    let mut field = displacement_field(grid, consensus.iter());
    for d in &mut field {
        *d = d.clamp(-0.004, 0.004);
    }

    field
        .iter()
        .any(|d| d.abs() * height as f64 >= 0.65)
        .then_some(field)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_reorients_a_sideways_recovered_grid() -> Result<()> {
        let (w, h) = (440, 600);
        let mut source = Mat::new_rows_cols_with_default(
            h,
            w,
            opencv::core::CV_32FC3,
            opencv::core::Scalar::all(1.0),
        )?;
        for i in 0..12 {
            imgproc::put_text(
                &mut source,
                "Text spacing keeps rows legible",
                opencv::core::Point::new(54, 60 + i * 36),
                imgproc::FONT_HERSHEY_SIMPLEX,
                0.62,
                opencv::core::Scalar::all(0.0),
                1,
                imgproc::LINE_8,
                false,
            )?;
        }
        let sideways =
            identity().map_points(|[u, v]| [v * f64::from(w - 1), (1.0 - u) * f64::from(h - 1)]);
        let recovered = orient_recovered_grid(sideways, &source)?;
        assert_eq!((recovered.width, recovered.height), (45, 31));
        assert_eq!(recovered.get(0, 0), [0.0, 0.0]);
        assert_eq!(recovered.get(44, 30), [f64::from(w - 1), f64::from(h - 1)]);
        Ok(())
    }

    fn identity() -> Grid {
        let (width, height) = (31, 45);
        let points = (0..height)
            .flat_map(|y| {
                (0..width).map(move |x| [unit_position(x, width), unit_position(y, height)])
            })
            .collect();
        Grid {
            width,
            height,
            points,
        }
    }

    fn curved_lines() -> Vec<Baseline> {
        (0..24)
            .map(|i| Baseline {
                left: 0.05,
                right: 0.95,
                y: 0.20 + 0.025 * f64::from(i),
                curve: [-0.004, 0.0, 0.012, 0.0],
            })
            .collect()
    }

    #[test]
    fn agrees_on_curved_text_without_moving_the_page_boundary() {
        let grid = identity();
        let refined = refine_from_lines(&grid, &curved_lines(), 1200).expect("shared curvature");
        let difference = refined.sample(0.5, 0.5)[1] - 0.5;
        assert!((-0.0045..-0.0025).contains(&difference));
        for (i, point) in grid.points.iter().enumerate() {
            let (x, y) = (i % grid.width, i / grid.width);
            if x == 0 || x == grid.width - 1 || y == 0 || y == grid.height - 1 {
                assert_eq!(*point, refined.get(x, y));
            }
        }
    }

    #[test]
    fn abstains_when_nearby_rows_disagree() {
        let mut lines = curved_lines();
        for line in lines.iter_mut().step_by(2) {
            line.curve = line.curve.map(|c| -c);
        }

        assert!(refine_from_lines(&identity(), &lines, 1200).is_none());
        assert!(refine_from_lines(&identity(), &lines[..1], 1200).is_none());
    }

    #[test]
    fn local_text_trusts_a_supported_paragraph_not_an_isolated_decoration() {
        let grid = identity();
        let mut lines: Vec<_> = curved_lines().into_iter().take(5).collect();
        lines[4].y = 0.7;
        lines[4].curve = [0.005, 0.01, -0.015, 0.0];
        let field = local_text_field(&grid, &lines, 1200).expect("nearby text agreement");
        assert!(field[grid.width * 10 + 15] < -0.002);
        assert_eq!(field[grid.width * 31 + 15], 0.0);
        assert!(local_text_field(&grid, &lines[..2], 1200).is_none());
    }
}
