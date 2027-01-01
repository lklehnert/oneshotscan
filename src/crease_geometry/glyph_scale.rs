//! Correct inconsistent proportions of matching glyphs on either face of a fold.

pub(crate) mod panel_mesh;

use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use serde::Serialize;

use crate::{
    geometry::{Grid, least_squares},
    raster::{Xy, unit_position},
};

const GLYPH_WIDTH: i32 = 12;
const GLYPH_HEIGHT: i32 = 14;
const DESCRIPTOR: usize = (GLYPH_WIDTH * GLYPH_HEIGHT) as usize;
const ANALYSIS_HEIGHTS: [usize; 3] = [1330, 1450, 1570];

#[derive(Clone, Copy)]
pub(super) enum GlyphMeasurement {
    Bounds,
    InkMoments,
    PanelBounds,
}

struct Glyph {
    center: Xy,
    width: f64,
    log_aspect: f64,
    shape: [f32; DESCRIPTOR],
}

#[derive(Clone, Copy)]
pub(super) struct Fold {
    pub line: usize,
    pub center: f64,
    pub slope: f64,
    pub half_width: f64,
}

impl Fold {
    fn at(self, u: f64) -> f64 {
        self.center + self.slope * (u - 0.5)
    }
}

#[derive(Clone, Copy)]
struct Pair {
    upper: Xy,
    lower: Xy,
    difference: f64,
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct GlyphScaleReview {
    pub glyph_pairs: usize,
    pub row_groups: usize,
    pub held_out_before: f64,
    pub held_out_after: f64,
}

struct Correction {
    fold: Fold,
    extent: Xy,
    coefficients: [f64; 4],
    review: GlyphScaleReview,
}

impl Correction {
    fn displacement(&self, v: f64) -> f64 {
        let from_center = v - self.fold.center;
        // Keep the entire measured crease fixed, including its inclination.
        let distance = from_center.signum() * (from_center.abs() - self.fold.half_width).max(0.0);
        let side = usize::from(distance >= 0.0);
        let t = (distance.abs() / self.extent[side]).min(1.0);
        let compact = distance * (1.0 - t).powi(2);
        (compact * (self.coefficients[2 * side] + 4.0 * t * self.coefficients[2 * side + 1]))
            .clamp(-0.009, 0.009)
    }
}

pub(super) fn refine(
    grid: &Grid,
    source: &Mat,
    folds: &[Fold],
    measurement: GlyphMeasurement,
) -> Result<Option<(Grid, usize, GlyphScaleReview)>> {
    if folds.is_empty() {
        return Ok(None);
    }
    let mut measurements = vec![Vec::new(); folds.len()];
    for (level, height) in ANALYSIS_HEIGHTS.into_iter().enumerate() {
        let Ok((w, h)) = grid.output_size(height) else {
            continue;
        };
        if w < 450 || h < 950 {
            continue;
        }
        let gray = grid.gray_preview(source, w, h)?;
        let glyphs = glyphs(&gray, w, h, measurement)?;
        for (&fold, observed) in folds.iter().zip(&mut measurements) {
            observed.extend(
                match_glyphs(fold, &glyphs)
                    .into_iter()
                    .map(|pair| (level, pair)),
            );
        }
    }
    let best = folds
        .iter()
        .zip(measurements)
        .filter_map(|(&fold, observations)| fit(fold, &merge_observations(observations), folds))
        .filter(|correction| {
            // Sparse matches spread over many rows give a weak estimate of
            // the within-row print scale, even when held-out error decreases.
            !matches!(measurement, GlyphMeasurement::InkMoments)
                || correction.review.glyph_pairs >= 3 * correction.review.row_groups
        })
        .max_by(|a, b| {
            let gain = |c: &Correction| {
                (c.review.held_out_before - c.review.held_out_after)
                    * (c.review.row_groups as f64).sqrt()
            };
            gain(a).total_cmp(&gain(b))
        });
    let Some(correction) = best else {
        return Ok(None);
    };
    let rows: Vec<_> = (0..grid.height)
        .map(|y| {
            let v = unit_position(y, grid.height);
            v + correction.displacement(v)
        })
        .collect();
    if rows.windows(2).any(|p| p[0] >= p[1]) {
        return Ok(None);
    }
    // Sample complete rows, including their endpoints, at the same old
    // ordinate. This preserves existing ruled lines and the paper outline.
    let candidate = Grid {
        width: grid.width,
        height: grid.height,
        points: rows
            .into_iter()
            .flat_map(|v| {
                (0..grid.width).map(move |x| grid.sample(unit_position(x, grid.width), v))
            })
            .collect(),
    };
    Ok(
        (candidate.points != grid.points && candidate.validate().is_ok()).then_some((
            candidate,
            correction.fold.line,
            correction.review,
        )),
    )
}

fn merge_observations(observations: Vec<(usize, Pair)>) -> Vec<Pair> {
    let distance = |a: Xy, b: Xy| (a[0] - b[0]).hypot(a[1] - b[1]);
    let mut groups: Vec<(Pair, Vec<(usize, Pair)>)> = Vec::new();
    for (level, pair) in observations {
        let group = groups
            .iter_mut()
            .filter(|(_, samples)| samples.iter().all(|&(i, _)| i != level))
            .filter_map(|(center, samples)| {
                let separation =
                    distance(pair.upper, center.upper).max(distance(pair.lower, center.lower));
                (separation < 0.0026).then_some((separation, center, samples))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, center, samples)) = group {
            samples.push((level, pair));
            *center = center_pair(samples);
        } else {
            groups.push((pair, vec![(level, pair)]));
        }
    }
    // Resampling must not make one letter vote several times, including
    // when a similar-looking partner wins at a different resolution.
    groups.sort_by_key(|(_, samples)| std::cmp::Reverse(samples.len()));
    let mut pairs: Vec<Pair> = Vec::new();
    for (pair, _) in groups {
        if pairs.iter().all(|p| {
            distance(p.upper, pair.upper) >= 0.0025 && distance(p.lower, pair.lower) >= 0.0025
        }) {
            pairs.push(pair);
        }
    }
    pairs
}

fn center_pair(samples: &[(usize, Pair)]) -> Pair {
    let coordinate =
        |f: fn(Pair) -> f64| median(&mut samples.iter().map(|&(_, p)| f(p)).collect::<Vec<_>>());
    Pair {
        upper: [coordinate(|p| p.upper[0]), coordinate(|p| p.upper[1])],
        lower: [coordinate(|p| p.lower[0]), coordinate(|p| p.lower[1])],
        difference: coordinate(|p| p.difference),
    }
}

fn glyphs(gray: &[u8], w: usize, h: usize, measurement: GlyphMeasurement) -> Result<Vec<Glyph>> {
    let image = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    let panel = matches!(measurement, GlyphMeasurement::PanelBounds);
    let (threshold, block, offset) = if panel {
        (imgproc::ADAPTIVE_THRESH_GAUSSIAN_C, 31, 9.0)
    } else {
        (
            imgproc::ADAPTIVE_THRESH_MEAN_C,
            ((h / 48).max(17) | 1) as i32,
            11.0,
        )
    };
    imgproc::adaptive_threshold(
        &image,
        &mut ink,
        255.0,
        threshold,
        imgproc::THRESH_BINARY_INV,
        block,
        offset,
    )?;
    let (mut labels, mut stats, mut centers) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centers)?;
    let labels = labels.data_typed::<i32>()?;
    let centers = centers.data_typed::<f64>()?;
    let mut background = Mat::default();
    let background = match measurement {
        GlyphMeasurement::Bounds | GlyphMeasurement::PanelBounds => None,
        GlyphMeasurement::InkMoments => {
            imgproc::gaussian_blur_def(&image, &mut background, Size::default(), 3.8)?;
            Some(background.data_typed::<u8>()?)
        }
    };
    let mut glyphs = Vec::new();
    for (id, stat) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let [left, top, width, height, area] = <[i32; 5]>::try_from(stat).unwrap();
        let valid_size = if panel {
            (4..=46).contains(&width) && (7..=44).contains(&height)
        } else {
            width >= 4 && (8..=23).contains(&height)
        };
        if !valid_size {
            continue;
        }
        let (width_f, height_f) = (f64::from(width), f64::from(height));
        let aspect = width_f / height_f;
        let fill = f64::from(area) / (width_f * height_f);
        let center = if panel {
            [
                centers[2 * id] / (w - 1) as f64,
                centers[2 * id + 1] / (h - 1) as f64,
            ]
        } else {
            [
                (f64::from(left) + 0.5 * width_f) / (w - 1) as f64,
                (f64::from(top) + 0.5 * height_f) / (h - 1) as f64,
            ]
        };
        let valid_shape = if panel {
            (0.27..=1.55).contains(&aspect)
                && (0.16..=0.94).contains(&fill)
                && center.iter().all(|c| (0.035..=0.965).contains(c))
        } else {
            (0.34..=1.23).contains(&aspect)
                && (0.19..=0.92).contains(&fill)
                && (0.035..0.95).contains(&(f64::from(left) / w as f64))
                && (0.035..0.95).contains(&(f64::from(top) / h as f64))
        };
        if !valid_shape {
            continue;
        }
        let pixels: Vec<_> = (top..top + height)
            .flat_map(|y| {
                (left..left + width).map(move |x| {
                    f32::from(u8::from(labels[y as usize * w + x as usize] == id as i32))
                })
            })
            .collect();
        let letter = Mat::new_rows_cols_with_data(height, width, &pixels)?;
        let mut resized = Mat::default();
        imgproc::resize(
            &letter,
            &mut resized,
            Size::new(GLYPH_WIDTH, GLYPH_HEIGHT),
            0.0,
            0.0,
            if width >= GLYPH_WIDTH && height >= GLYPH_HEIGHT {
                imgproc::INTER_AREA
            } else {
                imgproc::INTER_LINEAR
            },
        )?;
        let mut blurred = Mat::default();
        imgproc::gaussian_blur_def(&resized, &mut blurred, Size::new(3, 3), 0.65)?;
        let bits = blurred.data_typed::<f32>()?;
        let mean = bits.iter().sum::<f32>() / DESCRIPTOR as f32;
        let length = bits
            .iter()
            .map(|&v| (v - mean).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(0.001);
        let (measured_width, log_aspect) = background
            .and_then(|background| {
                let columns = width as usize;
                let origin = top as usize * w + left as usize;
                ink_moments(&pixels, columns, |i| {
                    let at = origin + i / columns * w + i % columns;
                    background[at].saturating_sub(gray[at])
                })
            })
            .unwrap_or((width_f, -aspect.ln()));
        glyphs.push(Glyph {
            center,
            width: measured_width,
            log_aspect,
            shape: std::array::from_fn(|i| (bits[i] - mean) / length),
        });
    }
    Ok(glyphs)
}

// Estimate the scale from the ink within the component. A faint edge pixel
// has less influence on this measure than on the integer bounding box.
fn ink_moments(mask: &[f32], columns: usize, contrast: impl Fn(usize) -> u8) -> Option<(f64, f64)> {
    let mut mass = 0.0;
    let mut first = [0.0; 2];
    let mut second = [0.0; 2];
    for (i, &ink) in mask.iter().enumerate() {
        if ink == 0.0 {
            continue;
        }
        let weight = (f64::from(contrast(i)) + 15.0).sqrt();
        let position = [(i % columns) as f64, (i / columns) as f64];
        mass += weight;
        for axis in 0..2 {
            first[axis] += weight * position[axis];
            second[axis] += weight * position[axis].powi(2);
        }
    }
    (mass > 0.0).then(|| {
        let [horizontal, vertical] =
            std::array::from_fn(|i| (second[i] / mass - (first[i] / mass).powi(2)).max(0.25));
        (
            (12.0 * horizontal).sqrt(),
            0.5 * (vertical / horizontal).ln(),
        )
    })
}

fn match_glyphs(fold: Fold, glyphs: &[Glyph]) -> Vec<Pair> {
    let side = |sign: f64| {
        glyphs
            .iter()
            .filter(|glyph| {
                let [u, v] = glyph.center;
                (0.014..0.15).contains(&(sign * (v - fold.at(u))))
            })
            .collect::<Vec<_>>()
    };
    let upper = side(-1.0);
    let lower = side(1.0);
    if upper.len().min(lower.len()) < 15 || upper.len() * lower.len() > 350_000 {
        return Vec::new();
    }
    // A glyph only votes if it is the closest match in both directions.
    let mut best_upper = vec![(usize::MAX, 0.80); lower.len()];
    let mut best_lower = vec![(usize::MAX, 0.80); upper.len()];
    for (i, a) in upper.iter().enumerate() {
        for (j, b) in lower.iter().enumerate() {
            if (a.center[0] - b.center[0]).abs() >= 0.14 || (a.width / b.width).ln().abs() > 0.20 {
                continue;
            }
            let score = a.shape.iter().zip(b.shape).map(|(a, b)| a * b).sum::<f32>();
            if score > best_lower[i].1 {
                best_lower[i] = (j, score);
            }
            if score > best_upper[j].1 {
                best_upper[j] = (i, score);
            }
        }
    }
    best_lower
        .into_iter()
        .enumerate()
        .filter_map(|(i, (j, _))| {
            let b = lower.get(j)?;
            let a = upper[i];
            (best_upper[j].0 == i).then_some(Pair {
                upper: a.center,
                lower: b.center,
                difference: a.log_aspect - b.log_aspect,
            })
        })
        .collect()
}

fn fit(fold: Fold, pairs: &[Pair], other_folds: &[Fold]) -> Option<Correction> {
    if pairs.len() < 12 {
        return None;
    }
    let x_range = [
        pairs
            .iter()
            .map(|p| p.upper[0].min(p.lower[0]))
            .fold(1.0, f64::min),
        pairs
            .iter()
            .map(|p| p.upper[0].max(p.lower[0]))
            .fold(0.0, f64::max),
    ];
    if x_range[1] - x_range[0] < 0.32 {
        return None;
    }
    let distances = |p: &Pair| {
        [
            fold.center - fold.half_width - p.upper[1],
            p.lower[1] - fold.center - fold.half_width,
        ]
    };
    let extent: Xy = std::array::from_fn(|side| {
        let edge = if side == 0 {
            fold.center
        } else {
            1.0 - fold.center
        };
        let direction = if side == 0 { -1.0 } else { 1.0 };
        let face = other_folds
            .iter()
            .map(|other| (other.center - fold.center) * direction)
            .filter(|&distance| distance > 0.015)
            .fold(edge, f64::min);
        let max_distance = pairs.iter().map(|p| distances(p)[side]).fold(0.0, f64::max);
        (face - 0.047).min((max_distance + 0.105).max(0.17))
    });
    if extent[0].min(extent[1]) < 0.10 {
        return None;
    }
    let mut groups: Vec<_> = pairs
        .iter()
        .map(|p| (p.upper[1] * 118.0).round() as usize)
        .collect();
    let mut bands = groups.clone();
    bands.sort_unstable();
    bands.dedup();
    if bands.len() < 5 {
        return None;
    }
    for group in &mut groups {
        *group = bands.binary_search(group).ok()? % 2;
    }
    let derivative = |t: f64| {
        if !(0.0..1.0).contains(&t) {
            return [0.0; 2];
        }
        [
            1.0 - 4.0 * t + 3.0 * t * t,
            8.0 * t * (1.0 - t) * (1.0 - 2.0 * t),
        ]
    };
    let rows: Vec<_> = pairs
        .iter()
        .zip(&groups)
        .map(|(p, &group)| {
            let [up, down] = distances(p);
            let [a, b] = derivative(up / extent[0]);
            let [c, d] = derivative(down / extent[1]);
            ([a, b, -c, -d], p.difference, group)
        })
        .collect();
    let mut before = Vec::new();
    let mut after = Vec::new();
    for held_out in [0, 1] {
        let train: Vec<_> = rows
            .iter()
            .filter(|row| row.2 != held_out)
            .copied()
            .collect();
        let test: Vec<_> = rows.iter().filter(|row| row.2 == held_out).collect();
        if train.len().min(test.len()) < 5 {
            return None;
        }
        let model = solve(&train)?;
        let begin = before.len();
        for &&(row, measured, _) in &test {
            let upper = row[0] * model[0] + row[1] * model[1];
            let lower = -row[2] * model[2] - row[3] * model[3];
            let predicted = upper.ln_1p() - lower.ln_1p();
            before.push(measured.abs());
            after.push((measured - predicted).abs());
        }
        if median(&mut before[begin..]) <= median(&mut after[begin..]) {
            return None;
        }
    }
    let prior = median(&mut before);
    let residual = median(&mut after);
    if prior - residual <= 0.018 || residual >= 0.82 * prior {
        return None;
    }
    let coefficients = solve(&rows)?;
    Some(Correction {
        fold,
        extent,
        coefficients,
        review: GlyphScaleReview {
            glyph_pairs: pairs.len(),
            row_groups: bands.len(),
            held_out_before: prior,
            held_out_after: residual,
        },
    })
}

fn solve(rows: &[([f64; 4], f64, usize)]) -> Option<[f64; 4]> {
    let mut fit = [0.0; 4];
    for _ in 0..6 {
        let (mut design, mut observations): (Vec<_>, Vec<_>) = rows
            .iter()
            .map(|&(row, value, _)| {
                let predicted = row.iter().zip(fit).map(|(a, b)| a * b).sum::<f64>();
                let difference = (predicted - value).abs();
                let weight = (1.0 / (difference / 0.08).max(1.0)).sqrt();
                (row.map(|p| p * weight), value * weight)
            })
            .unzip();
        let damping = [0.8, 0.85, 0.8, 0.85];
        design.extend((0..4).map(|i| {
            let mut row = [0.0; 4];
            row[i] = damping[i];
            row
        }));
        observations.extend([0.0; 4]);
        fit = least_squares(&design, &observations)?.0;
    }
    Some(fit.map(|c| c.clamp(-0.22, 0.22)))
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    0.5 * (values[values.len() / 2] + values[(values.len() - 1) / 2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faint_ink_has_less_influence_on_glyph_width() {
        let mask: [f32; 20] = std::array::from_fn(|i| f32::from(u8::from(i % 4 < 3 || i == 11)));
        let (faint, _) = ink_moments(&mask, 4, |i| if i == 11 { 4 } else { 190 }).unwrap();
        let (dark, _) = ink_moments(&mask, 4, |_| 190).unwrap();
        assert!(faint < dark);
        assert!(faint > 2.8);
    }

    #[test]
    fn resampling_does_not_count_the_same_letter_twice() {
        let pair = Pair {
            upper: [0.2, 0.4],
            lower: [0.2, 0.55],
            difference: 0.12,
        };
        let pairs = merge_observations(vec![
            (0, pair),
            (
                1,
                Pair {
                    difference: 0.14,
                    ..pair
                },
            ),
            (
                2,
                Pair {
                    lower: [0.2, 0.61],
                    difference: -0.07,
                    ..pair
                },
            ),
        ]);
        assert_eq!(pairs.len(), 1);
        assert!((pairs[0].difference - 0.13).abs() < 1e-8);
    }

    #[test]
    fn scale_disagreement_must_transfer_to_other_printed_rows() {
        let fold = Fold {
            line: 0,
            center: 0.5,
            slope: 0.0,
            half_width: 0.0,
        };
        let pairs = |bias: f64| {
            (0..7)
                .flat_map(|i| {
                    let distance = 0.025 + f64::from(i) * 0.012;
                    (0..4).map(move |j| Pair {
                        upper: [0.20 + j as f64 * 0.12, 0.5 - distance],
                        lower: [0.20 + j as f64 * 0.12, 0.5 + distance],
                        difference: bias + f64::from(j - 2) * 0.004,
                    })
                })
                .collect::<Vec<_>>()
        };
        let correction =
            fit(fold, &pairs(0.13), &[fold]).expect("independent rows support the scale change");
        assert!(correction.review.held_out_after < correction.review.held_out_before);
        let slope = |v: f64| {
            (correction.displacement(v + 0.001) - correction.displacement(v - 0.001)) / 0.002
        };
        let a = slope(0.44).ln_1p();
        let b = slope(0.56).ln_1p();
        assert!((0.13 - (a - b)).abs() < 0.13);
        assert_eq!(correction.displacement(0.5), 0.0);
        assert_eq!(correction.displacement(0.1), 0.0);
        assert!(fit(fold, &pairs(0.0), &[fold]).is_none());
    }
}
