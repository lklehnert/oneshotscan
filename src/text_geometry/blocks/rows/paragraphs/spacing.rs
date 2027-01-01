//! Refine the geometry of a long text run using its repeated baseline spacing.

mod track;

use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use serde::Serialize;

use crate::{
    crease_geometry,
    geometry::{Grid, least_squares},
    print_panel,
};

const ANALYSIS_EDGE: usize = 1440;
const MIN_ROWS: usize = 17;

#[derive(Clone, Copy, Serialize)]
pub(crate) struct Review {
    pub rows: usize,
    pub strips: usize,
    pub spacing_residual_px: f64,
    pub left_margin_gain_px: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub row_bending_rms_px: Option<f64>,
}

struct Run {
    y: Vec<f64>,
    after: Vec<f64>,
    period: f64,
    left: f64,
    right: f64,
    count: usize,
    residual: f64,
    bending: Option<track::Field>,
}

pub(crate) fn refine(grid: &Grid, source: &Mat) -> Result<Option<(Grid, Review)>> {
    let (w, h) = grid.output_size(ANALYSIS_EDGE)?;
    if w.min(h) < 280 {
        return Ok(None);
    }
    let gray = crease_geometry::preview(grid, source, w, h, 0)?;
    let ink_values = ink(&gray, w, h, 3.7, 8.)?;
    let Some(run) = measure(&ink_values, w, h) else {
        return Ok(None);
    };
    let y_offset = |u: f64, v: f64| {
        let y = v * (h - 1) as f64;
        let points = &run.after;
        let i = points
            .partition_point(|&p| p < y)
            .clamp(1, points.len() - 1);
        let y0 = points[i - 1];
        let y1 = points[i];
        let t = ((y - y0) / (y1 - y0)).clamp(0., 1.);
        // Anchors are baselines. Start fading outside the glyphs, including
        // ascenders of the first row and descenders of the last row.
        let y_weight = window(
            y,
            points[0] - run.period,
            points[points.len() - 1] + 0.45 * run.period,
            0.06 * h as f64,
        );
        let local = window(u, run.left, run.right, 0.064);
        let common = if run.bending.is_some()
            && run.right - run.left > 0.55
            && run.left < 0.36
            && run.right > 0.62
        {
            window(
                u,
                (run.left - 0.18).max(0.055),
                (run.right + 0.18).min(0.945),
                0.065,
            )
        } else {
            local
        };
        let spacing = (1. - t) * (run.y[i - 1] - y0) + t * (run.y[i] - y1);
        let bend = run.bending.as_ref().map_or(0., |f| f.offset(u, i, t));
        0.82 * y_weight * (common * spacing + local * bend) / (h - 1) as f64
    };
    let margin_gray = if run.bending.is_some() {
        let Some(vertical) =
            print_panel::compose_at_least(grid, [53, 65], |u, v| [0., y_offset(u, v)])
        else {
            return Ok(None);
        };
        crease_geometry::preview(&vertical, source, w, h, 0)?
    } else {
        gray
    };
    let margin_ink = ink(&margin_gray, w, h, 3., 10.)?;
    let margin = left_margin(&margin_ink, w, h, &run);
    let Some(candidate) = print_panel::compose_at_least(grid, [53, 65], |u, v| {
        let dx = margin.as_ref().map_or(0., |m| m.at(u, v));
        [dx, y_offset(u + dx, v)]
    }) else {
        return Ok(None);
    };
    Ok(Some((
        candidate,
        Review {
            rows: run.y.len(),
            strips: run.count,
            spacing_residual_px: run.residual,
            left_margin_gain_px: margin.map(|m| m.gain),
            row_bending_rms_px: run.bending.as_ref().map(|field| field.rms),
        },
    )))
}

fn window(t: f64, lo: f64, hi: f64, width: f64) -> f64 {
    let x = (1. - (lo - t).max(t - hi).max(0.) / width).clamp(0., 1.);
    x * x * (3. - 2. * x)
}

fn ink(gray: &[u8], w: usize, h: usize, sigma: f64, minimum: f32) -> Result<Vec<f32>> {
    let input = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut blurred = Mat::default();
    imgproc::gaussian_blur_def(&input, &mut blurred, Size::new(0, 0), sigma)?;
    Ok(blurred
        .data_typed::<u8>()?
        .iter()
        .zip(gray)
        .map(|(&a, &b)| ((f32::from(a) - f32::from(b) - minimum) / 85.).clamp(0., 1.))
        .collect())
}

fn measure(ink: &[f32], w: usize, h: usize) -> Option<Run> {
    let stride = ((w as f64) / 58.).round() as usize;
    let radius = (0.022 * w as f64).round() as usize;
    let radius = radius.max(13);
    let strips: Vec<_> = (radius + 1..w - radius - 1)
        .step_by(stride.max(11))
        .collect();
    if strips.len() < 13 {
        return None;
    }
    let integral: Vec<Vec<_>> = ink
        .chunks_exact(w)
        .map(|row| {
            let mut sum = 0.;
            std::iter::once(0.)
                .chain(row.iter().map(|&x| {
                    sum += x;
                    sum
                }))
                .collect()
        })
        .collect();
    let responses = |half: usize| {
        strips
            .iter()
            .map(|&col| {
                let mut profile = vec![0.; h];
                for (y, r) in profile.iter_mut().enumerate().take(h - 6).skip(6) {
                    let at = |row: usize| {
                        (integral[row][col + half + 1] - integral[row][col - half])
                            / (2 * half + 1) as f32
                    };
                    let smooth = |row: usize| {
                        0.235 * (at(row - 1) + at(row + 1))
                            + 0.47 * at(row)
                            + 0.03 * (at(row - 2) + at(row + 2))
                    };
                    let rise = smooth(y - 3) + smooth(y - 2) + smooth(y - 1);
                    let fall = smooth(y + 1) + smooth(y + 2) + smooth(y + 3);
                    *r = ((rise - fall) / 3.).max(0.);
                }
                profile
            })
            .collect::<Vec<_>>()
    };
    let wide = responses(radius);
    let narrow = responses((0.62 * radius as f64).round() as usize);
    let supported = [0.31, 0.43, 0.55, 0.67]
        .into_iter()
        .filter_map(|u| {
            let anchor = strips
                .iter()
                .enumerate()
                .min_by_key(|(_, x)| x.abs_diff((u * w as f64) as usize))?
                .0;
            let (rows, period) = seed(&wide[anchor])?;
            assess(&rows, period, &wide, &narrow, &strips, anchor, [w, h])
        })
        .max_by_key(|run| run.count * run.y.len());
    let tracked = track::measure(&wide, &narrow, &strips, w, h);
    let covers_direct = supported
        .as_ref()
        .zip(tracked.as_ref())
        .is_some_and(|(direct, run)| {
            run.bending.is_some()
                && run.left <= direct.left + 0.06
                && run.right >= direct.right - 0.06
                && run.y[0] <= direct.y[0] + 0.35 * direct.period
                && run.y[run.y.len() - 1] >= direct.y[direct.y.len() - 1] - 0.35 * direct.period
        });
    if covers_direct {
        tracked
    } else {
        supported.or(tracked)
    }
}

fn seed(profile: &[f32]) -> Option<(Vec<usize>, f64)> {
    let h = profile.len();
    let lo = h * 12 / 100;
    let hi = h * 82 / 100;
    let mut levels = profile[lo..hi].to_vec();
    let level = levels.len() * 72 / 100;
    let threshold = 0.017_f32.max(*levels.select_nth_unstable_by(level, f32::total_cmp).1);
    let peaks: Vec<_> = (h * 75 / 1000..h * 91 / 100)
        .filter(|&y| {
            profile[y] >= threshold && profile[y] >= profile[y - 1] && profile[y] > profile[y + 1]
        })
        .collect();
    if peaks.len() < MIN_ROWS {
        return None;
    }
    let affinity = |period: usize| {
        peaks
            .iter()
            .map(|&y| {
                let next = y + period;
                let i = peaks.partition_point(|&p| p < next);
                let error = peaks[i.saturating_sub(1)]
                    .abs_diff(next)
                    .min(peaks[i.min(peaks.len() - 1)].abs_diff(next));
                (-0.5 * (error as f64 / 2.5).powi(2)).exp()
            })
            .sum::<f64>()
    };
    let period = ((h as f64 * 0.0108).round() as usize..=(h as f64 * 0.024).round() as usize)
        .max_by(|&a, &b| affinity(a).total_cmp(&affinity(b)))? as f64;
    let mut score = vec![0.; peaks.len()];
    let mut parent = vec![None; peaks.len()];
    for (i, &peak) in peaks.iter().enumerate() {
        let prior = &peaks[..i];
        let value = |j: usize| {
            let gap = (peak - prior[j]) as f64 / period;
            (0.62..=1.43)
                .contains(&gap)
                .then(|| score[j] - 3.4 * gap.ln().abs())
        };
        let begin = prior.partition_point(|&y| ((peak - y) as f64) > 1.43 * period);
        if let Some((j, previous)) = (begin..i)
            .filter_map(|j| Some((j, value(j)?)))
            .max_by(|a, b| f64::total_cmp(&a.1, &b.1))
            && previous > 0.8
        {
            parent[i] = Some(j);
            score[i] = previous;
        }
        score[i] += 1. + (f64::from(profile[peak]) / 0.067).min(1.);
    }
    let best = (0..peaks.len()).max_by(|&a, &b| score[a].total_cmp(&score[b]))?;
    let mut rows: Vec<_> = std::iter::successors(Some(best), |&i| parent[i])
        .map(|i| peaks[i])
        .collect();
    rows.reverse();
    let span = (*rows.last()? - *rows.first()?) as f64;
    (rows.len() >= MIN_ROWS && span >= 0.24 * h as f64).then_some((rows, period))
}

fn assess(
    rows: &[usize],
    period: f64,
    wide: &[Vec<f32>],
    narrow: &[Vec<f32>],
    strips: &[usize],
    anchor: usize,
    [w, h]: [usize; 2],
) -> Option<Run> {
    let radius = (0.27 * period).round().max(3.) as usize;
    let observe = |a: &[f32], b: &[f32], row: usize| {
        let lo = row.checked_sub(radius)?;
        let hi = (row + radius).min(h - 1);
        let at = |p: &[f32], threshold: f32| {
            let i = (lo..=hi).max_by(|&i, &j| p[i].total_cmp(&p[j]))?;
            (i > lo && i < hi && p[i] > threshold).then_some(i)
        };
        let i = at(a, 0.023)?;
        let j = at(b, 0.025)?;
        (i.abs_diff(j) <= 2).then_some((i + j) as f64 * 0.5)
    };
    let found: Vec<Vec<_>> = wide
        .iter()
        .zip(narrow)
        .map(|(a, b)| rows.iter().map(|&y| observe(a, b, y)).collect())
        .collect();
    let reliable: Vec<_> = found
        .iter()
        .enumerate()
        .filter_map(|(i, row)| {
            (row.iter().flatten().count() as f64 >= 0.69 * rows.len() as f64).then_some(i)
        })
        .collect();
    let group = reliable
        .chunk_by(|a, b| b - a <= 3)
        .find(|group| group.contains(&anchor))?;
    let &[first, .., last] = group else {
        return None;
    };
    if group.len() < 13 || ((strips[last] - strips[first]) as f64) < 0.43 * w as f64 {
        return None;
    }
    let measured: Vec<_> = (0..rows.len())
        .map(|r| {
            let mut samples: Vec<_> = group.iter().filter_map(|&g| found[g][r]).collect();
            if (samples.len() as f64) < 0.45 * group.len() as f64 {
                return None;
            }
            let center = median(&mut samples);
            samples.iter_mut().for_each(|p| *p = (*p - center).abs());
            Some((center, median(&mut samples)))
        })
        .collect::<Option<_>>()?;
    let mut deviations: Vec<_> = measured.iter().map(|row| row.1).collect();
    deviations.sort_by(f64::total_cmp);
    if deviations[deviations.len() * 9 / 10] > 0.103 * period {
        return None;
    }
    let y: Vec<_> = measured.iter().map(|row| row.0).collect();
    let mean_pitch_error = y
        .windows(2)
        .map(|p| ((p[1] - p[0]) / period - 1.).abs())
        .sum::<f64>()
        / (y.len() - 1) as f64;
    if mean_pitch_error > 0.17 {
        return None;
    }
    let fits: Vec<_> = (0..2)
        .map(|part| {
            let (rows, target): (Vec<_>, Vec<_>) = y
                .iter()
                .enumerate()
                .skip(part)
                .step_by(2)
                .map(|(i, &y)| ([1., i as f64], y))
                .unzip();
            least_squares(&rows, &target).map(|val| val.0)
        })
        .collect::<Option<_>>()?;
    if (fits[0][1] / fits[1][1] - 1.).abs() > 0.075 {
        return None;
    }
    let expected = |i: usize, part: usize| fits[part][0] + i as f64 * fits[part][1];
    let cross = rms(
        y.iter()
            .enumerate()
            .map(|(i, &y)| y - expected(i, 1 - i % 2)),
        y.len(),
    );
    if !(0.085 * period..=0.45 * period).contains(&cross) {
        return None;
    }
    let after: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let target = 0.5 * (expected(i, 0) + expected(i, 1));
            y + 0.73 * (target - y)
        })
        .collect();
    if y.iter().enumerate().any(|(i, &y)| {
        (expected(i, 0) - expected(i, 1)).abs() > 0.20 * period
            || (after[i] - y).abs() > 0.45 * period
    }) {
        return None;
    }
    Some(Run {
        y,
        after,
        period,
        left: strips[first] as f64 / (w - 1) as f64,
        right: strips[last] as f64 / (w - 1) as f64,
        count: group.len(),
        residual: cross,
        bending: None,
    })
}

struct Margin {
    coefficients: [f64; 5],
    rows: [f64; 2],
    pitch: f64,
    print_extent: [f64; 2],
    sides: [f64; 2],
    scale: f64,
    gain: f64,
}

impl Margin {
    fn at(&self, u: f64, v: f64) -> f64 {
        let [top, bottom] = self.rows;
        // Follow the local margin slope over the first row. Further away,
        // hold the shift constant until clear of the printed area. Fading
        // inside a row would shear its letters even on a level baseline.
        let t = (v.clamp(top - self.pitch, bottom) - 0.5 * (top + bottom)) / (bottom - top);
        let delta = poly(self.coefficients, t);
        let left = ((u - 0.025) / (self.sides[0] - 0.025).max(0.03)).clamp(0., 1.);
        let right = ((0.975 - u) / (0.975 - self.sides[1]).max(0.03)).clamp(0., 1.);
        let edge = left * right;
        let [first, last] = self.print_extent;
        let fade = window(v, first, last, 0.06_f64.min(first).min(1. - last));
        0.78 * delta / self.scale * edge * edge * (3. - 2. * edge) * fade
    }
}

fn left_margin(ink: &[f32], w: usize, h: usize, run: &Run) -> Option<Margin> {
    let hits: Vec<_> = run
        .y
        .iter()
        .zip(&run.after)
        .filter_map(|(&y, &after)| {
            let y = if run.bending.is_some() {
                y + 0.82 * (after - y)
            } else {
                y
            };
            let lo = (y - 0.62 * run.period).floor() as usize;
            let hi = (y + 0.035 * run.period).floor() as usize;
            if hi >= h || hi <= lo {
                return None;
            }
            let mut sum = vec![0.; w + 1];
            for row in ink.chunks_exact(w).skip(lo).take(hi - lo + 1) {
                let mut s = 0.;
                for (i, &v) in row.iter().enumerate() {
                    s += v;
                    sum[i + 1] += s;
                }
            }
            let avg = |center: usize, length: usize| {
                (sum[center + length / 2] - sum[center - length / 2])
                    / (length * (hi - lo + 1)) as f32
            };
            let x = (w * 54 / 1000..w * 43 / 100)
                .find(|&x| avg(x, 10) > 0.035 && avg(x + 5, 20) > 0.043)?;
            Some((after, x as f64))
        })
        .collect();
    if hits.len() < 18 {
        return None;
    }
    let center = median(&mut hits.iter().map(|row| row.1).collect::<Vec<_>>());
    let hits: Vec<_> = hits
        .into_iter()
        .filter(|row| (row.1 - center).abs() < 0.045 * w as f64)
        .collect();
    if hits.len() < 18 || (hits.len() as f64) < 0.82 * run.y.len() as f64 {
        return None;
    }
    let top = hits.first()?.0;
    let bottom = hits.last()?.0;
    if bottom - top < 0.29 * h as f64 {
        return None;
    }
    let chart = |y| (y - 0.5 * (top + bottom)) / (bottom - top);
    let basis = |y| {
        let t: f64 = chart(y);
        [1., t, t * t, t * t * t, t * t * t * t]
    };
    let fit = |parity: Option<usize>| {
        let selected: Vec<_> = hits
            .iter()
            .enumerate()
            .filter(|(i, _)| parity.is_none_or(|p| i % 2 == p))
            .map(|(_, &(y, x))| (y, x))
            .collect();
        let rows: Vec<_> = selected.iter().map(|&(y, _)| basis(y)).collect();
        let values: Vec<_> = selected.iter().map(|&(_, x)| x - center).collect();
        let mut coeff = least_squares(&rows, &values)?.0;
        for _ in 0..3 {
            let (rows, values): (Vec<_>, Vec<_>) = rows
                .iter()
                .zip(&values)
                .map(|(row, &value)| {
                    let residual = (dot(*row, coeff) - value).abs();
                    let weight = (2.2 / residual.max(2.2)).sqrt();
                    (row.map(|x| x * weight), value * weight)
                })
                .unzip();
            coeff = least_squares(&rows, &values)?.0;
        }
        Some(coeff)
    };
    let [a, b] = [fit(Some(0))?, fit(Some(1))?];
    let mut gain = f64::INFINITY;
    for (part, coef) in [a, b].into_iter().enumerate() {
        let fixed = median(
            &mut hits
                .iter()
                .skip(part)
                .step_by(2)
                .map(|row| row.1)
                .collect::<Vec<_>>(),
        );
        let (mut original, mut new): (Vec<_>, Vec<_>) = hits
            .iter()
            .skip(1 - part)
            .step_by(2)
            .map(|&(y, x)| ((x - fixed).abs(), (x - center - poly(coef, chart(y))).abs()))
            .unzip();
        gain = gain.min(median(&mut original) - median(&mut new));
    }
    if gain < 1.2
        || hits
            .iter()
            .any(|&(y, _)| (poly(a, chart(y)) - poly(b, chart(y))).abs() > 0.008 * w as f64)
    {
        return None;
    }
    let coefficients = fit(None)?;
    if hits
        .iter()
        .any(|&(y, _)| poly(coefficients, chart(y)).abs() > 0.042 * w as f64)
    {
        return None;
    }
    let rows = [top, bottom].map(|row| row / (h - 1) as f64);
    let sides = [
        (center / w as f64 - 0.046).max(0.),
        (center / w as f64 + 0.69).min(1.),
    ];
    let pitch = run.period / (h - 1) as f64;
    let substantial = |row: &[f32]| row.iter().sum::<f32>() > 0.02 * w as f32;
    let first = ink.chunks_exact(w).position(substantial)? as f64 / (h - 1) as f64;
    let last = ink.chunks_exact(w).rposition(substantial)? as f64 / (h - 1) as f64;
    let print_extent = [
        (rows[0] - pitch).min(first - 0.007).max(0.035),
        (rows[1] + 0.5 * pitch).max(last + 0.007).min(0.965),
    ];
    Some(Margin {
        pitch,
        print_extent,
        coefficients,
        rows,
        sides,
        scale: w as f64,
        gain,
    })
}

fn dot(a: [f64; 5], b: [f64; 5]) -> f64 {
    a.into_iter().zip(b).map(|(a, b)| a * b).sum()
}

fn poly(coeff: [f64; 5], t: f64) -> f64 {
    coeff.into_iter().rev().fold(0., |value, c| value * t + c)
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    0.5 * (values[values.len() / 2] + values[(values.len() - 1) / 2])
}

fn rms(values: impl Iterator<Item = f64>, n: usize) -> f64 {
    (values.map(|x| x * x).sum::<f64>() / n as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::unit_position;
    use opencv::core::Vec3f;

    #[test]
    fn margin_tapers_outside_the_printed_rows() {
        let margin = Margin {
            coefficients: [16., 3., 0., 0., 0.],
            rows: [0.2, 0.8],
            pitch: 0.022,
            print_extent: [0.11, 0.91],
            sides: [0.12, 0.86],
            scale: 1000.,
            gain: 8.,
        };
        let shift = |v| margin.at(0.5, v);
        assert_eq!(shift(0.), 0.);
        assert_eq!(shift(1.), 0.);
        assert!(shift(0.2) > 0.01);
        assert!((shift(0.2) - shift(0.185)).abs() < 0.0001);
        assert_eq!(shift(0.82), shift(0.89));
    }

    #[test]
    fn corrects_repeated_line_spacing_without_moving_the_outline() -> Result<()> {
        check_paragraph(0.)
    }

    #[test]
    fn corrects_bending_jointly_across_a_paragraph() -> Result<()> {
        check_paragraph(8.)
    }

    fn check_paragraph(bend: f64) -> Result<()> {
        let (w, h) = (900, 1200);
        let mut pixels = vec![Vec3f::from([0.94; 3]); w * h];
        let reference: Vec<_> = (0..35).map(|row| 175. + 25. * f64::from(row)).collect();
        let displacement = |row: usize, u: f64| {
            9.0 * (row as f64 * 0.36).sin() + bend * ((u - 0.10) * std::f64::consts::TAU).sin()
        };
        for (row, &y) in reference.iter().enumerate() {
            let left = 138 + (3.8 * (row as f64 * 0.24).sin()).round() as isize;
            let mut x = left as usize;
            let mut letter = 0;
            while x + 12 < w - 108 {
                let width = 5 + (letter + row * 3) % 6;
                let glyph_height = 11 + (letter * 3 + row) % 6;
                for column in x..x + width {
                    let at = (y + displacement(row, unit_position(column, w))).round() as usize;
                    for glyph_row in at - glyph_height..at {
                        pixels[glyph_row * w + column] = Vec3f::from([0.11; 3]);
                    }
                }
                x += width + 3 + usize::from(letter % 6 == 5) * 6;
                letter += 1;
            }
        }
        let source = Mat::new_rows_cols_with_data(h as i32, w as i32, &pixels)?.try_clone()?;
        let (cols, rows) = (31, 45);
        let grid = Grid {
            width: cols,
            height: rows,
            points: (0..rows)
                .flat_map(|y| {
                    (0..cols).map(move |x| {
                        [
                            unit_position(x, cols) * (w - 1) as f64,
                            unit_position(y, rows) * (h - 1) as f64,
                        ]
                    })
                })
                .collect(),
        };
        let Some((updated, review)) = refine(&grid, &source)? else {
            panic!("a long, independently supported run should be corrected");
        };
        assert!(review.rows >= 28);
        let probes = [0.24, 0.39, 0.58, 0.73];
        let error = |grid: &Grid| {
            rms(
                reference.iter().enumerate().flat_map(|(i, &y)| {
                    probes.into_iter().map(move |u| {
                        grid.sample(u, y / (h - 1) as f64)[1] - y - displacement(i, u)
                    })
                }),
                reference.len() * probes.len(),
            )
        };
        if bend > 0. {
            assert!(review.row_bending_rms_px.is_some());
        }
        assert!(
            error(&updated) < 0.8 * error(&grid),
            "{} -> {}",
            error(&grid),
            error(&updated)
        );
        for n in 0..=80 {
            let t = n as f64 / 80.;
            for [u, v] in [[0., t], [1., t], [t, 0.], [t, 1.]] {
                let a = grid.sample(u, v);
                let b = updated.sample(u, v);
                assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-8);
            }
        }
        Ok(())
    }
}
