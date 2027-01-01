//! Recover narrow, shared kinks that a smooth document mesh leaves behind.

mod baselines;
mod edge_text;
mod glyph_scale;
mod headings;
mod panels;
pub(crate) use panels::Perspective;
pub(crate) mod polylines;
pub(crate) use panels::refine as unfold_panels;
mod projective;
mod stems;
pub(crate) use stems::tilt;
mod strokes;
mod text;
mod width;

use crate::{
    geometry::Grid,
    print_panel,
    raster::Bilinear,
    text_geometry::{cubic_fit, poly},
};
use opencv::{
    core::{self, Mat, Vec3f},
    imgproc,
    prelude::*,
};

const EDGE: usize = 1200;
const BANDS: usize = 181;

pub fn refine(
    grid: &Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> anyhow::Result<Option<Grid>> {
    let edge = width.max(height) as f64;
    let w = (width as f64 * EDGE as f64 / edge).round() as usize;
    let h = (height as f64 * EDGE as f64 / edge).round() as usize;
    if w.min(h) < 240 {
        return Ok(None);
    }

    let preview = |grid: &Grid, w, h, start| preview(grid, source, w, h, start);
    let gray = preview(grid, w, h, 0)?;
    let input = Mat::new_rows_cols_with_data(h as i32, w as i32, &gray)?;
    let mut blurred = Mat::default();
    opencv::imgproc::gaussian_blur_def(&input, &mut blurred, core::Size::default(), 0.8)?;
    let gray = blurred.data_typed::<u8>()?;
    let y = detect(w, h, |x, y| gray[y * w + x]);
    let x = detect(h, w, |y, x| gray[y * w + x]);
    if x.is_none() && y.is_none() {
        return Ok(None);
    }

    let warp = |u, v| {
        [
            x.as_ref().map_or(0.0, |f| f.offset(v, u)),
            y.as_ref().map_or(0.0, |f| f.offset(u, v)),
        ]
    };
    let sample = |u, v| {
        let [du, dv] = warp(u, v);
        Bilinear::at([(u + du) * (w - 1) as f64, (v + dv) * (h - 1) as f64], w, h)
            .sample(|i| f64::from(gray[i]))
    };
    let residual = y.as_ref().map(|fold| {
        text::measure(w, h, fold, |x, y| {
            sample(x as f64 / (w - 1) as f64, y as f64 / (h - 1) as f64)
        })
    });
    let repeated = |u, v| {
        y.as_ref()
            .zip(residual.as_ref())
            .map_or(0.0, |(fold, field)| field.offset(u, v, fold))
    };
    let Some(mut refined) = print_panel::compose(grid, |u, v| {
        let dv = repeated(u, v);
        let [x, y] = warp(u, v + dv);
        [x, y + dv]
    }) else {
        return Ok(None);
    };
    if let Some(fold) = &y {
        let headings = headings::measure(w, h, fold, &preview(&refined, w, h, 0)?)?;
        if !headings.is_empty() {
            apply_local_warp(&mut refined, |u, v| {
                [0.0, headings.iter().map(|guide| guide.offset(u, v)).sum()]
            });
        }
        let w = (w as f64 * 1600.0 / EDGE as f64).round() as usize;
        let h = (h as f64 * 1600.0 / EDGE as f64).round() as usize;
        let widths = width::measure(w, h, fold, &preview(&refined, w, h, 0)?)?;
        if !widths.is_empty() {
            apply_local_warp(&mut refined, |u, v| {
                [widths.iter().map(|guide| guide.offset(u, v)).sum(), 0.0]
            });
        }
        let baselines = baselines::measure(w, h, fold, &preview(&refined, w, h, 0)?)?;
        if !baselines.is_empty() {
            apply_local_warp(&mut refined, |u, v| [0.0, baselines.offset(u, v, fold)]);
        }
        let start = h.saturating_sub(edge_text::PREVIEW_ROWS);
        let lines = edge_text::measure(w, h, fold, &preview(&refined, w, h, start)?)?;
        if !lines.is_empty() {
            apply_local_warp(&mut refined, |u, v| {
                [0.0, lines.iter().map(|line| line.offset(u, v)).sum()]
            });
        }
        let strokes = strokes::measure(w, h, fold, &preview(&refined, w, h, 0)?)?;
        if !strokes.is_empty() {
            apply_local_warp(&mut refined, |u, v| [strokes.offset(u, v, fold), 0.0]);
            let lines = edge_text::measure_body(w, h, fold, &preview(&refined, w, h, 0)?, |v| {
                let center = fold.shape(v).0;
                [-0.048, -0.024, 0.024, 0.048]
                    .into_iter()
                    .any(|d| strokes.offset(center + d, v, fold).abs() > 0.0007)
            })?;
            if !lines.is_empty() {
                apply_local_warp(&mut refined, |u, v| {
                    [0.0, lines.iter().map(|line| line.offset(u, v)).sum()]
                });
            }
            let pw = (width as f64 * stems::PREVIEW_EDGE / edge).round() as usize;
            let ph = (height as f64 * stems::PREVIEW_EDGE / edge).round() as usize;
            let upright = stems::measure(pw, ph, fold, &preview(&refined, pw, ph, 0)?, |v| {
                let x = fold.shape(v).0;
                [-0.048, 0.048]
                    .into_iter()
                    .any(|d| strokes.offset(x + d, v, fold).abs() > 0.0007)
            })?;
            if !upright.is_empty() {
                apply_local_warp(&mut refined, |u, v| {
                    upright.iter().fold([0.0; 2], |[x, y], guide| {
                        let [a, b] = guide.offset(u, v);
                        [x + a, y + b]
                    })
                });
            }
        }
    }
    Ok(Some(refined))
}

pub(crate) fn preview(
    grid: &Grid,
    source: &Mat,
    w: usize,
    h: usize,
    start: usize,
) -> anyhow::Result<Vec<u8>> {
    let (sw, sh) = (source.cols() as usize, source.rows() as usize);
    let rgb = source.data_typed::<Vec3f>()?;
    let mut gray = Vec::with_capacity(w * (h - start));
    for y in start..h {
        for x in 0..w {
            let pt = grid.sample(x as f64 / (w - 1) as f64, y as f64 / (h - 1) as f64);
            let taps = Bilinear::at(pt, sw, sh);
            let luma = taps.sample(|i| {
                let [r, g, b] = rgb[i].0;
                f64::from(0.2126 * r + 0.7152 * g + 0.0722 * b)
            });
            // Lift shadow contrast so faint rules can still contribute.
            gray.push((255.0 * luma.max(0.0).sqrt()).round() as u8);
        }
    }
    Ok(gray)
}

pub(crate) fn apply_local_warp(grid: &mut Grid, field: impl Fn(f64, f64) -> [f64; 2]) -> bool {
    let mut candidate = grid.clone();
    for y in 1..grid.height - 1 {
        for x in 1..grid.width - 1 {
            let u = (x as f64) / (grid.width - 1) as f64;
            let v = (y as f64) / (grid.height - 1) as f64;
            let [du, dv] = field(u, v);
            if du != 0.0 || dv != 0.0 {
                candidate.points[y * grid.width + x] = grid.sample(u + du, v + dv);
            }
        }
    }

    if candidate.points != grid.points && candidate.validate().is_ok() {
        *grid = candidate;
        true
    } else {
        false
    }
}

fn components(w: usize, h: usize, pixels: &[u8]) -> anyhow::Result<(Mat, Mat)> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, pixels)?;
    let mut ink = Mat::default();
    let window = (h / 50).max(15) as i32 | 1;
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        window,
        7.0,
    )?;
    let (mut labels, mut stats, mut centers) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centers)?;
    Ok((labels, stats))
}

#[derive(Clone, Copy, Debug)]
struct Kink {
    center: f64,
    radius: f64,
    row: f64,
    amplitude: f64,
    score: f64,
}

struct Fold {
    guides: Vec<Kink>,
}

impl Fold {
    fn shape(&self, y: f64) -> (f64, f64, f64, f64) {
        let i = self.guides.partition_point(|guide| guide.row < y);
        let i = i.clamp(1, self.guides.len() - 1);
        let (a, b) = (self.guides[i - 1], self.guides[i]);
        let t = ((y - a.row) / (b.row - a.row)).clamp(0.0, 1.0);
        let blend = |l, r| (1.0 - t) * l + t * r;
        (
            blend(a.center, b.center),
            blend(a.radius, b.radius),
            blend(a.amplitude, b.amplitude),
            (a.row - y).max(y - b.row).max(0.0),
        )
    }

    fn offset(&self, x: f64, y: f64) -> f64 {
        let (center, radius, amplitude, outside) = self.shape(y);
        let taper = (y.min(1.0 - y) / 0.045).clamp(0.0, 1.0);
        hat((x - center) / radius) * amplitude * (-0.5 * (outside / 0.12).powi(2)).exp() * taper
    }

    fn add(&mut self, guide: Kink) {
        let i = self
            .guides
            .partition_point(|current| current.row < guide.row);
        if (i == 0 || guide.row - self.guides[i - 1].row >= 0.06)
            && (i == self.guides.len() || self.guides[i].row - guide.row >= 0.06)
        {
            self.guides.insert(i, guide);
        }
    }
}

fn hat(x: f64) -> f64 {
    (1.0 - x.abs()).max(0.0)
}

fn detect(along: usize, across: usize, at: impl Fn(usize, usize) -> u8) -> Option<Fold> {
    let mut kinks = Vec::new();
    // Opposite step polarities and a thin dark ridge cover panel borders and rules.
    for mode in [-1, 0, 1] {
        let peaks: Vec<Vec<(usize, i32)>> = (0..BANDS)
            .map(|i| {
                let x = band_column(i, along);
                let response = |y| edge_response(&at, x, y, mode);
                let pad = (across / 25).max(5);
                let values: Vec<_> = (pad - 1..=across - pad).map(response).collect();
                values
                    .windows(3)
                    .enumerate()
                    .filter_map(|(j, v)| {
                        (v[1] >= 60 && v[1] > v[0] && v[1] >= v[2]).then_some((j + pad, v[1]))
                    })
                    .collect()
            })
            .collect();

        let mut seeds: Vec<_> = peaks
            .iter()
            .enumerate()
            .flat_map(|(i, column)| {
                column
                    .iter()
                    .enumerate()
                    .map(move |(j, &(_, strength))| (strength, i, j))
            })
            .collect();
        seeds.sort_unstable_by(|a, b| b.cmp(a));
        let mut used: Vec<_> = peaks.iter().map(|p| vec![false; p.len()]).collect();
        for (_, i, j) in seeds {
            if used[i][j] {
                continue;
            }
            let mut track = [None; BANDS];
            track[i] = Some(j);
            for dir in [-1, 1] {
                let mut last = i;
                let mut y = peaks[i][j].0;
                let mut q = i as isize + dir;
                while (0..BANDS as isize).contains(&q) {
                    let band = q as usize;
                    let gap = band.abs_diff(last);
                    if gap > 3 {
                        break;
                    }
                    let radius = 2 * gap + 1;
                    let column = &peaks[band];
                    let start = column.partition_point(|p| p.0 < y.saturating_sub(radius));
                    if let Some((j, &(next, _))) = column
                        .iter()
                        .enumerate()
                        .skip(start)
                        .take_while(|(_, p)| p.0 <= y + radius)
                        .filter(|(j, _)| !used[band][*j])
                        .min_by_key(|(_, (next, strength))| {
                            35 * next.abs_diff(y) as i32 - strength.min(&300) / 5
                        })
                    {
                        track[band] = Some(j);
                        last = band;
                        y = next;
                    }
                    q += dir;
                }
            }
            if track.iter().flatten().count() < 36 {
                continue;
            }
            let points: Vec<_> = track
                .iter()
                .enumerate()
                .filter_map(|(i, &j)| {
                    let j = j?;
                    used[i][j] = true;
                    Some((i, peaks[i][j].0 as f64))
                })
                .collect();
            if let Some(kink) = fit(&points, across) {
                kinks.push(kink);
            }
        }
    }

    let mut fold = shared_fold(&kinks)?;
    kinks.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    for kink in kinks {
        let (center, radius, _, _) = fold.shape(kink.row);
        if (kink.center - center).abs() <= 0.008 && (0.62..=1.6).contains(&(kink.radius / radius)) {
            fold.add(kink);
        }
    }

    // Some features crossing a verified fold may already be straight. Use
    // long, independently observed lines to keep the correction off those rows.
    let mut straight = Vec::new();
    let pad = (across / 25).max(7);
    for mode in [-1, 0, 1] {
        straight.extend((pad..across - pad).filter_map(|row| {
            straight_guide(row, &fold, across, |band, y| {
                edge_response(&at, band_column(band, along), y, mode)
            })
        }));
    }
    straight.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    for guide in straight {
        fold.add(guide);
    }
    Some(fold)
}

fn band_position(i: usize) -> f64 {
    0.03 + 0.94 * i as f64 / (BANDS - 1) as f64
}

fn band_column(i: usize, along: usize) -> usize {
    (band_position(i) * (along - 1) as f64).round() as usize
}

fn edge_response(at: &impl Fn(usize, usize) -> u8, x: usize, y: usize, mode: i32) -> i32 {
    (x - 2..=x + 2)
        .map(|x| {
            let a = i32::from(at(x, y - 3));
            let b = i32::from(at(x, y + 3));
            if mode == 0 {
                a.min(b) - i32::from(at(x, y))
            } else {
                mode * (b - a)
            }
        })
        .sum()
}

fn straight_guide(
    middle: usize,
    fold: &Fold,
    across: usize,
    response: impl Fn(usize, usize) -> i32,
) -> Option<Kink> {
    let row = middle as f64 / (across - 1) as f64;
    let (center, radius, amplitude, _) = fold.shape(row);
    if amplitude.abs() < 0.0018 || fold.guides.iter().any(|g| (g.row - row).abs() < 0.055) {
        return None;
    }

    // Follow step or rule responses in a narrow strip through the crease.
    // The light can make part of an edge faint. Require observations on both
    // wings and near the crease before using a line to limit the correction.
    let probe_radius = radius.max(0.047);
    let mut counts = [0; 3];
    let mut strength = 0;
    let samples: Vec<_> = (0..BANDS)
        .filter_map(|i| {
            let x = (band_position(i) - center) / probe_radius;
            if x.abs() > 2.0 {
                return None;
            }
            let (response, y) = (middle - 3..=middle + 3)
                .map(|y| (response(i, y), y))
                .max_by_key(|&(strength, y)| strength - 2 * middle.abs_diff(y) as i32)?;
            if response < 35 {
                return None;
            }
            let bin = if x < -0.6 {
                0
            } else if x > 0.6 {
                2
            } else {
                1
            };
            counts[bin] += 1;
            strength += response.min(200);
            Some((x, y as f64 - middle as f64))
        })
        .collect();
    if counts[0] < 8 || counts[1] < 5 || counts[2] < 8 || strength < 75 * samples.len() as i32 {
        return None;
    }

    let curve = cubic_fit(samples.iter().copied())?;
    let error = samples
        .iter()
        .map(|&(x, y)| (y - poly(curve, x)).powi(2))
        .sum::<f64>()
        / samples.len() as f64;
    let bend = curve[2].abs() * 4.0 + curve[3].abs() * 8.0;
    let row = (middle as f64 + curve[0]) / (across - 1) as f64;
    (error < 1.65 && bend < 3.0 && curve[1].abs() < 3.0).then_some(Kink {
        center,
        radius,
        row,
        amplitude: 0.0,
        score: f64::from(strength) / (1.0 + error + bend),
    })
}

fn shared_fold(kinks: &[Kink]) -> Option<Fold> {
    const ALIGNMENT: f64 = 0.008;
    let mut best = None;
    let mut score: f64 = 0.0;
    for a in kinks {
        for b in kinks {
            if b.row - a.row < 0.48
                || (a.center - b.center).abs() > ALIGNMENT
                || a.radius.max(b.radius) > 1.85 * a.radius.min(b.radius)
            {
                continue;
            }
            // Require a third, independent trace between the two guides. Adjacent
            // responses to the same printed edge are not independent observations.
            let corroborating_guide = kinks
                .iter()
                .filter(|c| {
                    if c.row - a.row < 0.08 || b.row - c.row < 0.08 {
                        return false;
                    }
                    let t = (c.row - a.row) / (b.row - a.row);
                    let center = a.center + t * (b.center - a.center);
                    let amplitude = a.amplitude + t * (b.amplitude - a.amplitude);
                    (c.center - center).abs() <= ALIGNMENT
                        && (c.amplitude - amplitude).abs() <= 0.006
                })
                .max_by(|a, b| a.score.total_cmp(&b.score));
            let Some(c) = corroborating_guide else {
                continue;
            };
            // Use the independent interior trace to constrain the warp there,
            // rather than extrapolating the shape from the two outer traces.
            let quality = a.score.min(b.score) + 0.03 * (a.score + b.score + c.score);
            if quality > score {
                score = quality;
                best = Some(Fold {
                    guides: vec![*a, *c, *b],
                });
            }
        }
    }
    best
}

fn fit(points: &[(usize, f64)], across: usize) -> Option<Kink> {
    let mut best = None;
    let mut score: f64 = 0.0;
    let first = points.first()?.0;
    let last = points.last()?.0;
    for radius in [5, 7, 9, 12] {
        let span = 2 * radius;
        for center in (first + span)..=last.saturating_sub(span) {
            let from = points.partition_point(|p| p.0 < center - span);
            let to = points.partition_point(|p| p.0 <= center + span);
            let samples: Vec<_> = points[from..to]
                .iter()
                .map(|&(i, y)| ((i as f64 - center as f64) / radius as f64, y))
                .collect();
            let wing = |x: f64| x.abs() >= 1.0;
            if samples.len() < 7 * radius / 2
                || [-1.0, 1.0].iter().any(|side| {
                    samples.iter().filter(|(x, _)| x * side >= 1.0).count() < radius - 1
                })
            {
                continue;
            }

            // Use the outer wings to fix the undistorted line. The narrow fold
            // must improve prediction even against a smooth cubic on held-out points.
            let mut gain = 0.0;
            let mut amplitudes = [0.0; 2];
            for (parity, amplitude) in amplitudes.iter_mut().enumerate() {
                let train = || samples.iter().copied().skip(parity).step_by(2);
                let (mut n, mut x, mut y, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for (u, v) in train().filter(|(u, _)| wing(*u)) {
                    n += 1.0;
                    x += u;
                    y += v;
                    xx += u * u;
                    xy += u * v;
                }
                let slope = (n * xy - x * y) / (n * xx - x * x);
                let line = |u: f64| y / n + slope * (u - x / n);
                let (sum, weight) = train()
                    .map(|(u, v)| ((v - line(u)) * hat(u), hat(u).powi(2)))
                    .fold((0.0, 0.0), |(a, b), (c, d)| (a + c, b + d));
                *amplitude = sum / weight;
                let smooth = cubic_fit(train())?;
                let (mut folded, mut rounded) = (0.0, 0.0);
                for (u, v) in samples.iter().copied().skip(1 - parity).step_by(2) {
                    folded += (v - line(u) - *amplitude * hat(u)).powi(2);
                    rounded += (v - poly(smooth, u)).powi(2);
                }
                if folded >= 0.62 * rounded || !folded.is_finite() {
                    gain = 0.0;
                    break;
                }
                gain += rounded - folded;
            }
            let amplitude = 0.5 * (amplitudes[0] + amplitudes[1]);
            let s = gain / samples.len() as f64;
            if s > score.max(0.55_f64)
                && (0.004..=0.024).contains(&(amplitude.abs() / across as f64))
                && (amplitudes[0] - amplitudes[1]).abs() <= 0.4 * amplitude.abs()
            {
                score = s;
                best = Some(Kink {
                    center: 0.03 + 0.94 * center as f64 / (BANDS - 1) as f64,
                    radius: 0.94 * radius as f64 / (BANDS - 1) as f64,
                    row: samples.iter().map(|p| p.1).sum::<f64>()
                        / (samples.len() * (across - 1)) as f64,
                    amplitude: amplitude / (across - 1) as f64,
                    score,
                });
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 1000;
    const H: usize = 800;

    fn rules(rows: &[f64], shape: impl Fn(f64) -> f64) -> Vec<u8> {
        let mut pixels = vec![220; W * H];
        for x in 20..W - 20 {
            let u = x as f64 / (W - 1) as f64;
            for row in rows {
                let center = row + shape(u) + 10.0 * (u - 0.5);
                for y in center.round() as usize - 2..=center.round() as usize + 2 {
                    let weight = (1.0 - (y as f64 - center).abs() / 2.5).max(0.0);
                    pixels[y * W + x] = (220.0 - 190.0 * weight).round() as u8;
                }
            }
        }
        pixels
    }

    #[test]
    fn shared_sharp_fold_is_corrected_locally() {
        let image = rules(&[185.0, 385.0, 610.0], |u| 13.0 * hat((u - 0.5) / 0.047));
        let fold =
            detect(W, H, |x, y| image[y * W + x]).expect("three independently supported kinks");
        assert!((fold.offset(0.5, 0.5) * H as f64 - 13.0).abs() < 3.0);
        assert_eq!(fold.offset(0.35, 0.5), 0.0);
        assert_eq!(fold.offset(0.5, 0.0), 0.0);
        assert_eq!(fold.offset(0.5, 1.0), 0.0);
    }

    #[test]
    fn straight_printed_rule_limits_an_independently_verified_fold() {
        let mut image = rules(&[145.0, 400.0, 660.0], |u| 13.0 * hat((u - 0.5) / 0.047));
        let flat = rules(&[285.0], |_| 0.0);
        for (pixel, evidence) in image.iter_mut().zip(flat) {
            *pixel = (*pixel).min(evidence);
        }
        let fold = detect(W, H, |x, y| image[y * W + x]).expect("three folded rules");
        assert!(fold.offset(0.5, 0.356).abs() < 0.002);
        assert!(fold.offset(0.5, 0.5) > 0.01);
    }

    #[test]
    fn smooth_bend_and_insufficient_support_are_not_treated_as_folds() {
        let smooth = rules(&[185.0, 385.0, 610.0], |u| {
            20.0 * (-(u - 0.5).powi(2) / 0.035).exp()
        });
        let insufficient = rules(&[185.0, 610.0], |u| 13.0 * hat((u - 0.5) / 0.047));
        for image in [smooth, insufficient] {
            assert!(detect(W, H, |x, y| image[y * W + x]).is_none());
        }
    }

    #[test]
    fn kink_confined_to_one_printed_panel_does_not_move_the_page() {
        let image = rules(&[270.0, 360.0, 450.0], |u| 13.0 * hat((u - 0.5) / 0.047));
        assert!(detect(W, H, |x, y| image[y * W + x]).is_none());
    }

    #[test]
    fn transposed_fold_refines_the_mesh_without_moving_its_boundary() -> anyhow::Result<()> {
        let image = rules(&[185.0, 385.0, 610.0], |u| 13.0 * hat((u - 0.5) / 0.047));
        let pixels: Vec<_> = (0..W)
            .flat_map(|x| (0..H).map(move |y| y * W + x))
            .map(|i| Vec3f::all((f32::from(image[i]) / 255.0).powi(2)))
            .collect();
        let source = Mat::new_rows_cols_with_data(W as i32, H as i32, &pixels)?.clone_pointee();
        let grid = Grid {
            width: 31,
            height: 31,
            points: (0..31)
                .flat_map(|y| {
                    (0..31).map(move |x| {
                        [
                            x as f64 * (H - 1) as f64 / 30.0,
                            y as f64 * (W - 1) as f64 / 30.0,
                        ]
                    })
                })
                .collect(),
        };
        let refined = refine(&grid, &source, H, W)?.expect("transposed crease should be detected");
        assert!(refined.validate()? > 0.0);
        let before = grid.sample(0.5, 0.5);
        let after = refined.sample(0.5, 0.5);
        assert!((after[0] - before[0] - 13.0).abs() < 3.0);
        assert!((after[1] - before[1]).abs() < 1e-8);
        for t in [0.1, 0.5, 0.9] {
            for (u, v) in [(0.0, t), (1.0, t), (t, 0.0), (t, 1.0)] {
                let a = grid.sample(u, v);
                let b = refined.sample(u, v);
                assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 1e-8);
            }
        }
        Ok(())
    }

    #[test]
    fn interior_guide_constrains_local_fold_amplitude() {
        let guide = |row, amplitude| Kink {
            center: 0.5,
            radius: 0.04,
            row,
            amplitude,
            score: 3.0,
        };
        let fold = shared_fold(&[guide(0.16, 0.012), guide(0.5, 0.007), guide(0.84, 0.012)])
            .expect("variable amplitude supported by three guides");
        assert!((fold.offset(0.5, 0.5) - 0.007).abs() < 1e-8);
        assert!((fold.offset(0.5, 0.33) - 0.0095).abs() < 1e-8);
    }

    #[test]
    fn mismatched_centers_do_not_establish_a_shared_crease() {
        let guide = |row, center| Kink {
            center,
            radius: 0.04,
            row,
            amplitude: 0.012,
            score: 3.0,
        };
        let outer = [guide(0.16, 0.5), guide(0.84, 0.504)];
        assert!(shared_fold(&[outer[0], guide(0.5, 0.492), outer[1]]).is_none());
        assert!(shared_fold(&[outer[0], guide(0.5, 0.505), outer[1]]).is_some());
    }
}
