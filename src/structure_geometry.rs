//! Long printed rules and panel edges can constrain the warp when text cannot.

use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

use crate::{
    geometry::Grid,
    print_panel::{self, Observation, Panel},
    raster::unit_position,
    rule_geometry,
    text_geometry::{cubic_fit, poly},
};

const BANDS: usize = 48;

#[derive(Clone, Copy)]
struct Peak {
    at: usize,
    strength: f64,
}

type Track = [Option<Peak>; BANDS];

/// A corroborated pair of opposite-polarity edges spanning a printed strip.
struct Guide {
    start: f64,
    end: f64,
    center: f64,
    half_width: f64,
    curve: [f64; 4],
}

pub fn refine(
    grid: &Grid,
    preview: &[u8],
    chroma: &[u8],
    w: usize,
    h: usize,
    supplemental_y: impl Fn(f64, f64) -> f64,
) -> Result<Option<(Grid, bool)>> {
    let blur = |pixels: &[u8]| -> Result<Mat> {
        let image = Mat::new_rows_cols_with_data(h as i32, w as i32, pixels)?;
        let mut filtered = Mat::default();
        imgproc::gaussian_blur_def(
            &image,
            &mut filtered,
            Size::default(),
            0.0025 * w.min(h) as f64,
        )?;
        Ok(filtered)
    };

    let gray = blur(preview)?;
    let color = blur(chroma)?;
    let gray = gray.data_typed::<u8>()?;
    let color = color.data_typed::<u8>()?;
    let analyze = |along, across, index: fn(usize, usize, usize) -> usize| {
        let mut best = None;
        let rule = guide(along, across, |q, p| gray[index(q, p, w)], &mut best, true);
        for invert in [false, true] {
            guide(
                along,
                across,
                |q, p| {
                    let value = color[index(q, p, w)];
                    if invert { 255 - value } else { value }
                },
                &mut best,
                false,
            );
        }

        (rule, best.map(|(panel, _)| panel))
    };

    let (rule_x, panel_x) = analyze(h, w, |row, col, w| row * w + col);
    let (rule_y, panel_y) = analyze(w, h, |col, row, w| row * w + col);
    if panel_x.is_some() || panel_y.is_some() {
        let displacement = |panel: &Option<Panel>, rule: &Option<Guide>, q, p| {
            panel.as_ref().map_or_else(
                || rule.as_ref().map_or(0.0, |rule| rule.displacement(q, p)),
                |panel| panel.displacement(q, p),
            )
        };
        let candidate = print_panel::compose(grid, |u, v| {
            [
                displacement(&panel_x, &rule_x, v, u),
                displacement(&panel_y, &rule_y, u, v) + supplemental_y(u, v),
            ]
        });
        if let Some(candidate) = candidate {
            return Ok(Some((candidate, true)));
        }
    }

    if let Some(rules) = rule_geometry::detect(preview, w, h)? {
        let candidate = print_panel::compose(grid, |u, v| {
            [
                rule_x
                    .as_ref()
                    .map_or(0.0, |guide| guide.displacement(v, u)),
                rules.displacement(
                    u,
                    v,
                    rule_y
                        .as_ref()
                        .map_or(0.0, |guide| guide.displacement(u, v)),
                ),
            ]
        });
        if let Some(candidate) = candidate {
            return Ok(Some((candidate, false)));
        }
    }

    Ok(compose(grid, rule_x.as_ref(), rule_y.as_ref()).map(|grid| (grid, false)))
}

fn guide(
    along: usize,
    across: usize,
    at: impl Fn(usize, usize) -> u8,
    panel: &mut Option<(Panel, f64)>,
    rules: bool,
) -> Option<Guide> {
    let spacing = (across / 215).max(2);
    let margin = (across / 110).max(7).max(spacing);
    let half_band = (along / 180).max(3);
    let radius = (across * 12 / 1000).max(5);
    let centers: [usize; BANDS] = std::array::from_fn(|i| {
        ((0.025 + 0.95 * unit_position(i, BANDS)) * (along - 1) as f64).round() as usize
    });

    let mut negative = Vec::with_capacity(BANDS);
    let mut positive = Vec::with_capacity(BANDS);
    for &center in &centers {
        let start = center.saturating_sub(half_band);
        let end = (center + half_band + 1).min(along);
        let mut response = vec![0.0; across];
        for (p, value) in response
            .iter_mut()
            .enumerate()
            .skip(margin)
            .take(across - 2 * margin)
        {
            let sum: f64 = (start..end)
                .map(|q| f64::from(at(q, p + spacing)) - f64::from(at(q, p - spacing)))
                .sum();
            *value = sum / (end - start) as f64;
        }

        negative.push(find_peaks(&response, -1.0));
        positive.push(find_peaks(&response, 1.0));
    }

    let left = trace(&negative, radius);
    let right = trace(&positive, radius);
    let mut best = None;
    let mut best_score = 0.0;
    for a in &left {
        for b in &right {
            let points: Vec<_> = a
                .iter()
                .zip(b)
                .zip(centers)
                .filter_map(|((&left, &right), pos)| Some((pos as f64, left?, right?)))
                .collect();
            if points.len() >= 32 {
                let spacing = (centers[BANDS - 1] - centers[0]) as f64 / (BANDS - 1) as f64;
                let observations: Vec<_> = points
                    .iter()
                    .filter(|(_, l, r)| r.at > l.at)
                    .map(|&(q, l, r)| Observation {
                        along: q,
                        edges: [l.at as f64, r.at as f64],
                        strength: l.strength.min(r.strength),
                        solid: is_dark_strip(q as usize, l.at, r.at, across, &at),
                    })
                    .collect();
                let candidate = Panel::fit(&observations, along, across, spacing);
                if let Some(candidate) = candidate
                    .filter(|(_, score)| panel.as_ref().is_none_or(|(_, best)| score > best))
                {
                    *panel = Some(candidate);
                }
            }

            let candidate = rules.then(|| pair(&points, along, across, &at)).flatten();
            if let Some((candidate, score)) = candidate.filter(|(_, score)| *score > best_score) {
                best = Some(candidate);
                best_score = score;
            }
        }
    }
    best
}

fn find_peaks(response: &[f64], sign: f64) -> Vec<Peak> {
    response
        .windows(3)
        .enumerate()
        .filter_map(|(i, w)| {
            let [left, peak, right] = [sign * w[0], sign * w[1], sign * w[2]];
            (peak >= 18.0 && peak >= left && peak > right).then_some(Peak {
                at: i + 1,
                strength: peak,
            })
        })
        .collect()
}

fn trace(bands: &[Vec<Peak>], radius: usize) -> Vec<Track> {
    let mut seeds: Vec<_> = bands
        .iter()
        .enumerate()
        .flat_map(|(i, band)| {
            band.iter()
                .enumerate()
                .map(move |(j, peak)| (peak.strength, i, j))
        })
        .collect();
    seeds.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let mut claimed: Vec<Vec<bool>> = bands.iter().map(|band| vec![false; band.len()]).collect();
    let mut result = Vec::new();
    for (_, i, j) in seeds {
        if claimed[i][j] {
            continue;
        }

        let mut indices = [None; BANDS];
        indices[i] = Some(j);
        for step in [-1_isize, 1] {
            let mut row = i as isize + step;
            let mut last = i;
            let mut at = bands[i][j].at;
            while (0..BANDS as isize).contains(&row) {
                let band = row as usize;
                let gap = band.abs_diff(last);
                if gap > 3 {
                    break;
                }

                let change_cost =
                    |peak: Peak| 2.0 * peak.at.abs_diff(at) as f64 - 0.33 * peak.strength;
                if let Some((column, peak)) = bands[band]
                    .iter()
                    .enumerate()
                    .filter(|&(j, p)| !claimed[band][j] && p.at.abs_diff(at) <= radius * gap)
                    .min_by(|(_, a), (_, b)| change_cost(**a).total_cmp(&change_cost(**b)))
                {
                    indices[band] = Some(column);
                    last = band;
                    at = peak.at;
                }
                row += step;
            }
        }

        let count = indices.iter().flatten().count();
        if count < 24 {
            continue;
        }

        let mut track = [None; BANDS];
        for (i, j) in indices.into_iter().enumerate() {
            if let Some(j) = j {
                claimed[i][j] = true;
                track[i] = Some(bands[i][j]);
            }
        }
        result.push(track);
    }
    result
}

fn pair(
    points: &[(f64, Peak, Peak)],
    along: usize,
    across: usize,
    at: &impl Fn(usize, usize) -> u8,
) -> Option<(Guide, f64)> {
    let count = points.len() as f64;
    if points.len() < 32 {
        return None;
    }

    let start = points.first()?.0;
    let end = points.last()?.0;
    if end - start < 0.65 * along as f64 {
        return None;
    }

    let mut smallest = f64::INFINITY;
    let mut largest: f64 = 0.0;
    let mut width = 0.0;
    let mut strength = 0.0;
    let mut solid = 0;
    for &(along, left, right) in points {
        let distance = right.at.checked_sub(left.at)? as f64;
        smallest = smallest.min(distance);
        largest = largest.max(distance);
        width += distance / count;
        strength += left.strength.min(right.strength) / count;

        if is_dark_strip(along as usize, left.at, right.at, across, at) {
            solid += 1;
        }
    }

    let across = across as f64;
    if solid * 4 < points.len() * 3
        || strength < 42.0
        || smallest < 0.005 * across
        || largest > 0.22 * across
    {
        return None;
    }

    if largest - smallest > (0.23 * width + 2.0).min(0.019 * across) {
        return None;
    }

    let measurements = || {
        points.iter().map(|&(p, left, right)| {
            let t = 2.0 * (p - start) / (end - start) - 1.0;
            (t, 0.5 * (left.at + right.at) as f64)
        })
    };
    let mut curve = cubic_fit(measurements())?;
    let center = curve[0] + curve[2] / 3.0;
    let error = |data: &[(f64, f64)], f: &dyn Fn(f64) -> f64| {
        data.iter().map(|&(x, y)| (y - f(x)).powi(2)).sum::<f64>() / data.len() as f64
    };
    for fold in 0..=1 {
        let model = cubic_fit(measurements().skip(fold).step_by(2))?;
        let held: Vec<_> = measurements().skip(1 - fold).step_by(2).collect();
        let residual = error(&held, &|x| poly(model, x));
        if residual > 3.1 || residual >= 0.75 * error(&held, &|_| center) {
            return None;
        }
    }

    curve[0] -= center;
    let amplitude = (0..BANDS)
        .map(|i| poly(curve, 2.0 * unit_position(i, BANDS) - 1.0).abs())
        .fold(0.0, f64::max);
    if !(1.45..=0.022 * across).contains(&amplitude) {
        return None;
    }

    let guide = Guide {
        start: start / (along - 1) as f64,
        end: end / (along - 1) as f64,
        center: center / (across - 1.0),
        half_width: 0.5 * width / (across - 1.0),
        curve: curve.map(|value| value / (across - 1.0)),
    };
    Some((guide, count * strength))
}

fn is_dark_strip(
    along: usize,
    left: usize,
    right: usize,
    across: usize,
    at: &impl Fn(usize, usize) -> u8,
) -> bool {
    let width = right - left;
    let offset = (width / 4).clamp(2, 8);
    let background =
        at(along, left.saturating_sub(offset)).min(at(along, (right + offset).min(across - 1)));
    let interior = [1, 2, 3].map(|i| at(along, left + width * i / 4));
    interior
        .into_iter()
        .filter(|&value| background.saturating_sub(value) >= 18)
        .count()
        >= 2
}

impl Guide {
    fn displacement(&self, along: f64, across: f64) -> f64 {
        let t = (along - self.start) / (self.end - self.start);
        let delta = poly(self.curve, 2.0 * t.clamp(0.0, 1.0) - 1.0);
        let outside = (self.start - along).max(along - self.end).max(0.0);
        let away = ((across - self.center).abs() - self.half_width).max(0.0);
        let local = (-0.5 * ((outside / 0.06).powi(2) + (away / 0.11).powi(2))).exp();
        let taper =
            (along.min(1.0 - along) / 0.055).min(1.0) * (across.min(1.0 - across) / 0.04).min(1.0);
        delta * local * taper
    }
}

fn compose(grid: &Grid, vertical: Option<&Guide>, horizontal: Option<&Guide>) -> Option<Grid> {
    if vertical.is_none() && horizontal.is_none() {
        return None;
    }

    let mut refined = grid.clone();
    for y in 1..grid.height - 1 {
        let v = unit_position(y, grid.height);
        for x in 1..grid.width - 1 {
            let u = unit_position(x, grid.width);
            let dx = vertical.map_or(0.0, |guide| guide.displacement(v, u));
            let dy = horizontal.map_or(0.0, |guide| guide.displacement(u, v));
            refined.points[y * grid.width + x] = grid.sample(u + dx, v + dy);
        }
    }

    refined.validate().ok()?;
    Some(refined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bows_toward_the_printed_strip_without_moving_the_border() -> Result<()> {
        let (w, h) = (730, 960);
        let mut preview = vec![222; w * h];
        for y in 60..900 {
            let t = 2.0 * (y as f64 - 60.0) / 840.0 - 1.0;
            let left = 141 + (12.0 * t * t).round() as usize;
            preview[y * w + left..y * w + left + 38].fill(60);
        }

        let (gw, gh) = (31, 45);
        let grid = Grid {
            width: gw,
            height: gh,
            points: (0..gh)
                .flat_map(|y| (0..gw).map(move |x| [unit_position(x, gw), unit_position(y, gh)]))
                .collect(),
        };
        let (refined, panel_used) = refine(&grid, &preview, &vec![150; w * h], w, h, |_, _| 0.0)?
            .expect("continuous curved printed strip");
        assert!(!panel_used);
        assert!(refined.sample(0.22, 0.5)[0] < 0.218);
        assert!(refined.sample(0.22, 0.13)[0] > 0.222);
        for x in 0..gw {
            assert_eq!(refined.get(x, 0), grid.get(x, 0));
            assert_eq!(refined.get(x, gh - 1), grid.get(x, gh - 1));
        }
        for y in 0..gh {
            assert_eq!(refined.get(0, y), grid.get(0, y));
            assert_eq!(refined.get(gw - 1, y), grid.get(gw - 1, y));
        }
        Ok(())
    }

    #[test]
    fn declines_when_there_is_no_opposite_polarity_edge() {
        let w = 900;
        let h = 1100;
        let transition = |y| 254 + (y as i32 - 550).pow(2) as usize / 24000;
        let mut panel = None;
        let rule = guide(
            h,
            w,
            |y, x| if x < transition(y) { 57 } else { 224 },
            &mut panel,
            true,
        );
        assert!(rule.is_none() && panel.is_none());
    }
}
