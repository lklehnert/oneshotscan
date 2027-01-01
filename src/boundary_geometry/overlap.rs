//! Recover the front sheet when the estimated outline includes other sheets.

use super::{Grid, Line, Luminance, Side, Xy, advance, apply, dot, trace, unit_position};
use crate::raster::Rgb;

const PROBES: usize = 193;
const OUTWARD: usize = 24;
const STATES: usize = 218;

struct Edge<'a> {
    grid: &'a Grid,
    side: Side,
    rays: [(Xy, Xy, f64); PROBES],
    step: f64,
}

pub(super) fn refine(grid: &Grid, photo: &Luminance<'_>, unit: f64) -> Option<(Grid, Side)> {
    [Side::Left, Side::Right].into_iter().find_map(|side| {
        let edge = Edge::new(grid, side, unit);
        let evidence = edge.evidence(photo, false);
        let right = matches!(side, Side::Right);
        let path = follow(&evidence, 0.012, 0.00018 * edge.step, |i, j| {
            let d = displacement(j);
            (i > 0 || (-20.0..=23.0).contains(&d))
                && (i < PROBES - 1 || (d * edge.step / edge.rays[i].2 > 0.055))
        })?;
        if !path[..72]
            .iter()
            .enumerate()
            .any(|(i, &j)| i >= 10 && j.abs_diff(OUTWARD) < 28 && evidence[i][j] > 0.24)
            || path
                .iter()
                .enumerate()
                .skip(PROBES - 18)
                .filter(|&(i, &j)| evidence[i][j] >= 0.20)
                .count()
                < 10
            || !supported(&evidence, &path, 0.045, 21)
        {
            return None;
        }

        let trimmed = edge.remap(&path)?;
        let top = Edge::new(&trimmed, Side::Top, unit);
        let corner = corner_depth(&trimmed, photo, unit, right)?;
        let end = if right { PROBES - 1 } else { 0 };
        let corner_offset = corner * top.rays[end].2 / top.step;
        let top_evidence = top.evidence(photo, false);
        let path = follow(&top_evidence, 0.025, 0.00048 * top.step, |i, j| {
            let d = displacement(j);
            if i == end {
                (d - corner_offset).abs() <= 9.0
            } else if i == PROBES - 1 - end {
                (3.0..=0.56 * corner_offset).contains(&d)
            } else {
                let fraction = unit_position(i.abs_diff(PROBES - 1 - end), PROBES);
                d >= 0.76 * corner_offset * fraction - 4.0
            }
        })?;
        if !supported(&top_evidence, &path, 0.027, 13) {
            return None;
        }
        let trimmed = top.remap(&path)?;
        let opposite = if right { Side::Left } else { Side::Right };
        Some((
            trim_opposite_corner(&trimmed, photo, unit, opposite).unwrap_or(trimmed),
            side,
        ))
    })
}

pub(super) fn refine_margin(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
    side: Side,
) -> Option<Grid> {
    let edge = Edge::new(grid, side, unit);
    let evidence = edge.evidence(photo, true);
    let bottom = matches!(side, Side::Bottom);
    let path = follow(
        &evidence,
        0.020,
        if bottom { 0.0007 } else { 0.0012 },
        |_, j| (-24.0..=21.0).contains(&displacement(j)),
    )?;
    if !supported(&evidence, &path, 0.038, if bottom { 23 } else { 15 }) {
        return None;
    }
    let moved = path
        .iter()
        .enumerate()
        .filter(|&(i, &j)| j.abs_diff(OUTWARD) >= 3 && evidence[i][j] >= 0.045)
        .count();
    (moved >= PROBES / 12).then(|| edge.remap(&path)).flatten()
}

// The front edge can be very faint at the corner across from the exposed
// one. Fit its continuation from the visible portion and verify it directly
// over the clipped corner before extending the grid.
pub(super) fn recover_upper_corner(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
    reverse: bool,
) -> Option<Grid> {
    const SAMPLES: usize = 65;
    let along = |u| if reverse { 1.0 - u } else { u };
    let rays: [_; SAMPLES] = std::array::from_fn(|i| Side::Top.ray(grid, along(i as f64 / 192.0)));
    let step = 0.75 * unit;
    let strengths: [_; SAMPLES] = rays.map(|(edge, inward, _)| {
        let luma: [_; 86] =
            std::array::from_fn(|i| photo.at(advance(edge, inward, (i as f64 - 64.0) * step)));
        (-50..=8)
            .map(|d| {
                let at = |i: i32| luma[(d + 64 + i) as usize];
                let measure = |start| {
                    let (mut sum, mut min, mut max) = (0.0, 1.0_f64, 0.0_f64);
                    for i in start..start + 8 {
                        let value = at(i)?;
                        sum += value;
                        min = min.min(value);
                        max = max.max(value);
                    }
                    (max - min < 0.07).then_some(sum / 8.0)
                };
                let vote = || {
                    let far = measure(5)? - measure(-13)?;
                    let near = at(3)? - at(-3)?;
                    Some((far * near).max(0.0).sqrt())
                };
                vote().unwrap_or(0.0)
            })
            .collect::<Vec<_>>()
    });
    let strengths = &strengths;
    let bank = |range: std::ops::Range<usize>| {
        range.step_by(2).flat_map(|i| {
            (-4..=4)
                .filter(move |&d| strengths[i][(d + 50) as usize] >= 0.011)
                .map(move |d| {
                    let (edge, inward, _) = rays[i];
                    advance(edge, inward, f64::from(d) * step)
                })
        })
    };
    let starts: Vec<_> = bank(32..45).collect();
    let ends: Vec<_> = bank(47..64).collect();
    let mut best = None;
    let mut best_score = 0.0;
    for start in starts {
        for &end in &ends {
            let line = Line::through(start, end);
            let (corner, inward, _) = rays[0];
            if !(-51.0..=-20.0).contains(&(line.offset(corner, inward) / step)) {
                continue;
            }
            let support = |i: usize| {
                let (p, r, _) = rays[i];
                let offset = line.offset(p, r) / step;
                if !(-50.0..=8.0).contains(&offset) || dot(line.normal, r).abs() < 0.6 {
                    return 0.0;
                }
                let j = (offset.round() as i32 + 50) as usize;
                strengths[i][j]
                    .max(0.84 * strengths[i][j.saturating_sub(2)])
                    .max(0.84 * strengths[i][(j + 2).min(58)])
            };
            let (mut exposed, mut aligned, mut score) = (0, 0, 0.0);
            for i in 6..30 {
                let value = support(i);
                exposed += usize::from(value > 0.009);
                score += value.min(0.065);
            }
            for i in 35..57 {
                let value = support(i);
                aligned += usize::from(value > 0.016);
                score += 0.35 * value.min(0.065);
            }
            if exposed >= 14 && aligned >= 14 && score > best_score {
                best = Some(line);
                best_score = score;
            }
        }
    }
    let line = best?;
    let result = apply(grid, Side::Top, 0.135, |u, edge, inward| {
        let fade = ((0.29 - along(u)) / 0.09).clamp(0.0, 1.0);
        fade * fade * (3.0 - 2.0 * fade) * line.offset(edge, inward).clamp(-51.0 * step, 0.0)
    });
    result.validate().ok()?;
    Some(result)
}

fn trim_opposite_corner(grid: &Grid, photo: &Luminance<'_>, unit: f64, side: Side) -> Option<Grid> {
    let edge = Edge::new(grid, side, unit);
    let evidence = edge.evidence(photo, false);
    let path = follow(&evidence, 0.017, 0.00050 * edge.step, |i, j| {
        let d = displacement(j);
        let cap = if i < PROBES / 4 { 68.0 } else { 9.0 };
        (-9.0..=cap).contains(&d) && (i > 0 || d >= 17.0)
    })?;
    let votes = |range: std::ops::Range<usize>, threshold| {
        range.filter(|&i| evidence[i][path[i]] >= threshold).count()
    };
    if votes(0..20, 0.065) < 9
        || votes(20..50, 0.13) < 16
        || displacement(path[20]) >= displacement(path[0]) - 10.0
    {
        return None;
    }
    edge.remap(&path)
}

impl<'a> Edge<'a> {
    fn new(grid: &'a Grid, side: Side, unit: f64) -> Self {
        Self {
            grid,
            side,
            rays: std::array::from_fn(|i| side.ray(grid, unit_position(i, PROBES))),
            step: 0.75 * unit,
        }
    }

    fn evidence(&self, photo: &Luminance<'_>, narrow_margin: bool) -> Vec<Vec<f64>> {
        self.rays
            .iter()
            .enumerate()
            .map(|(i, &(edge, inward, scale))| {
                let u = unit_position(i, PROBES);
                let band: Vec<_> = (0..STATES + 28)
                    .map(|j| {
                        let offset = (j as f64 - (OUTWARD + 14) as f64) * self.step;
                        let point = if offset < 0.0 {
                            advance(edge, inward, offset)
                        } else {
                            let [x, y] = self.side.coordinates(u, offset / scale);
                            self.grid.sample(x, y)
                        };
                        trace::rgb(photo, point)
                    })
                    .collect();
                (0..STATES)
                    .map(|j| {
                        if displacement(j) * self.step > 0.18 * scale {
                            return f64::NEG_INFINITY;
                        }
                        response(
                            &band[j..j + 29],
                            narrow_margin,
                            matches!(self.side, Side::Bottom),
                        )
                        .unwrap_or(0.0)
                    })
                    .collect()
            })
            .collect()
    }

    fn remap(&self, path: &[usize]) -> Option<Grid> {
        let mut result = self.grid.clone();
        let horizontal = matches!(self.side, Side::Top | Side::Bottom);
        let (along, across) = if horizontal {
            (result.width, result.height)
        } else {
            (result.height, result.width)
        };
        for i in 0..along {
            let u = unit_position(i, along);
            let index = u * (PROBES - 1) as f64;
            let k = (index as usize).min(PROBES - 2);
            let t = index - k as f64;
            let offset = |k: usize| displacement(path[k]) * self.step / self.rays[k].2;
            let (edge, inward, scale) = self.side.ray(self.grid, u);
            let depth = (1.0 - t) * offset(k) + t * offset(k + 1) + 0.55 * self.step / scale;
            let margin = (2.6 * depth).clamp(0.14, 0.48);
            for j in 0..across {
                let v = unit_position(j, across);
                if v >= margin {
                    break;
                }
                let source = v + depth * (1.0 - v / margin).powi(2);
                let [x, y] = self.side.coordinates(u, v);
                let index = (x * (result.width - 1) as f64).round() as usize
                    + result.width * (y * (result.height - 1) as f64).round() as usize;
                result.points[index] = if source < 0.0 {
                    advance(edge, inward, source * scale)
                } else {
                    let [x, y] = self.side.coordinates(u, source);
                    self.grid.sample(x, y)
                };
            }
        }
        result.validate().ok()?;
        Some(result)
    }
}

fn corner_depth(grid: &Grid, photo: &Luminance<'_>, unit: f64, right: bool) -> Option<f64> {
    // Inside the traced side, the page must start with a visible transition
    // from the table. Use two neighboring profiles to verify that corner.
    let side = if right { Side::Right } else { Side::Left };
    let samples: Vec<_> = (0..=96)
        .map(|i| {
            let v = 0.24 * unit_position(i, 97);
            let (edge, inward, _) = side.ray(grid, v);
            [6.0, 10.0].map(|d| photo.at(advance(edge, inward, d * unit)))
        })
        .collect();
    let transition = |shift: usize| {
        (10..samples.len() - 6)
            .filter_map(|i| {
                let outer = samples[i - 5][shift]?;
                let inner = samples[i + 5][shift]?;
                let sharpness = samples[i + 1][shift]? - samples[i - 1][shift]?;
                (outer < 0.60 && inner > 0.63 && inner - outer > 0.15)
                    .then_some((i, sharpness + 0.15 * (inner - outer)))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|&(_, score)| score >= 0.14)
            .map(|(i, _)| i as f64)
    };
    let a = transition(0)?;
    let b = transition(1)?;
    let corner = a - 1.5 * (b - a);
    ((a - b).abs() <= 6.0 && (10.0..=72.0).contains(&corner)).then_some(corner * 0.24 / 96.0)
}

fn displacement(index: usize) -> f64 {
    index as f64 - OUTWARD as f64
}

fn response(samples: &[Option<[f64; 3]>], narrow_margin: bool, bottom: bool) -> Option<f64> {
    let taps = |offsets: [usize; 5]| {
        let [a, b, c, d, e] = offsets.map(|i| samples[i]);
        Some([a?, b?, c?, d?, e?])
    };
    let outer = taps([1, 4, 7, 9, 11])?;
    let inner = taps([17, 19, 21, 24, 27])?;
    let avg = |taps: [[f64; 3]; 5]| {
        std::array::from_fn::<_, 3, _>(|k| taps.iter().map(|rgb| rgb[k]).sum::<f64>() / 5.0)
    };
    let inside = avg(inner);
    let textured = |taps: [[f64; 3]; 5], limit: f64| {
        (0..3).any(|k| {
            let (min, max) = taps.iter().fold((1.0_f64, 0.0_f64), |(min, max), rgb| {
                (min.min(rgb[k]), max.max(rgb[k]))
            });
            max - min >= limit
        })
    };
    if inside[0] * 0.299 + inside[1] * 0.587 + inside[2] * 0.114 <= 0.54
        || textured(inner, 0.095)
        || narrow_margin && textured(outer, 0.115)
    {
        return None;
    }
    let [a, b] = [samples[12]?, samples[16]?];
    let outside = avg(outer);
    let near: [f64; 3] = std::array::from_fn(|i| b[i] - a[i]);
    if bottom
        && (inside.iter().sum::<f64>() <= outside.iter().sum::<f64>()
            || near.iter().sum::<f64>() <= 0.0)
    {
        return None;
    }
    let agreement = (0..3)
        .map(|k| (inside[k] - outside[k]) * near[k])
        .sum::<f64>();
    let norm = near.iter().map(|v| v * v).sum::<f64>();
    let evidence = (3.1 * (agreement.min(norm).max(0.0) / 3.0).sqrt()).min(0.35);
    (evidence >= 0.027).then_some(evidence)
}

fn follow(
    evidence: &[Vec<f64>],
    stiffness: f64,
    prior: f64,
    allowed: impl Fn(usize, usize) -> bool,
) -> Option<Vec<usize>> {
    let mut previous = vec![0.0; STATES];
    let mut parents = vec![vec![0; STATES]; PROBES];
    for (i, row) in evidence.iter().enumerate() {
        let mut current = vec![f64::NEG_INFINITY; STATES];
        for (j, score) in current
            .iter_mut()
            .enumerate()
            .filter(|(j, _)| allowed(i, *j))
        {
            let cost = |k: usize| previous[k] - stiffness * (j.abs_diff(k) as f64).powi(2);
            let parent = (j.saturating_sub(8)..=(j + 8).min(STATES - 1))
                .max_by(|&a, &b| cost(a).total_cmp(&cost(b)))
                .unwrap_or(j);
            *score = cost(parent) + row[j] - displacement(j).abs() * prior;
            parents[i][j] = parent;
        }
        previous = current;
    }
    let mut path = vec![0; PROBES];
    let mut j = (0..STATES)
        .max_by(|&a, &b| previous[a].total_cmp(&previous[b]))
        .filter(|&j| previous[j].is_finite())?;
    for i in (0..PROBES).rev() {
        path[i] = j;
        j = parents[i][j];
    }
    Some(path)
}

fn supported(evidence: &[Vec<f64>], path: &[usize], threshold: f64, votes: usize) -> bool {
    evidence
        .iter()
        .zip(path)
        .map(|(row, &j)| row[j])
        .collect::<Vec<_>>()
        .chunks_exact(PROBES / 4)
        .all(|quarter| quarter.iter().filter(|&&e| e >= threshold).count() >= votes)
}

pub(super) fn extend_paper(
    image: &[Rgb],
    valid: &[bool],
    paper: &mut [bool],
    width: usize,
    height: usize,
    side: Side,
) {
    // The mask can lose an unprinted corner next to another sheet. Only
    // extend continuous, similarly colored paper toward the recovered edge.
    let columns = if matches!(side, Side::Right) {
        width / 2..width
    } else {
        0..width.div_ceil(2)
    };
    let reference = (height / 115).max(4);
    let first = (4 * height / 5).max(reference);
    let original = paper.to_vec();
    for x in columns.clone() {
        let index = |y| y * width + x;
        let mut y = first;
        while y < height {
            if original[index(y)] {
                y += 1;
                continue;
            }
            let start = y;
            while y < height && !original[index(y)] {
                y += 1;
            }
            let (mut n, mut sum, mut min, mut max) = (0, [0.0; 3], [1.0_f32; 3], [0.0_f32; 3]);
            for i in (start - reference..start)
                .map(index)
                .filter(|&i| original[i])
            {
                n += 1;
                for c in 0..3 {
                    sum[c] += image[i][c];
                    min[c] = min[c].min(image[i][c]);
                    max[c] = max[c].max(image[i][c]);
                }
            }
            if n * 4 < reference * 3 || (0..3).any(|c| max[c] - min[c] > 0.085) {
                continue;
            }
            let color: Rgb = sum.map(|v| v / n as f32);
            let low = color.into_iter().fold(1.0, f32::min);
            let high = color.into_iter().fold(0.0, f32::max);
            if low < 0.52 || high - low > 0.15 {
                continue;
            }
            for i in (start..y).map(index) {
                if !valid[i] || (0..3).any(|c| (image[i][c] - color[c]).abs() > 0.061) {
                    break;
                }
                paper[i] = true;
            }
        }
    }
    let extended = paper.to_vec();
    for y in first..height {
        for x in columns.clone().filter(|&x| x > 0 && x + 1 < width) {
            let i = y * width + x;
            if !extended[i]
                && valid[i]
                && extended[i - 1]
                && extended[i + 1]
                && (!original[i - 1] || !original[i + 1])
                && (0..3).all(|c| {
                    let neighbor = (image[i - 1][c] + image[i + 1][c]) * 0.5;
                    (image[i][c] - neighbor).abs() <= 0.085
                })
            {
                paper[i] = true;
            }
        }
    }
}
