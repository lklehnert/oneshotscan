//! Recover accordion folds that divide a page into three approximately planar faces.

use crate::{
    geometry::Grid,
    raster::{Bilinear, Xy, unit_position},
};
use opencv::{
    core::{Mat, Vec3f},
    prelude::*,
};

type Seam = [f64; 2];

pub(crate) struct Unfolded {
    pub grid: Grid,
    pub source_folds: [[Xy; 2]; 2],
    sections: [f64; 4],
}

struct Photo<'a> {
    pixels: &'a [Vec3f],
    width: usize,
    height: usize,
    unit: f64,
}

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    [width, height]: [usize; 2],
) -> anyhow::Result<Option<Unfolded>> {
    let (sw, sh) = (source.cols() as usize, source.rows() as usize);
    let photo = Photo {
        pixels: source.data_typed()?,
        width: sw,
        height: sh,
        unit: (sw.max(sh) as f64 / 1700.0).max(0.7),
    };
    let Some(mut page) = detect(grid, &photo).and_then(|creases| unfold(grid, creases)) else {
        return Ok(None);
    };
    align_print(&mut page, source, width, height)?;
    Ok(Some(page))
}

#[derive(Clone, Copy)]
struct Turn {
    position: f64,
    sine: f64,
}

fn turns(grid: &Grid, u: f64) -> Vec<Turn> {
    let samples: [_; 181] = std::array::from_fn(|i| {
        let v = 0.13 + 0.74 * unit_position(i, 181);
        let point = grid.sample(u, v);
        let a = sub(point, grid.sample(u, v - 0.028));
        let b = sub(grid.sample(u, v + 0.028), point);
        Turn {
            position: v,
            sine: cross(a, b) / (length(a) * length(b)),
        }
    });
    samples
        .windows(5)
        .filter_map(|window| {
            let middle = window[2];
            (middle.sine.abs() >= 0.075
                && window
                    .iter()
                    .all(|other| other.sine.abs() <= middle.sine.abs()))
            .then_some(middle)
        })
        .collect()
}

fn detect(grid: &Grid, photo: &Photo<'_>) -> Option<[Seam; 2]> {
    let left = turns(grid, 0.0);
    let right = turns(grid, 1.0);
    let mut candidates = Vec::new();
    for a in &left {
        for b in &right {
            if (a.position - b.position).abs() <= 0.035
                && a.sine * b.sine < 0.0
                && a.sine.abs().max(b.sine.abs()) >= 0.22
            {
                candidates.push((*a, *b));
            }
        }
    }

    // A curled edge or a single crease is insufficient to identify an
    // accordion fold. Both folds must turn across the sheet in opposite ways.
    let mut best = None;
    let mut score = 0.0;
    for &(a, b) in &candidates {
        for &(c, d) in &candidates {
            if !(0.18..=0.56).contains(&(c.position - a.position))
                || !(0.18..=0.56).contains(&(d.position - b.position))
                || a.sine * c.sine >= 0.0
            {
                continue;
            }

            let Some((first, upper_score)) = locate_seam(grid, photo, [a.position, b.position])
            else {
                continue;
            };
            let Some((second, lower_score)) = locate_seam(grid, photo, [c.position, d.position])
            else {
                continue;
            };
            let quality = upper_score.min(lower_score) + 0.25 * upper_score.max(lower_score);
            if quality > score {
                score = quality;
                best = Some([first, second]);
            }
        }
    }
    best
}

fn locate_seam(grid: &Grid, photo: &Photo<'_>, hint: Seam) -> Option<(Seam, f64)> {
    let offsets = (-8..=8).map(|i| f64::from(i) * 0.0015);
    let mut best = None;
    let mut best_score = 0.0;
    for dl in offsets.clone() {
        for dr in offsets.clone() {
            let at = [hint[0] + dl, hint[1] + dr];
            let endpoints = [grid.sample(0.0, at[0]), grid.sample(1.0, at[1])];
            let Some(strength) = photo.fold_strength(endpoints) else {
                continue;
            };
            let score = strength - 0.6 * (dl.abs() + dr.abs());
            if score > best_score {
                best = Some((at, score));
                best_score = score;
            }
        }
    }
    best
}

impl Photo<'_> {
    fn luma(&self, point: Xy) -> f64 {
        Bilinear::at(point, self.width, self.height).sample(|i| {
            let [r, g, b] = self.pixels[i].0.map(f64::from);
            0.299 * r + 0.587 * g + 0.114 * b
        })
    }

    fn fold_strength(&self, [a, b]: [Xy; 2]) -> Option<f64> {
        let d = sub(b, a);
        let normal = scale([-d[1], d[0]], self.unit / length(d));
        let mut score = 0.0;
        // The narrow margins corroborate the two kinks with the crease
        // itself. Print through the middle of the page cannot vote here.
        for reverse in [false, true] {
            let mut votes = 0;
            let mut evidence = 0.0;
            for i in 0..9 {
                let x = 0.019 + 0.106 * unit_position(i, 9);
                let pt = mix(a, b, if reverse { 1.0 - x } else { x });
                let tap = |delta| self.luma(add(pt, scale(normal, delta)));
                let [a, b, c, d, e] = [-10.0, -7.0, -6.0, -3.0, 0.0].map(tap);
                let [f, g, h, i] = [3.0, 6.0, 7.0, 10.0].map(tap);
                if c.min(g) < 0.46 {
                    continue;
                }
                let near = f - d;
                let far = (h + i - a - b) * 0.5;
                let step = if near * far > 0.0 {
                    near.abs().min(far.abs())
                } else {
                    0.0
                };
                let ridge = (e - c.max(g)).max(c.min(g) - e);
                let strength = step.max(ridge);
                evidence += strength.min(0.12);
                votes += usize::from(strength > 0.016);
            }
            if votes < 4 {
                return None;
            }
            score += evidence / 9.0;
        }
        (score >= 0.038).then_some(score)
    }
}

pub(crate) struct Perspective {
    origin: Xy,
    x: Xy,
    y: Xy,
    denominator: Xy,
}

impl Perspective {
    pub(crate) fn from_corners([a, b, c, d]: [Xy; 4]) -> Option<Self> {
        let x = sub(b, d);
        let y = sub(c, d);
        let remainder = sub(add(a, d), add(b, c));
        let determinant = cross(x, y);
        let g = cross(remainder, y) / determinant;
        let h = cross(x, remainder) / determinant;
        if [1.0 + g, 1.0 + h, 1.0 + g + h]
            .iter()
            .any(|v| !(0.43..=2.3).contains(v))
        {
            return None;
        }
        Some(Self {
            origin: a,
            x: sub(scale(b, 1.0 + g), a),
            y: sub(scale(c, 1.0 + h), a),
            denominator: [g, h],
        })
    }

    pub(crate) fn at(&self, u: f64, v: f64) -> Xy {
        let [g, h] = self.denominator;
        scale(
            add(self.origin, add(scale(self.x, u), scale(self.y, v))),
            1.0 / (1.0 + g * u + h * v),
        )
    }

    pub(super) fn inverse(&self, point: Xy) -> Option<Xy> {
        let [g, h] = self.denominator;
        let a = sub(self.x, scale(point, g));
        let b = sub(self.y, scale(point, h));
        let p = sub(point, self.origin);
        let det = cross(a, b);
        (det.abs() > 1e-8).then_some([cross(p, b) / det, cross(a, p) / det])
    }
}

/// A measured outer edge, indexed by its projection onto the panel's chord.
struct Edge {
    points: Vec<(f64, Xy)>,
    origin: Xy,
    chord: Xy,
}

impl Edge {
    fn new(sample: impl Fn(f64) -> Xy) -> Option<Self> {
        let origin = sample(0.0);
        let direction = sub(sample(1.0), origin);
        let chord = scale(direction, 1.0 / dot(direction, direction));
        let points: Vec<_> = (0..=96)
            .map(|i| {
                let p = sample(i as f64 / 96.0);
                (dot(sub(p, origin), chord), p)
            })
            .collect();
        if points
            .windows(2)
            .any(|p| !p[0].0.is_finite() || p[0].0 >= p[1].0)
        {
            return None;
        }
        Some(Self {
            points,
            origin,
            chord,
        })
    }

    fn displacement(&self, point: Xy) -> Xy {
        let t = dot(sub(point, self.origin), self.chord).clamp(0.0, 1.0);
        let i = self
            .points
            .partition_point(|p| p.0 < t)
            .clamp(1, self.points.len() - 1);
        let [(a, left), (b, right)] = [self.points[i - 1], self.points[i]];
        sub(mix(left, right, ((t - a) / (b - a)).clamp(0.0, 1.0)), point)
    }
}

fn unfold(grid: &Grid, [first, second]: [Seam; 2]) -> Option<Unfolded> {
    let sections = [[0.0; 2], first, second, [1.0; 2]];
    let corners = sections.map(|[a, b]| [grid.sample(0.0, a), grid.sample(1.0, b)]);
    let panel = |i| {
        let [[a, b], [c, d]] = [corners[i], corners[i + 1]];
        Perspective::from_corners([a, b, c, d])
    };
    let panels = [panel(0)?, panel(1)?, panel(2)?];
    let top = Edge::new(|u| grid.sample(u, 0.0))?;
    let bottom = Edge::new(|u| grid.sample(u, 1.0))?;
    // Put each fold on a shared mesh row. Adjacent panels agree on the
    // samples at that row and have independent derivatives across it.
    // Keep the page proportions estimated by the model.
    let intervals = (2 * (grid.height - 1)).max(240);
    let rows = sections.map(|[a, b]| (0.5 * (a + b) * intervals as f64).round() as usize);
    let mut points = Vec::with_capacity(grid.width * (intervals + 1));
    for (i, panel) in panels.iter().enumerate() {
        let [left, right] = [0.0, 1.0].map(|u| {
            let v0 = sections[i][u as usize];
            let v1 = sections[i + 1][u as usize];
            Edge::new(|t| grid.sample(u, v0 + t * (v1 - v0)))
        });
        let (left, right) = (left?, right?);
        for y in rows[i]..(rows[i + 1] + usize::from(i == 2)) {
            let v = unit_position(y - rows[i], rows[i + 1] - rows[i] + 1);
            let displacements = [
                left.displacement(panel.at(0.0, v)),
                right.displacement(panel.at(1.0, v)),
            ];
            for x in 0..grid.width {
                let u = unit_position(x, grid.width);
                let mut pt = panel.at(u, v);
                for (d, delta) in [(u, displacements[0]), (1.0 - u, displacements[1])] {
                    pt = add(pt, scale(delta, taper(d / 0.16)));
                }
                for (d, boundary) in [(v, 0), (1.0 - v, 1)] {
                    let edge = panel.at(u, boundary as f64);
                    let (delta, range) = match (i, boundary) {
                        (0, 0) => (top.displacement(edge), 0.16),
                        (2, 1) => (bottom.displacement(edge), 0.16),
                        (_, 0) => (scale(sub(panels[i - 1].at(u, 1.0), edge), 0.5), 0.5),
                        _ => (scale(sub(panels[i + 1].at(u, 0.0), edge), 0.5), 0.5),
                    };
                    pt = add(pt, scale(delta, taper(d / range)));
                }
                points.push(pt);
            }
        }
    }
    let unfolded = Grid {
        width: grid.width,
        height: intervals + 1,
        points,
    };
    unfolded.validate().ok()?;
    Some(Unfolded {
        grid: unfolded,
        source_folds: [corners[1], corners[2]],
        sections: rows.map(|row| unit_position(row, intervals + 1)),
    })
}

fn align_print(page: &mut Unfolded, source: &Mat, w: usize, h: usize) -> anyhow::Result<()> {
    let scale = 1500.0 / w.max(h) as f64;
    let [w, h] = [w, h].map(|n| (n as f64 * scale).round() as usize);
    if w.min(h) < 280 {
        return Ok(());
    }
    let gray = super::preview(&page.grid, source, w, h, 0)?;
    let profiles = text_profiles(&gray, w, h);
    let fits: [_; 3] = std::array::from_fn(|i| {
        let a = page.sections[i];
        let b = page.sections[i + 1];
        let margin = (0.045 * h as f64).round() as usize;
        let lo = (a * h as f64) as usize + margin;
        let hi = ((b * h as f64) as usize).saturating_sub(margin);
        let step = (0.036 * h as f64).round() as usize;
        let rows: Vec<_> = (lo..hi)
            .step_by(step)
            .filter_map(|y| {
                let t = (y as f64 / h as f64 - a) / (b - a);
                measure_slope(&profiles, h, y).map(|slope| (t, slope))
            })
            .collect();
        fit_slopes(&rows)
    });
    super::apply_local_warp(&mut page.grid, |u, v| {
        let i = page.sections.partition_point(|&y| y <= v).clamp(1, 3) - 1;
        let Some([at_zero, rate]) = fits[i] else {
            return [0.0; 2];
        };
        let a = page.sections[i];
        let b = page.sections[i + 1];
        let strength =
            (1.0 - taper((v - a).min(b - v) / 0.040)) * (1.0 - taper(u.min(1.0 - u) / 0.090));
        let slope = (at_zero + rate * (v - a) / (b - a)).clamp(-0.035, 0.035);
        [0.0, strength * slope * (u - 0.5)]
    });
    Ok(())
}

pub(super) fn align_print_near_rows(
    grid: &mut Grid,
    source: &Mat,
    [width, height]: [usize; 2],
    rows: &[usize],
    limit: impl Fn(f64, f64, f64) -> f64,
) -> anyhow::Result<bool> {
    let scale = 1500.0 / width.max(height) as f64;
    let [w, h] = [width, height].map(|n| (n as f64 * scale).round() as usize);
    if w.min(h) < 280 || rows.is_empty() {
        return Ok(false);
    }

    let gray = super::preview(grid, source, w, h, 0)?;
    let profiles = text_profiles(&gray, w, h);
    let sections = [0]
        .into_iter()
        .chain(rows.iter().copied())
        .chain([grid.height - 1])
        .map(|row| unit_position(row, grid.height))
        .collect::<Vec<_>>();
    let mut fits = Vec::new();
    for (i, &v) in sections.iter().enumerate().skip(1).take(rows.len()) {
        for (dir, other) in [(-1.0, sections[i - 1]), (1.0, sections[i + 1])] {
            let extent = ((other - v).abs() - 0.027).min(0.145);
            if extent < 0.085 {
                continue;
            }
            let samples: Vec<_> = (1..=8)
                .filter_map(|j| {
                    let t = f64::from(j) / 8.0;
                    let y = ((v + dir * t * extent) * h as f64).round() as usize;
                    if y < h / 20 || y >= h - h / 20 {
                        return None;
                    }
                    measure_slope(&profiles, h, y).map(|slope| (t, slope))
                })
                .collect();
            if let Some(line) = fit_slopes(&samples) {
                fits.push((v, dir, extent, line));
            }
        }
    }
    if fits.is_empty() {
        return Ok(false);
    }

    Ok(super::apply_local_warp(grid, |u, v| {
        let edge = (u.min(1.0 - u) / 0.16).min(1.0);
        let mut shift = 0.0;
        let mut total = 0.0;
        for &(crease, dir, extent, [bias, rate]) in &fits {
            let t = dir * (v - crease) / extent;
            if !(0.0..1.0).contains(&t) {
                continue;
            }
            let weight = taper(((t - 0.66) / 0.34).max(0.0));
            shift += weight * (bias + rate * t).clamp(-0.035, 0.035);
            total += weight;
        }
        [0.0, limit(u, v, edge * (u - 0.5) * shift / total.max(1.0))]
    }))
}

const STRIPS: usize = 15;

fn strip_x(i: usize) -> f64 {
    0.21 + 0.58 * unit_position(i, STRIPS)
}

fn text_profiles(gray: &[u8], w: usize, h: usize) -> [Vec<f64>; STRIPS] {
    let radius = (w / 58).max(6);
    let at = |i| (strip_x(i) * (w - 1) as f64).round() as usize;
    let levels: [Vec<f64>; STRIPS] = std::array::from_fn(|i| {
        let x = at(i);
        gray.chunks_exact(w)
            .map(|row| {
                row[x - radius..=x + radius]
                    .iter()
                    .map(|&v| f64::from(v))
                    .sum::<f64>()
                    / (2 * radius + 1) as f64
            })
            .collect()
    });
    levels.map(|level| {
        let at = |y: usize| (level[y + 2] - level[y - 2]).max(0.0);
        let mut profile = vec![0.0; h];
        for (y, p) in profile.iter_mut().enumerate().take(h - 3).skip(3) {
            *p = 0.25 * (at(y - 1) + 2.0 * at(y) + at(y + 1));
        }
        profile
    })
}

fn measure_slope(profiles: &[Vec<f64>; STRIPS], h: usize, y: usize) -> Option<f64> {
    let half = (0.030 * h as f64).round() as usize;
    let radius = (0.009 * h as f64).round() as isize;
    let lo = y - half;
    let hi = y + half;
    let center: Vec<_> = (lo..hi)
        .map(|y| (profiles[6][y] + profiles[7][y] + profiles[8][y]) / 3.0)
        .collect();
    let mean = center.iter().sum::<f64>() / center.len() as f64;
    let variance = center.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    if variance < 1.5 * center.len() as f64 {
        return None;
    }
    let mut measurements = Vec::new();
    for (i, profile) in profiles.iter().enumerate() {
        let score = |shift: isize| {
            let from = lo.saturating_add_signed(shift);
            let band = &profile[from..from + center.len()];
            let mu = band.iter().sum::<f64>() / band.len() as f64;
            let (mut covariance, mut other_var) = (0.0, 0.0);
            for (&a, &b) in center.iter().zip(band) {
                covariance += (a - mean) * (b - mu);
                other_var += (b - mu).powi(2);
            }
            covariance / (variance * other_var).sqrt().max(0.001)
        };
        let (shift, correlation) = (-radius..=radius)
            .map(|i| (i, score(i)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if correlation < 0.54 || shift.abs() == radius {
            continue;
        }
        let [a, b] = [score(shift - 1), score(shift + 1)];
        let curvature = a + b - 2.0 * correlation;
        let fraction = if curvature < -0.001 {
            (0.5 * (a - b) / curvature).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        measurements.push((strip_x(i) - 0.5, (shift as f64 + fraction) / h as f64));
    }
    if measurements.len() < 9 || measurements.last()?.0 - measurements.first()?.0 < 0.38 {
        return None;
    }
    let (sx, sy, sxx, sxy) = measurements
        .iter()
        .fold((0.0, 0.0, 0.0, 0.0), |(sx, sy, xx, xy), &(x, y)| {
            (sx + x, sy + y, xx + x * x, xy + x * y)
        });
    let n = measurements.len() as f64;
    let slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    let bias = (sy - slope * sx) / n;
    let scatter = measurements
        .iter()
        .map(|&(x, y)| (y - bias - slope * x).powi(2))
        .sum::<f64>()
        / n;
    (scatter.sqrt() < 0.002 && slope.abs() < 0.04).then_some(slope)
}

fn fit_slopes(rows: &[(f64, f64)]) -> Option<[f64; 2]> {
    if rows.len() < 4 || rows.last()?.0 - rows.first()?.0 < 0.28 {
        return None;
    }
    let fit = |parity| {
        let (mut n, mut x, mut y, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &(t, slope) in rows.iter().skip(parity).step_by(2) {
            n += 1.0;
            x += t;
            y += slope;
            xx += t * t;
            xy += t * slope;
        }
        let rate = (n * xy - x * y) / (n * xx - x * x);
        let bias = (y - rate * x) / n;
        let held_out = rows.iter().skip(1 - parity).step_by(2);
        let (before, after) = held_out.fold((0.0, 0.0), |(before, after), &(t, slope)| {
            (
                before + slope.powi(2),
                after + (slope - bias - rate * t).powi(2),
            )
        });
        (after < 0.76 * before && rate.abs() < 0.06).then_some([bias, rate])
    };
    let (a, b) = (fit(0)?, fit(1)?);
    Some(mix(a, b, 0.5))
}

fn taper(distance: f64) -> f64 {
    let t = (1.0 - distance).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn cross([a, b]: Xy, [x, y]: Xy) -> f64 {
    a * y - b * x
}
fn dot([a, b]: Xy, [x, y]: Xy) -> f64 {
    a * x + b * y
}
fn length([a, b]: Xy) -> f64 {
    a.hypot(b)
}
fn scale([a, b]: Xy, t: f64) -> Xy {
    [a * t, b * t]
}
fn add([a, b]: Xy, [x, y]: Xy) -> Xy {
    [a + x, b + y]
}
fn sub([a, b]: Xy, [x, y]: Xy) -> Xy {
    [a - x, b - y]
}
fn mix(a: Xy, b: Xy, t: f64) -> Xy {
    add(a, scale(sub(b, a), t))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_print_on_the_supported_face_without_moving_the_crease() -> anyhow::Result<()> {
        let [w, h] = [1000, 1500];
        let mut pixels = vec![Vec3f::all(0.90); w * h];
        for line in (775..965).step_by(19) {
            for x in 100..900 {
                let shift = -0.009 * h as f64 * (unit_position(x, w) - 0.5);
                let y = (f64::from(line) + shift).round() as usize;
                for dy in 0..5 {
                    pixels[(y + dy) * w + x] = Vec3f::all(0.08);
                }
            }
        }
        let source = Mat::new_rows_cols_with_data(h as i32, w as i32, &pixels)?.clone_pointee();
        let mut grid = Grid {
            width: 61,
            height: 101,
            points: (0..101)
                .flat_map(|y| {
                    (0..61).map(move |x| {
                        [
                            unit_position(x, 61) * (w - 1) as f64,
                            unit_position(y, 101) * (h - 1) as f64,
                        ]
                    })
                })
                .collect(),
        };
        let before = grid.clone();
        let limit = |_, v: f64, dv| ((v - 0.5).abs() / 0.018).min(1.0) * dv;
        assert!(align_print_near_rows(
            &mut grid,
            &source,
            [w, h],
            &[50],
            limit
        )?);
        assert!(grid.sample(0.74, 0.565)[1] < before.sample(0.74, 0.565)[1] - 1.0);
        assert_eq!(grid.sample(0.74, 0.50), before.sample(0.74, 0.50));
        assert_eq!(grid.sample(0.74, 0.45), before.sample(0.74, 0.45));
        Ok(())
    }

    #[test]
    fn locates_two_folds_and_rejects_the_same_outline_without_a_paper_cue() {
        let grid = Grid {
            width: 41,
            height: 101,
            points: (0..101)
                .flat_map(|i| {
                    let v = unit_position(i, 101);
                    let edge = if v < 0.33 {
                        50.0 + 185.0 * v
                    } else if v < 0.67 {
                        111.05 - 185.0 * (v - 0.33)
                    } else {
                        48.15 + 185.0 * (v - 0.67)
                    };
                    (0..41).map(move |x| {
                        [
                            edge + unit_position(x, 41) * (700.0 - 2.0 * edge),
                            60.0 + 450.0 * v,
                        ]
                    })
                })
                .collect(),
        };
        let mut pixels = vec![Vec3f::all(0.82); 700 * 600];
        for row in pixels.chunks_exact_mut(700).skip(209).take(152) {
            row.fill(Vec3f::all(0.59));
        }
        let photo = |pixels| Photo {
            pixels,
            width: 700,
            height: 600,
            unit: 0.7,
        };
        let seams = detect(&grid, &photo(&pixels)).expect("two corroborated folds");
        for (detected, expected) in seams.into_iter().zip([0.33, 0.67]) {
            assert!(
                detected.into_iter().all(|v| (v - expected).abs() < 0.012),
                "{detected:?}"
            );
        }
        let flat = vec![Vec3f::all(0.82); 700 * 600];
        assert!(detect(&grid, &photo(&flat)).is_none());
    }

    #[test]
    fn shares_fold_positions_without_smoothing_across_panels() {
        let width = 21;
        let height = 41;
        let knots = [
            [[190.0, 100.0], [610.0, 145.0]],
            [[120.0, 280.0], [595.0, 318.0]],
            [[90.0, 440.0], [570.0, 492.0]],
            [[55.0, 710.0], [530.0, 775.0]],
        ];
        let grid = Grid {
            width,
            height,
            points: (0..height)
                .flat_map(|y| {
                    let segment = (y / 13).min(2);
                    let start = 13 * segment;
                    let end = if segment == 2 { 40 } else { start + 13 };
                    let v = unit_position(y - start, end - start + 1);
                    (0..width).map(move |x| {
                        let u = unit_position(x, width);
                        mix(
                            mix(knots[segment][0], knots[segment][1], u),
                            mix(knots[segment + 1][0], knots[segment + 1][1], u),
                            v,
                        )
                    })
                })
                .collect(),
        };
        let unfolded = unfold(&grid, [[0.325; 2], [0.65; 2]]).expect("positive projective grid");
        let result = unfolded.grid;
        assert!(result.validate().is_ok());
        for (i, row) in [78, 156].into_iter().enumerate() {
            let [a, b] = knots[i + 1];
            for x in 0..width {
                assert!(cross(sub(result.get(x, row), a), sub(b, a)).abs() < 1e-6);
            }
            let x = width / 2;
            let point = result.get(x, row);
            let before = sub(point, result.get(x, row - 1));
            let after = sub(result.get(x, row + 1), point);
            assert!(length(sub(before, after)) > 0.1);
        }
        assert!(length(sub(result.get(0, 0), knots[0][0])) < 1e-8);
        assert!(length(sub(result.get(width - 1, result.height - 1), knots[3][1])) < 1e-8);
    }
}
