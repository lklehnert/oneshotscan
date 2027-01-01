//! Recover intersections of independently visible paper edges.

use super::{Grid, Line, Luminance, Side, Xy, advance, dot, subtract, trace, unit_position};

const RAYS: usize = 15;

pub(super) fn refine(grid: &Grid, photo: &Luminance<'_>, unit: f64) -> Option<Grid> {
    let corners = refine_corners(grid, photo, unit, None);
    let mut changed = corners.is_some();
    let mut result = corners.unwrap_or_else(|| grid.clone());
    for side in [Side::Left, Side::Right] {
        if let Some(candidate) = recover_hinge(&result, photo, unit, side) {
            result = candidate;
            changed = true;
        }
    }
    changed.then_some(result)
}

pub(super) fn refine_recovered_corners(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
    sides: [bool; 2],
) -> Option<Grid> {
    refine_corners(grid, photo, unit, Some(sides))
}

fn refine_corners(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
    recovered: Option<[bool; 2]>,
) -> Option<Grid> {
    let mut result = grid.clone();
    let mut changed = false;
    for (u, v, horizontal, vertical) in [
        (0.0, 0.0, Side::Top, Side::Left),
        (1.0, 0.0, Side::Top, Side::Right),
        (0.0, 1.0, Side::Bottom, Side::Left),
        (1.0, 1.0, Side::Bottom, Side::Right),
    ] {
        if recovered.is_some_and(|sides| !sides[usize::from(matches!(vertical, Side::Right))]) {
            continue;
        }
        if let Some(corner) = corner(
            &result,
            photo,
            unit,
            [u, v],
            [horizontal, vertical],
            recovered.is_some(),
        ) {
            let from = result.sample(u, v);
            let shift = subtract(corner, from);
            let mut candidate = result.clone();
            for y in 0..candidate.height {
                let v0 = (unit_position(y, candidate.height) - v).abs();
                let wy = taper(v0 / 0.058);
                if wy == 0.0 {
                    continue;
                }
                for x in 0..candidate.width {
                    let u0 = (unit_position(x, candidate.width) - u).abs();
                    let wx = taper(u0 / 0.084);
                    let pt = &mut candidate.points[y * candidate.width + x];
                    *pt = advance(*pt, shift, wx * wy);
                }
            }
            if candidate.validate().is_ok() {
                result = candidate;
                changed = true;
            }
        }
    }

    changed.then_some(result)
}

fn taper(distance: f64) -> f64 {
    let t = (1.0 - distance).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn corner(
    grid: &Grid,
    photo: &Luminance<'_>,
    unit: f64,
    [u, v]: Xy,
    [top_or_bottom, left_or_right]: [Side; 2],
    recovered: bool,
) -> Option<Xy> {
    let arm = |side: Side, at: f64| {
        let start = 0.008;
        [0.026, 0.035, 0.049].into_iter().find_map(|end| {
            let limits = if at == 0.0 {
                [start, end]
            } else {
                [1.0 - end, 1.0 - start]
            };
            fit_arm(
                grid,
                photo,
                side,
                unit,
                limits,
                if recovered { 22 } else { 13 },
            )
        })
    };
    let a = arm(top_or_bottom, u)?;
    let b = arm(left_or_right, v)?;
    let corner = intersection(a, b, 0.48)?;
    let shift = subtract(corner, grid.sample(u, v));
    let magnitude = shift[0].hypot(shift[1]);
    if recovered {
        return (1.5 * unit..=22.0 * unit)
            .contains(&magnitude)
            .then_some(corner);
    }
    let (_, inward_x, _) = left_or_right.ray(grid, v);
    let (_, inward_y, _) = top_or_bottom.ray(grid, u);
    // The rays can be oblique in a strongly foreshortened corner. Use
    // them to orient each measured arm, then test its normal distance.
    let dx = dot(shift, b.normal) * dot(b.normal, inward_x).signum();
    let dy = dot(shift, a.normal) * dot(a.normal, inward_y).signum();
    ((1.5 * unit..=14.0 * unit).contains(&magnitude)
        && dx.min(dy) < -1.5 * unit
        && dx.max(dy) <= 1.5 * unit)
        .then_some(corner)
}

pub(super) fn intersection(a: Line, b: Line, minimum_angle_sine: f64) -> Option<Xy> {
    let determinant = a.normal[0] * b.normal[1] - a.normal[1] * b.normal[0];
    if determinant.abs() < minimum_angle_sine {
        return None;
    }
    let distance = dot(b.normal, subtract(b.origin, a.origin));
    Some(advance(
        a.origin,
        [-a.normal[1], a.normal[0]],
        distance / determinant,
    ))
}

fn fit_arm(
    grid: &Grid,
    photo: &Luminance<'_>,
    side: Side,
    unit: f64,
    [start, end]: [f64; 2],
    radius: i32,
) -> Option<Line> {
    let observed: [_; RAYS] = std::array::from_fn(|i| {
        let u = start + (end - start) * unit_position(i, RAYS);
        let (edge, inward, _) = side.ray(grid, u);
        trace::junction_sample(photo, edge, inward, unit, radius)
            .map(|offset| advance(edge, inward, offset))
    });

    let mut best = None;
    let mut best_score = 0.0;
    for &a in observed[..RAYS / 3].iter().flatten() {
        for &b in observed[2 * RAYS / 3..].iter().flatten() {
            let length = subtract(b, a);
            if length[0].hypot(length[1]) < 10.0 * unit {
                continue;
            }
            let line = Line::through(a, b);
            let mut count = 0;
            let mut score = 0.0;
            for &point in observed.iter().flatten() {
                let error = line.distance(point).abs() / (1.9 * unit);
                if error < 1.0 {
                    count += 1;
                    score += 1.0 - error.powi(2);
                }
            }
            if count >= 10 && score > best_score {
                best_score = score;
                best = Some(line);
            }
        }
    }

    let line = best?;
    let tangent = [-line.normal[1], line.normal[0]];
    let (mut n, mut x, mut y, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for &point in observed.iter().flatten() {
        let offset = subtract(point, line.origin);
        let (u, v) = (dot(offset, tangent), dot(offset, line.normal));
        if v.abs() < 1.9 * unit {
            n += 1.0;
            x += u;
            y += v;
            xx += u * u;
            xy += u * v;
        }
    }
    let slope = (n * xy - x * y) / (n * xx - x * x);
    let intercept = (y - slope * x) / n;
    let origin = advance(line.origin, line.normal, intercept);
    Some(Line::through(
        origin,
        advance(advance(origin, tangent, 1.0), line.normal, slope),
    ))
}

fn recover_hinge(grid: &Grid, photo: &Luminance<'_>, unit: f64, side: Side) -> Option<Grid> {
    if grid.height < 25 {
        return None;
    }
    let edge = |v| {
        let [u, v] = side.coordinates(v, 0.0);
        grid.sample(u, v)
    };
    let turning = |v| {
        let a = subtract(edge(v), edge(v - 0.026));
        let b = subtract(edge(v + 0.026), edge(v));
        (a[0] * b[1] - a[1] * b[0]).abs() / (a[0].hypot(a[1]) * b[0].hypot(b[1]))
    };
    let mut turns: Vec<_> = (10..grid.height - 10)
        .map(|y| (turning(unit_position(y, grid.height)), y))
        .filter(|p| p.0 >= 0.24)
        .collect();
    turns.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i) in turns.into_iter().take(6) {
        let v = unit_position(i, grid.height);
        let Some(a) = fit_arm(grid, photo, side, unit, [v - 0.053, v - 0.019], 8) else {
            continue;
        };
        let Some(b) = fit_arm(grid, photo, side, unit, [v + 0.012, v + 0.051], 8) else {
            continue;
        };
        let Some(tip) = intersection(a, b, 0.40) else {
            continue;
        };

        // Pin the nearest row to the observed intersection so a mesh cell
        // does not span across the two arms and round off the change in tangent.
        let j = (i - 4..=i + 4).min_by(|&a, &b| {
            let dist = |y| {
                let [x, y] = subtract(edge(unit_position(y, grid.height)), tip);
                x.hypot(y)
            };
            dist(a).total_cmp(&dist(b))
        })?;
        let t = unit_position(j, grid.height);
        let (origin, inward, _) = side.ray(grid, t);
        let shift = subtract(tip, origin);
        if shift[0].hypot(shift[1]) > 17.0 * unit || dot(shift, inward) >= -2.0 * unit {
            continue;
        }
        let mut candidate = grid.clone();
        let col = if matches!(side, Side::Left) {
            0
        } else {
            grid.width - 1
        };
        for y in 1..grid.height - 1 {
            let v = unit_position(y, grid.height);
            let blend = taper(((t - v).abs() - 0.028).max(0.0) / 0.046);
            if blend == 0.0 {
                continue;
            }
            let (origin, ray, _) = side.ray(grid, v);
            let line = if y < j { a } else { b };
            let delta = if y == j {
                shift
            } else {
                ray.map(|p| p * line.offset(origin, ray).clamp(-17.0 * unit, 5.0 * unit))
            };
            for x in 0..grid.width {
                let weight = blend * taper(unit_position(x.abs_diff(col), grid.width) / 0.09);
                let pt = &mut candidate.points[y * grid.width + x];
                *pt = advance(*pt, delta, weight);
            }
        }
        if candidate.validate().is_ok() {
            return Some(candidate);
        }
    }
    None
}
