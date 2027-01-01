//! Align the document margin to independently observed paper edges.

use opencv::{
    core::{self, Mat, Vec3b},
    imgproc,
    prelude::*,
};
use serde::Serialize;

use super::{Bilinear, Grid, Side, Xy, advance, apply, dot, subtract, unit_position};
use crate::geometry::least_squares;

const SAMPLES: usize = 48;
const SIDES: [Side; 4] = [Side::Top, Side::Bottom, Side::Left, Side::Right];

#[derive(Serialize)]
pub(crate) struct ContourRegistration {
    pub before_px: f64,
    pub after_px: f64,
    pub edge_samples: [usize; 4],
    pub margin_inset_max_px: f64,
}

#[derive(Clone, Copy)]
struct Observation {
    point: Xy,
    normal: Xy,
    offset: f64,
}

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    lines: &[Vec<Xy>],
) -> anyhow::Result<Option<(Grid, Vec<usize>, ContourRegistration)>> {
    let (edges, span, unit) = observe(grid, source)?;
    let edge_samples = edges.map(|edge| edge.iter().flatten().count());
    if edge_samples.into_iter().any(|count| count < 30) {
        return Ok(None);
    }

    // One corner-shaped edge alone is ambiguous. The line must also reach
    // a separately observed edge, away from the corners of the page.
    let supported: Vec<_> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let (a, ka) = endpoint(&edges, line[0], span)?;
            let (b, kb) = endpoint(&edges, *line.last()?, span)?;
            (a != b && (ka || kb)).then_some(i)
        })
        .collect();
    if supported.is_empty() {
        return Ok(None);
    }
    Ok(fit_projection(grid, &edges, span, unit, edge_samples)
        .map(|(grid, report)| (grid, supported, report)))
}

type EdgeObservations = [[Option<Observation>; SAMPLES]; 4];

fn observe(grid: &Grid, source: &Mat) -> anyhow::Result<(EdgeObservations, f64, f64)> {
    let width = source.cols() as usize;
    let height = source.rows() as usize;
    let span = width.max(height) as f64;
    let unit = span / 850.0;
    // Lab conversion is pointwise. Collect just the four source pixels
    // of each requested sample, then convert the packed batch in OpenCV.
    // Converting after interpolation would change the edge scores.
    const PROFILE: usize = 73;
    let photo = source.data_typed::<core::Vec3f>()?;
    let mut samples = Vec::with_capacity(4 * SAMPLES * PROFILE * 4);
    let rays: [[_; SAMPLES]; 4] = SIDES.map(|side| {
        let positions: [Xy; SAMPLES] = std::array::from_fn(|i| {
            let [u, v] = side.coordinates(along_edge(i), 0.0);
            grid.sample(u, v)
        });
        std::array::from_fn(|i| {
            let along = along_edge(i);
            let (_, inward, _) = side.ray(grid, along);
            let point = positions[i];
            let [dx, dy] = subtract(
                positions[(i + 1).min(SAMPLES - 1)],
                positions[i.saturating_sub(1)],
            );
            let length = dx.hypot(dy);
            if length <= f64::EPSILON {
                return None;
            }
            let mut normal = [-dy / length, dx / length];
            if dot(normal, inward) < 0.0 {
                normal = normal.map(|v| -v);
            }
            let mut profile = Vec::with_capacity(PROFILE);
            for j in 0..PROFILE {
                let xy = advance(point, normal, (j as f64 - 36.0) * unit);
                let mut taps = Bilinear::at(xy, width, height);
                taps.gather(photo, &mut samples);
                profile.push(taps);
            }
            Some((point, normal, profile))
        })
    });
    if samples.is_empty() {
        return Ok(([[None; SAMPLES]; 4], span, unit));
    }
    let mut rgb = Mat::default();
    Mat::from_slice(&samples)?.convert_to(&mut rgb, core::CV_8UC3, 255.0, 0.0)?;
    let mut lab = Mat::default();
    imgproc::cvt_color_def(&rgb, &mut lab, imgproc::COLOR_RGB2Lab)?;
    let pixels = lab.data_typed::<Vec3b>()?;
    let edges = rays.map(|side| {
        side.map(|ray| {
            let (point, normal, taps) = ray?;
            let offset = measure_edge(pixels, &taps, unit)?;
            Some(Observation {
                point,
                normal,
                offset,
            })
        })
    });
    Ok((edges, span, unit))
}

fn measure_edge(pixels: &[Vec3b], taps: &[Bilinear], unit: f64) -> Option<f64> {
    let profile: [Option<[f64; 3]>; 73] = std::array::from_fn(|i| {
        taps[i]
            .inside
            .then(|| std::array::from_fn(|c| taps[i].sample(|j| f64::from(pixels[j][c])) / 255.0))
    });
    let band = |i: usize, offsets: &[i32]| -> Option<[f64; 3]> {
        let mut sum = [0.0; 3];
        for &offset in offsets {
            let value = profile[(i as i32 + offset) as usize]?;
            for c in 0..3 {
                sum[c] += value[c];
            }
        }
        Some(sum.map(|value| value / offsets.len() as f64))
    };
    let contrast = |[l, a, b]: [f64; 3], [m, c, d]: [f64; 3]| {
        ((l - m).powi(2) + (1.4 * (a - c)).powi(2) + (1.4 * (b - d)).powi(2)).sqrt()
    };
    (8..65)
        .filter_map(|i| {
            let inside = band(i, &[2, 3, 4, 5, 6])?;
            let sustained = contrast(inside, band(i, &[-2, -3, -4, -5, -6])?);
            let sharp = contrast(band(i, &[1, 2])?, band(i, &[-1, -2])?);
            let distance = i as f64 - 36.0;
            let score = sharp + 0.9 * sustained - 0.0015 * distance.abs();
            (inside[0] >= 0.36 && sustained >= 0.085 && sharp >= 0.038 && score > 0.0)
                .then_some((score, distance * unit))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, distance)| distance)
}

fn endpoint(
    edges: &[[Option<Observation>; SAMPLES]; 4],
    hint: Xy,
    span: f64,
) -> Option<(usize, bool)> {
    let nearest = edges.iter().enumerate().flat_map(|(side, edge)| {
        edge.iter().enumerate().filter_map(move |(i, sample)| {
            let s = (*sample)?;
            let [x, y] = subtract(advance(s.point, s.normal, s.offset), hint);
            Some((side, i, x.hypot(y)))
        })
    });
    let (side, i, distance) = nearest.min_by(|a, b| a.2.total_cmp(&b.2))?;
    if distance > 0.028 * span || !(5..SAMPLES - 5).contains(&i) {
        return None;
    }
    let samples = &edges[side][i - 5..=i + 5];
    if samples[..4].iter().flatten().count() < 3 || samples[7..].iter().flatten().count() < 3 {
        return None;
    }
    let point = |s: Observation| advance(s.point, s.normal, s.offset);
    let points: Vec<_> = samples.iter().flatten().copied().map(point).collect();
    let center = point(edges[side][i]?);
    let direction = subtract(*points.last()?, points[0]);
    let length = direction[0].hypot(direction[1]);
    if length <= f64::EPSILON {
        return None;
    }
    let tangent = direction.map(|d| d / length);
    let normal = [-tangent[1], tangent[0]];
    let (x, y): (Vec<_>, Vec<_>) = points
        .iter()
        .map(|&p| {
            let displacement = subtract(p, center);
            (dot(displacement, tangent), dot(displacement, normal))
        })
        .unzip();
    let linear: Vec<_> = x.iter().map(|&x| [1.0, x]).collect();
    let rms = |residuals: f64| (residuals / y.len() as f64).sqrt();
    let (_, straight) = least_squares(&linear, &y)?;
    let unit = span / 850.0;
    let split = |knot: f64| {
        let piecewise: Vec<_> = x.iter().map(|&x| [1.0, x, (x - knot).max(0.0)]).collect();
        let ([_, _, bend], error) = least_squares(&piecewise, &y)?;
        Some((rms(error), bend.abs()))
    };
    let (error, bend) = [-1.0, 0.0, 1.0]
        .into_iter()
        .filter_map(|step| split(step * length / 10.0))
        .min_by(|a, b| a.0.total_cmp(&b.0))?;
    Some((
        side,
        bend >= 0.105 && rms(straight) - error >= 0.19 * unit && error <= 1.3 * unit,
    ))
}

fn fit_projection(
    grid: &Grid,
    edges: &[[Option<Observation>; SAMPLES]; 4],
    span: f64,
    unit: f64,
    edge_samples: [usize; 4],
) -> Option<(Grid, ContourRegistration)> {
    let center: Xy = std::array::from_fn(|i| {
        grid.points.iter().map(|p| p[i]).sum::<f64>() / grid.points.len() as f64
    });
    let normalized = |p| subtract(p, center).map(|d| d / span);
    let (rows, offsets): (Vec<_>, Vec<_>) = edges
        .iter()
        .flatten()
        .flatten()
        .map(|s| {
            let [x, y] = normalized(s.point);
            let [nx, ny] = s.normal;
            let radial = nx * x + ny * y;
            (
                [
                    nx * x,
                    nx * y,
                    nx,
                    ny * x,
                    ny * y,
                    ny,
                    -x * radial,
                    -y * radial,
                ],
                s.offset / span,
            )
        })
        .unzip();
    let mut fit = [0.0; 8];
    let regularization = [0.16, 0.16, 0.03, 0.16, 0.16, 0.03, 0.28, 0.28];
    for _ in 0..5 {
        let (mut weighted, mut target): (Vec<_>, Vec<_>) = rows
            .iter()
            .zip(&offsets)
            .map(|(row, &offset)| {
                let residual = (offset - product(row, &fit)).abs() * span;
                let weight = (1.0 / (residual / (1.8 * unit)).max(1.0)).sqrt();
                (row.map(|x| x * weight), offset * weight)
            })
            .unzip();
        weighted.extend((0..8).map(|i| {
            let mut row = [0.0; 8];
            row[i] = regularization[i];
            row
        }));
        target.extend([0.0; 8]);
        fit = least_squares(&weighted, &target)?.0;
    }

    let before: Vec<_> = offsets.iter().map(|d| d.abs() * span).collect();
    let after: Vec<_> = rows
        .iter()
        .zip(&offsets)
        .map(|(row, &offset)| (offset - product(row, &fit)).abs() * span)
        .collect();
    let count = median(&before);
    let error = median(&after);
    if error > (1.7 * unit).min(0.76 * count) || count - error < 0.28 * unit {
        return None;
    }
    let mut start = 0;
    let gains = edge_samples.map(|n| {
        let range = start..start + n;
        start += n;
        median(&before[range.clone()]) - median(&after[range])
    });
    if gains
        .into_iter()
        .filter(|&gain| gain >= 0.18 * unit)
        .count()
        < 2
        || gains.into_iter().any(|gain| gain < -0.4 * unit)
    {
        return None;
    }

    let [a, b, c, d, e, f, g, h] = fit;
    let candidate = grid.clone().map_points(|point| {
        let [x, y] = normalized(point);
        let z = 1.0 + g * x + h * y;
        [
            center[0] + span * (x + a * x + b * y + c) / z,
            center[1] + span * (y + d * x + e * y + f) / z,
        ]
    });
    if candidate.points.iter().zip(&grid.points).any(|(&a, &b)| {
        let [x, y] = subtract(a, b);
        x.hypot(y) > 0.045 * span
    }) {
        return None;
    }
    candidate.validate().ok()?;
    let (mut candidate, margin_inset_max_px) = preserve_margins(grid, candidate, edges, unit);
    limit_to_margin(grid, &mut candidate);
    candidate.validate().ok()?;
    Some((
        candidate,
        ContourRegistration {
            before_px: count,
            after_px: error,
            edge_samples,
            margin_inset_max_px,
        },
    ))
}

fn limit_to_margin(original: &Grid, registered: &mut Grid) {
    // The projected outline is measured. The registration supplies no
    // independent evidence for shifting the crease or the interior print.
    let axis_weight = |t: f64| {
        let w = (t.min(1.0 - t) / 0.12).clamp(0.0, 1.0);
        w * w * (3.0 - 2.0 * w)
    };
    for (y, row) in registered
        .points
        .chunks_exact_mut(registered.width)
        .enumerate()
    {
        let v = axis_weight(unit_position(y, registered.height));
        for (x, point) in row.iter_mut().enumerate() {
            let u = axis_weight(unit_position(x, registered.width));
            let weight = u * v;
            let before = original.get(x, y);
            *point = std::array::from_fn(|i| point[i] + weight * (before[i] - point[i]));
        }
    }
}

fn along_edge(i: usize) -> f64 {
    0.05 + 0.90 * unit_position(i, SAMPLES)
}

fn preserve_margins(
    original: &Grid,
    registered: Grid,
    edges: &[[Option<Observation>; SAMPLES]; 4],
    unit: f64,
) -> (Grid, f64) {
    let mut result = registered.clone();
    let mut max_inset: f64 = 0.0;
    for (side, edge) in SIDES.into_iter().zip(edges) {
        let probes: [(f64, f64); SAMPLES] = std::array::from_fn(|i| {
            let along = along_edge(i);
            let (before, normal, _) = side.ray(original, along);
            let (point, normal) =
                edge[i].map_or((before, normal), |sample| (sample.point, sample.normal));
            let (after, inward, _) = side.ray(&registered, along);
            (
                dot(subtract(after, point), normal),
                dot(inward, normal).max(0.45),
            )
        });
        // A contrasting backing sheet can win an individual probe. Require
        // nearby measurements to agree before exposing any additional paper.
        let reliable: [Option<f64>; SAMPLES] = std::array::from_fn(|i| {
            let measured = edge[i]?.offset;
            ((probes[i].0 - measured).abs() <= 3.5 * unit).then_some(measured)
        });
        let inset: [f64; SAMPLES] = std::array::from_fn(|i| {
            let (displacement, projection) = probes[i];
            let local: Vec<_> = reliable[i.saturating_sub(2)..(i + 3).min(SAMPLES)]
                .iter()
                .flatten()
                .copied()
                .collect();
            let limit = if local.len() >= 3 {
                let observed = median(&local);
                if (displacement - observed).abs() <= 3.5 * unit {
                    (observed + 1.35 * unit).min(0.0)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (limit - displacement).max(0.0) / projection
        });
        result = apply(&result, side, 0.058, |along, _, _| {
            let index = (((along - 0.05) / 0.90).clamp(0.0, 1.0)) * (SAMPLES - 1) as f64;
            let i = (index as usize).min(SAMPLES - 2);
            let t = index - i as f64;
            (1.0 - t) * inset[i] + t * inset[i + 1]
        });
        max_inset = inset.into_iter().fold(max_inset, f64::max);
    }
    (result, max_inset)
}

fn product<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn median(values: &[f64]) -> f64 {
    let mut values = values.to_vec();
    let mid = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lower, median, _) = values.select_nth_unstable_by(mid, f64::total_cmp);
    if even {
        (*median
            + lower
                .iter()
                .copied()
                .max_by(f64::total_cmp)
                .unwrap_or(*median))
            * 0.5
    } else {
        *median
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::Vec3f;

    #[test]
    fn registration_preserves_the_measured_outline_and_the_original_interior() {
        let original = Grid {
            width: 21,
            height: 21,
            points: (0..21)
                .flat_map(|y| (0..21).map(move |x| [5.0 * x as f64, 5.0 * y as f64]))
                .collect(),
        };
        let mut candidate = original.clone().map_points(|[x, y]| [x + 2.0, y - 1.0]);
        let boundary = candidate.get(0, 10);
        limit_to_margin(&original, &mut candidate);
        assert_eq!(candidate.get(0, 10), boundary);
        assert_eq!(candidate.get(10, 10), original.get(10, 10));
        assert!(candidate.validate().is_ok());
    }

    #[test]
    fn registration_uses_only_the_supported_width_of_the_margin() {
        let grid = Grid {
            width: 61,
            height: 61,
            points: (0..61)
                .flat_map(|y| {
                    (0..61).map(move |x| {
                        [
                            15.0 + 100.0 * unit_position(x, 61),
                            15.0 + 100.0 * unit_position(y, 61),
                        ]
                    })
                })
                .collect(),
        };
        let moved = grid.clone().map_points(|[x, y]| [x, y - 4.0]);
        let edges = [
            std::array::from_fn(|i| {
                let point = grid.sample(along_edge(i), 0.0);
                (i < 25).then_some(Observation {
                    point,
                    normal: [0.0, 1.0],
                    offset: -2.0,
                })
            }),
            [None; SAMPLES],
            [None; SAMPLES],
            [None; SAMPLES],
        ];
        let (guarded, inset) = preserve_margins(&grid, moved.clone(), &edges, 1.0);
        assert!(guarded.sample(0.20, 0.0)[1] < grid.sample(0.20, 0.0)[1]);
        assert!(guarded.sample(0.85, 0.0)[1] >= 15.0 - 1e-8);
        assert_eq!(guarded.sample(0.5, 0.15), moved.sample(0.5, 0.15));
        assert!((inset - 4.0).abs() < 1e-8);
        assert!(guarded.validate().is_ok());
    }

    #[test]
    fn aligns_page_when_a_crease_explains_the_contour_kink() -> anyhow::Result<()> {
        for bend in [0.0, 17.0] {
            let ideal = |u: f64, v: f64| {
                [
                    52.0 + 225.0 * u + bend * (1.0 - (2.0 * v - 1.0).abs()),
                    32.0 + 245.0 * v,
                ]
            };
            let pixels = (0..310)
                .flat_map(|y| {
                    let v = (y as f64 - 32.0) / 245.0;
                    let [left, _] = ideal(0.0, v);
                    (0..360).map(move |x| {
                        let inside =
                            (0.0..=1.0).contains(&v) && (left..=left + 225.0).contains(&(x as f64));
                        Vec3f::from([if inside { 0.94 } else { 0.23 }; 3])
                    })
                })
                .collect::<Vec<_>>();
            let source = Mat::new_rows_cols_with_data(310, 360, &pixels)?.clone_pointee();
            let grid = Grid {
                width: 21,
                height: 21,
                points: (0..21)
                    .flat_map(|j| {
                        (0..21).map(move |i| {
                            let [x, y] = ideal(unit_position(i, 21), unit_position(j, 21));
                            [x + 2.6, y - 2.8]
                        })
                    })
                    .collect(),
            };
            let lines = [vec![ideal(0.0, 0.5), ideal(1.0, 0.5)]];
            let registration = refine(&grid, &source, &lines)?;
            if bend == 0.0 {
                assert!(registration.is_none());
            } else {
                let (corrected, accepted, evidence) =
                    registration.expect("supported fold at both edges");
                let residual = |grid: &Grid| {
                    let [x, y] = subtract(grid.sample(0.0, 0.5), ideal(0.0, 0.5));
                    x.hypot(y)
                };
                assert_eq!(accepted, vec![0]);
                assert!(residual(&corrected) < 0.5 * residual(&grid));
                assert!(evidence.after_px < 0.5 * evidence.before_px);
            }
        }
        Ok(())
    }
}

mod crop;
pub(crate) use crop::{crop_evidence, review_inner_crop, screen_inner_mask};
