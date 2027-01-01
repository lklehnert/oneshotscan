use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

#[derive(Clone, Copy, Default)]
struct Shape {
    slope: f64,
    bend: f64,
}

impl Shape {
    fn offset(self, t: f64, width: f64) -> f64 {
        width * 0.5 * (self.slope * t + self.bend * (t * t - 1.0 / 3.0))
    }
}

pub(super) struct Block {
    bounds: [f64; 4],
    shape: Shape,
}

impl Block {
    pub(super) fn displacement(&self, u: f64, v: f64, w: usize, h: usize) -> (f64, f64) {
        let [left, top, right, bottom] = self.bounds;
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let fade = |outside: f64, length: f64| {
            let t = (outside / length).clamp(0.0, 1.0);
            1.0 - t * t * (3.0 - 2.0 * t)
        };
        let wx = fade((left - x).max(x - right), 0.047 * w as f64);
        let wy = fade((top - y).max(y - bottom), 0.026 * h as f64);
        let edge = (v.min(1.0 - v) / 0.030).min(1.0);
        let t = (2.0 * (x - left) / (right - left) - 1.0).clamp(-1.0, 1.0);
        (
            edge * self.shape.offset(t, right - left) / (h - 1) as f64,
            wx * wy,
        )
    }
}

fn connected_blocks(gray: &[u8], w: usize, h: usize) -> Result<(Mat, Mat, Mat)> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    let window = (h / 51).max(15) as i32 | 1;
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        window,
        7.0,
    )?;
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        Size::new((w / 59).max(11) as i32 | 1, (h / 138).max(7) as i32 | 1),
    )?;
    let mut joined = Mat::default();
    imgproc::morphology_ex_def(&ink, &mut joined, imgproc::MORPH_CLOSE, &kernel)?;
    let (mut labels, mut stats, mut centroids) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&joined, &mut labels, &mut stats, &mut centroids)?;
    Ok((ink, labels, stats))
}

pub(super) fn measure(gray: &[u8], w: usize, h: usize) -> Result<Vec<Block>> {
    let (ink, labels, stats) = connected_blocks(gray, w, h)?;
    let labels = labels.data_typed::<i32>()?;
    let ink = ink.data_typed::<u8>()?;

    let mut blocks = Vec::new();
    for (id, s) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let (left, top, width, height, area) = (
            s[0] as usize,
            s[1] as usize,
            s[2] as usize,
            s[3] as usize,
            s[4] as usize,
        );
        let v = (top + height / 2) as f64 / h as f64;
        if !(0.085..=0.42).contains(&(width as f64 / w as f64))
            || !(0.017..=0.095).contains(&(height as f64 / h as f64))
            || area < width * height / 5
            || !(v < 0.436 || v > 0.76)
        {
            continue;
        }
        let mut points = Vec::new();
        for y in top..top + height {
            for x in left..left + width {
                let i = y * w + x;
                if ink[i] != 0 && labels[i] == id as i32 {
                    points.push((
                        2.0 * (x - left) as f64 / (width - 1) as f64 - 1.0,
                        (y - top) as f64,
                    ));
                }
            }
        }
        if let Some(shape) = fit(&points, width, height) {
            blocks.push(Block {
                bounds: [
                    left as f64,
                    top as f64,
                    (left + width - 1) as f64,
                    (top + height - 1) as f64,
                ],
                shape,
            });
        }
    }
    Ok(blocks)
}

fn fit(points: &[(f64, f64)], width: usize, height: usize) -> Option<Shape> {
    let profile = |points: &[(f64, f64)], shape: Shape| {
        let pad = width / 8 + 4;
        let mut rows = vec![0.0; height + 2 * pad + 2];
        for &(x, y) in points {
            let row = y - shape.offset(x, width as f64) + pad as f64;
            let i = row.floor() as usize;
            let t = row - i as f64;
            rows[i] += 1.0 - t;
            rows[i + 1] += t;
        }
        rows
    };
    let energy = |rows: &[f64]| {
        rows.windows(3)
            .map(|p| (0.16 * p[0] + 0.68 * p[1] + 0.16 * p[2]).powi(2))
            .sum::<f64>()
    };
    let score = |points: &[(f64, f64)], shape: Shape| energy(&profile(points, shape));
    let best = |points: &[(f64, f64)]| {
        (-23..=23)
            .flat_map(|i| {
                (-7..=7).map(move |j| Shape {
                    slope: f64::from(i) * 0.006,
                    bend: f64::from(j) * 0.010,
                })
            })
            .map(|shape| {
                let penalty = 1.0 + 0.11 * shape.bend.abs();
                (shape, score(points, shape) / penalty)
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
    };
    let (shape, response) = best(points)?;
    let flat = score(points, Shape::default());
    if response <= flat * 1.12 || shape.slope.abs().max(shape.bend.abs()) < 0.027 {
        return None;
    }
    let rows = profile(points, shape);
    let peak = rows.iter().copied().fold(0.0, f64::max);
    let peaks: Vec<_> = (3..rows.len() - 3)
        .filter(|&i| {
            rows[i] > 0.27 * peak
                && rows[i] >= rows[i - 3..i].iter().copied().fold(0.0, f64::max)
                && rows[i] > rows[i + 1..=i + 3].iter().copied().fold(0.0, f64::max)
        })
        .collect();
    if peaks.len() < 3 || peaks[peaks.len() - 1] - peaks[0] < height / 3 {
        return None;
    }
    let split =
        0.5 * (peaks[peaks.len() / 2 - 1] + peaks[peaks.len() / 2]) as f64 - (width / 8 + 4) as f64;
    let (upper, lower): (Vec<_>, Vec<_>) = points
        .iter()
        .copied()
        .partition(|&(x, y)| y - shape.offset(x, width as f64) <= split);
    for half in [&upper, &lower] {
        let (observed, _) = best(half)?;
        if half.len() < points.len() / 5
            || (observed.slope - shape.slope).abs() > 0.044
            || score(half, shape) < 1.055 * score(half, Shape::default())
        {
            return None;
        }
    }
    Some(shape)
}

pub(super) struct Shear {
    bounds: [f64; 4],
    slope: f64,
}

impl Shear {
    pub(super) fn displacement(&self, u: f64, v: f64, w: usize, h: usize) -> f64 {
        let [left, top, right, bottom] = self.bounds;
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let fade = |outside: f64, length: f64| {
            let t = (1.0 - outside / length).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let wx = fade((left - x).max(x - right).max(0.0), 0.041 * w as f64);
        let wy = fade((top - y).max(y - bottom).max(0.0), 0.027 * h as f64);
        let edge = (u.min(1.0 - u) / 0.025).min(1.0) * (v.min(1.0 - v) / 0.02).min(1.0);
        let dy = y.clamp(top, bottom) - (top + bottom) * 0.5;
        wx * wy * edge * self.slope * dy / (w - 1) as f64
    }
}

pub(super) fn measure_shear(gray: &[u8], w: usize, h: usize) -> Result<Vec<Shear>> {
    let (ink, labels, stats) = connected_blocks(gray, w, h)?;
    let ink = ink.data_typed::<u8>()?;
    let labels = labels.data_typed::<i32>()?;
    let gradient: Vec<_> = gray
        .chunks_exact(w)
        .flat_map(|row| {
            std::iter::once(0.0)
                .chain(
                    row.windows(3)
                        .map(|p| (f32::from(p[0]) - f32::from(p[2])) / 255.0),
                )
                .chain([0.0])
        })
        .collect();
    let mut result = Vec::new();
    for (id, s) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let [left, top, width, height, area] = std::array::from_fn(|i| s[i] as usize);
        if top < h * 88 / 100
            || !(w / 13..=w / 3).contains(&width)
            || !(h / 43..=h / 13).contains(&height)
            || area < width * height / 3
        {
            continue;
        }
        let visible = |x: usize, y: usize| {
            let i = y * w + x;
            labels[i] == id as i32 && ink[i] != 0
        };
        let projection: Vec<_> = (top..top + height)
            .map(|y| (left..left + width / 2).filter(|&x| visible(x, y)).count())
            .collect();
        let limit = projection.iter().copied().max().unwrap_or(0) / 6;
        let active = |i: usize| {
            projection[i] > limit
                || (i > 0
                    && i + 1 < height
                    && projection[i - 1] > limit
                    && projection[i + 1] > limit)
        };

        let mut rows = Vec::new();
        let mut start = 0;
        for run in (0..height)
            .collect::<Vec<_>>()
            .chunk_by(|&a, &b| active(a) == active(b))
        {
            let len = run.len();
            if active(start) && (h / 230..=h / 63).contains(&len) {
                let center = top + start + len / 2;
                let mut starts: Vec<_> = (center - len / 4..=center + len / 4)
                    .filter_map(|y| (left..left + width / 7).find(|&x| visible(x, y)))
                    .collect();
                if starts.len() > len / 4 {
                    starts.sort_unstable();
                    rows.push((center, starts[starts.len() / 2], top + start + len));
                }
            }
            start += len;
        }
        if rows.len() < 3 {
            continue;
        }
        let first = rows[0];
        let last = rows[rows.len() - 1];
        let interval = (last.0 - first.0) as f64 / (rows.len() - 1) as f64;
        let slope = (last.1 as f64 - first.1 as f64) / (last.0 - first.0) as f64;
        if !(h as f64 / 125.0..=h as f64 / 55.0).contains(&interval)
            || !(0.048..=0.22).contains(&slope.abs())
            || rows.windows(2).any(|p| {
                !((0.72 * interval)..=(1.28 * interval)).contains(&((p[1].0 - p[0].0) as f64))
            })
            || rows.iter().any(|&(y, x, _)| {
                (x as f64 - first.1 as f64 - slope * (y - first.0) as f64).abs() > 2.0
            })
        {
            continue;
        }

        // A sloping left margin can be intentional. The actual stems must
        // independently lean the same way across multiple lines.
        let mut stems: Vec<_> = rows
            .iter()
            .filter_map(|&(_, _, bottom)| {
                // The projected lower edge includes descenders on some
                // rows. Also sample the body slightly higher and farther in.
                [
                    (left + width / 4, bottom, width / 5),
                    (left + width / 3, bottom - 2, width / 6),
                ]
                .into_iter()
                .filter_map(|(x, y, radius)| {
                    crate::crease_geometry::tilt(&gradient, w, x, y, radius, interval)
                })
                .filter(|t| t.gain > 0.012 && (t.slope - slope).abs() < 0.085)
                .max_by(|a, b| a.gain.total_cmp(&b.gain))
                .map(|t| t.slope)
            })
            .collect();
        if stems.len() * 3 < rows.len() * 2 {
            continue;
        }
        stems.sort_unstable_by(f64::total_cmp);
        let measured = stems[stems.len() / 2];
        result.push(Shear {
            bounds: [
                left as f64,
                top as f64,
                (left + width - 1) as f64,
                (top + height - 1) as f64,
            ],
            slope: 0.82 * slope + 0.18 * measured,
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_distorted_rows_in_a_small_block() {
        let w = 190;
        let h = 88;
        let wanted = Shape {
            slope: 0.083,
            bend: 0.037,
        };
        let draw = |shape: Shape, rows: &[usize]| {
            rows.iter()
                .flat_map(|&row| {
                    (0..w)
                        .filter(move |x| (x / 8 + row) % 4 != 2)
                        .flat_map(move |x| {
                            let t = 2.0 * x as f64 / (w - 1) as f64 - 1.0;
                            (0..5).map(move |d| {
                                (t, row as f64 + d as f64 + shape.offset(t, w as f64))
                            })
                        })
                })
                .collect::<Vec<_>>()
        };
        let rows = [12, 30, 48, 66];
        let fitted = fit(&draw(wanted, &rows), w, h).expect("neighboring rows corroborate");
        assert!((fitted.slope - wanted.slope).abs() < 0.016);
        assert!((fitted.bend - wanted.bend).abs() < 0.027);
        assert!(fit(&draw(Shape::default(), &rows), w, h).is_none());
        assert!(fit(&draw(wanted, &[30]), w, h).is_none());
    }

    #[test]
    fn aligns_leaning_uprights_and_rejects_an_indented_block() -> Result<()> {
        let (w, h) = (1240, 1800);
        let draw = |lean: bool| {
            let mut gray = vec![227; w * h];
            for i in 0..4 {
                let top = 1640 + 19 * i;
                for dy in 0..12 {
                    let bend = if lean {
                        (0.15 * dy as f64).round() as usize
                    } else {
                        0
                    };
                    let start = 928 + 3 * i + bend;
                    for k in 0..21 - 2 * (i % 2) {
                        let x = start + 8 * k;
                        for dx in 0..3 {
                            gray[(top + dy) * w + x + dx] = 45;
                        }
                    }
                }
            }
            gray
        };
        let found = measure_shear(&draw(true), w, h)?;
        assert_eq!(found.len(), 1);
        assert!((found[0].slope - 0.15).abs() < 0.035);
        assert_eq!(found[0].displacement(1.0, 0.93, w, h), 0.0);
        assert!(measure_shear(&draw(false), w, h)?.is_empty());
        Ok(())
    }
}
