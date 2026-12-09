//! Recover straight edges and upright strokes in printed header graphics.

use super::fade;
use crate::text_geometry::{cubic_fit, poly};
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

#[derive(Clone, Copy)]
struct Bounds {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

impl Bounds {
    fn right(self) -> usize {
        self.left + self.width
    }

    fn bottom(self) -> usize {
        self.top + self.height
    }

    fn x(self, x: f64) -> f64 {
        (2.0 * (x - self.left as f64) / (self.width - 1) as f64 - 1.0).clamp(-1.0, 1.0)
    }
}

struct Shape {
    top: f64,
    bottom: f64,
    edges: [Vec<(f64, f64)>; 2],
    lean: Vec<(f64, f64)>,
}

pub(super) struct Graphic {
    bounds: Bounds,
    shape: Shape,
    caption: bool,
}

impl Graphic {
    pub(super) fn displacement(&self, u: f64, v: f64, w: usize, h: usize) -> [f64; 2] {
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let [top, bottom] = [self.shape.top, self.shape.bottom];
        let body = bottom - top;
        let phase = ((y - top) / body).clamp(0.0, 1.0);
        let xfade = fade(
            (self.bounds.left as f64 - x)
                .max(x - (self.bounds.right() - 1) as f64)
                .max(0.0)
                / (0.034 * w as f64),
        );
        let extension = if self.caption { 0.43 * body } else { 0.0 };
        let yfade = fade(
            ((self.bounds.top as f64 - y).max(y - bottom - extension)).max(0.0)
                / (0.023 * h as f64),
        );
        let z = self.bounds.x(x);
        let [a, b] = self.shape.edges.each_ref().map(|edge| interpolate(edge, z));
        let dy = a * (1.0 - phase) + b * phase;
        let lean = interpolate(&self.shape.lean, x);
        let dx = lean * (y - (top + bottom) * 0.5).clamp(-0.65 * body, 0.85 * body);
        let edge = (u.min(1.0 - u) / 0.025).min(1.0) * (v.min(1.0 - v) / 0.025).min(1.0);
        [
            dx * xfade * yfade * edge / (w - 1) as f64,
            dy * xfade * yfade * edge / (h - 1) as f64,
        ]
    }
}

fn interpolate(points: &[(f64, f64)], x: f64) -> f64 {
    match points {
        [] => 0.0,
        [(_, y)] => *y,
        p => {
            let i = p.partition_point(|v| v.0 < x).clamp(1, p.len() - 1);
            let [(a, y), (b, z)] = [p[i - 1], p[i]];
            y + (z - y) * ((x - a) / (b - a)).clamp(0.0, 1.0)
        }
    }
}

pub(super) fn detect(gray: &[u8], w: usize, h: usize, header_end: f64) -> Result<Vec<Graphic>> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        (h / 35).max(15) as i32 | 1,
        12.0,
    )?;
    let pixels = ink.data_typed::<u8>()?;
    let (labels, list) = components(&ink)?;
    let logo = banners(&list, labels.data_typed::<i32>()?, w, h);
    let mut joined = Mat::default();
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        Size::new((w / 85).max(7) as i32 | 1, 3),
    )?;
    imgproc::morphology_ex_def(&ink, &mut joined, imgproc::MORPH_CLOSE, &kernel)?;
    let mut graphics: Vec<_> = components(&joined)?
        .1
        .into_iter()
        .filter_map(|(b, _)| {
            if !(w / 10..=w / 3).contains(&b.width)
                || !(h / 95..=h / 28).contains(&b.height)
                || b.bottom() as f64 > header_end * h as f64
                || b.width < 5 * b.height
            {
                return None;
            }
            barcode(b, pixels, gray, w).map(|shape| Graphic {
                bounds: b,
                shape,
                caption: false,
            })
        })
        .collect();
    graphics.extend(logo);
    Ok(graphics)
}

fn components(image: &Mat) -> Result<(Mat, Vec<(Bounds, usize)>)> {
    let (mut labels, mut stats, mut centers) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(image, &mut labels, &mut stats, &mut centers)?;
    let boxes = stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .skip(1)
        .map(|p| {
            (
                Bounds {
                    left: p[0] as usize,
                    top: p[1] as usize,
                    width: p[2] as usize,
                    height: p[3] as usize,
                },
                p[4] as usize,
            )
        })
        .collect();
    Ok((labels, boxes))
}

fn barcode(b: Bounds, ink: &[u8], gray: &[u8], w: usize) -> Option<Shape> {
    let mid = b.top + b.height / 2;
    let column = |x: usize| {
        let mut ys = (b.top..b.bottom()).filter(|&y| ink[y * w + x] != 0);
        let top = ys.next()?;
        let bottom = ys.next_back()?;
        (bottom - top >= b.height * 2 / 3 && ys.count() + 4 >= bottom - top)
            .then_some([top as f64, bottom as f64])
    };
    // Count changes in the stripe pattern. Some narrow gaps disappear in
    // the binary image, but remain visible in grayscale.
    let scan = |x: usize| i32::from(gray[mid * w + x]);
    let changes = (b.left + 2..b.right() - 2)
        .filter(|&x| {
            scan(x - 2) + scan(x + 2) - 2 * scan(x) > 8
                && scan(x) <= scan(x - 1)
                && scan(x) < scan(x + 1)
        })
        .count();
    if changes < 13 {
        return None;
    }
    let edges: Vec<_> = (b.left..b.right())
        .filter_map(|x| column(x).map(|ys| (x, ys)))
        .collect();
    let [a, z] = sample_edges(b, &edges, 0.23);
    let [a, z] = [fit_segments(&a)?, fit_segments(&z)?];
    let center = |p: &[(f64, f64)]| p.iter().map(|s| s.1).sum::<f64>() / p.len() as f64;
    let (top, bottom) = (center(&a), center(&z));
    let lean = stripe_lean(b, gray, w, top, bottom);
    shape([a, z], lean, top, bottom, 1.25)
}

fn stripe_lean(b: Bounds, gray: &[u8], w: usize, top: f64, bottom: f64) -> Vec<(f64, f64)> {
    let gradient =
        |y: usize, x: usize| f64::from(gray[y * w + x + 1]) - f64::from(gray[y * w + x - 1]);
    let sample = |y, x: f64| {
        let k = x.floor() as usize;
        let t = x.fract();
        gradient(y, k) * (1.0 - t) + gradient(y, k + 1) * t
    };
    let mid = ((top + bottom) * 0.5).round() as usize;
    let dy = ((bottom - top) * 0.22).round() as usize;
    let stride = dy.max(3);
    (0..5)
        .filter_map(|i| {
            let x = b.left + (2 * i + 1) * b.width / 10;
            let radius = b.width / 11;
            if x < radius + 12 || x + radius + 12 >= w || mid <= dy + 3 {
                return None;
            }
            let score = |s: f64, direction: f64| {
                let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
                for j in 0..4 {
                    let ya = mid - dy + j;
                    let yb = ya + stride;
                    for x in x - radius..=x + radius {
                        let a = (direction * gradient(ya, x)).max(0.0);
                        let b = (direction * sample(yb, x as f64 + s * stride as f64)).max(0.0);
                        xy += a * b;
                        xx += a * a;
                        yy += b * b;
                    }
                }
                xy / (xx * yy).sqrt().max(1.0)
            };
            let find = |d| {
                (-12..=12)
                    .map(|i| {
                        let s = f64::from(i) * 0.018;
                        (s, score(s, d))
                    })
                    .max_by(|a, b| a.1.total_cmp(&b.1))
            };
            let (a, qa) = find(1.0)?;
            let (z, qz) = find(-1.0)?;
            // Ignore windows without reliably matching light and dark edges.
            (qa.min(qz) > 0.63
                && (a - z).abs() <= 0.067
                && qa + qz > score(0.0, 1.0) + score(0.0, -1.0) + 0.022)
                .then_some((x as f64, 0.5 * (a + z)))
        })
        .collect()
}

fn sample_edges(b: Bounds, edges: &[(usize, [f64; 2])], coverage: f64) -> [Vec<(f64, f64)>; 2] {
    const BINS: usize = 22;
    let mut bins: [Vec<[f64; 2]>; BINS] = std::array::from_fn(|_| Vec::new());
    for &(x, ys) in edges {
        bins[(x - b.left) * BINS / b.width].push(ys);
    }
    let samples = |side: usize| {
        bins.iter()
            .enumerate()
            .filter_map(move |(i, p)| {
                let mut values: Vec<_> = p
                    .iter()
                    .map(|ys| ys[side])
                    .filter(|v| v.is_finite())
                    .collect();
                if (values.len() as f64) < coverage * b.width as f64 / BINS as f64 {
                    return None;
                }
                values.sort_unstable_by(f64::total_cmp);
                Some((
                    2.0 * (i as f64 + 0.5) / BINS as f64 - 1.0,
                    values[values.len() / 2],
                ))
            })
            .collect::<Vec<_>>()
    };
    [samples(0), samples(1)]
}

fn fit_segments(samples: &[(f64, f64)]) -> Option<Vec<(f64, f64)>> {
    if samples.len() < 18 || samples.first()?.0 > -0.84 || samples.last()?.0 < 0.84 {
        return None;
    }
    // A trace must predict the intervening sections of stripe ends. Keep
    // the local shape after this check so opposite bends can be corrected.
    let supported = samples
        .windows(3)
        .filter(|p| {
            let expected = interpolate(&[p[0], p[2]], p[1].0);
            (p[1].1 - expected).abs() <= 2.4
        })
        .count();
    if supported * 10 < (samples.len() - 2) * 9 {
        return None;
    }
    let mut profile = samples.to_vec();
    for (out, window) in profile.iter_mut().skip(1).zip(samples.windows(3)) {
        let estimate = interpolate(&[window[0], window[2]], window[1].0);
        out.1 = 0.76 * out.1 + 0.24 * estimate;
    }
    Some(profile)
}

fn fit(samples: &[(f64, f64)]) -> Option<[f64; 4]> {
    if samples.len() < 15 || samples.first()?.0 > -0.82 || samples.last()?.0 < 0.77 {
        return None;
    }
    let rough = cubic_fit(samples.iter().copied())?;
    let inliers: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&(x, y)| (poly(rough, x) - y).abs() < 2.8)
        .collect();
    if inliers.len() * 5 < samples.len() * 4 {
        return None;
    }
    for parity in 0..2 {
        let c = cubic_fit(inliers.iter().copied().skip(parity).step_by(2))?;
        let n = inliers.iter().skip(1 - parity).step_by(2).count();
        let error = inliers
            .iter()
            .skip(1 - parity)
            .step_by(2)
            .map(|&(x, y)| (poly(c, x) - y).powi(2))
            .sum::<f64>();
        if error > 3.2 * n as f64 {
            return None;
        }
    }
    cubic_fit(inliers.into_iter())
}

fn shape(
    mut edges: [Vec<(f64, f64)>; 2],
    lean: Vec<(f64, f64)>,
    top: f64,
    bottom: f64,
    minimum: f64,
) -> Option<Shape> {
    for (edge, center) in edges.iter_mut().zip([top, bottom]) {
        for (_, y) in edge {
            *y -= center;
        }
    }
    let body = bottom - top;
    let mut peak: f64 = 0.0;
    for i in 0..=32 {
        let x = i as f64 / 16.0 - 1.0;
        let [t, z] = edges.each_ref().map(|edge| interpolate(edge, x));
        if (z - t).abs() > 0.34 * body || t.abs().max(z.abs()) > 0.35 * body {
            return None;
        }
        peak = peak.max(t.abs().max(z.abs()));
    }
    (peak >= minimum || lean.iter().any(|&(_, s)| s.abs() * body > 2.0)).then_some(Shape {
        top,
        bottom,
        edges,
        lean,
    })
}

fn banners(boxes: &[(Bounds, usize)], labels: &[i32], w: usize, h: usize) -> Vec<Graphic> {
    let visible = |id: usize, x: usize, y: usize| labels[y * w + x] == (id + 1) as i32;
    let mut bars: Vec<_> = boxes
        .iter()
        .enumerate()
        .filter_map(|(id, &(b, area))| {
            (b.top < h / 7
                && (h / 28..=h / 11).contains(&b.height)
                && (w / 175..=b.height / 3).contains(&b.width)
                && area > b.width * b.height * 45 / 100)
                .then_some((id, b))
        })
        .collect();
    bars.sort_unstable_by_key(|(_, b)| b.left);

    boxes
        .iter()
        .enumerate()
        .filter_map(|(id, &(banner, area))| {
            if banner.top < h / 40
                || banner.top > h / 7
                || !(w / 9..=w / 3).contains(&banner.width)
                || !(h / 24..=h / 9).contains(&banner.height)
                || area < banner.width * banner.height / 3
            {
                return None;
            }
            let mut group = Vec::new();
            let mut next = banner.left;
            for &(i, b) in bars.iter().rev().filter(|(_, b)| {
                b.left + b.width / 2 < banner.left
                    && b.top > banner.top.saturating_sub(h / 90)
                    && b.top < banner.top + banner.height / 3
                    && b.bottom().abs_diff(banner.bottom()) < banner.height / 5
            }) {
                if b.right() + w / 67 < next {
                    break;
                }
                group.push((i, b));
                next = b.left;
            }
            // The large panel must be corroborated by a row of separate tall
            // strokes. A standalone illustration may intentionally curve.
            if group.len() < 4 || banner.left - next < w / 19 {
                return None;
            }
            let top = group.iter().map(|(_, b)| b.top).sum::<usize>() / group.len();
            let bar_height = group.iter().map(|(_, b)| b.height).sum::<usize>() / group.len();
            let upper = top.saturating_sub(bar_height / 9);
            let lower = (top + bar_height / 10).min(banner.bottom());
            let edge = |i, b: Bounds, x: usize| {
                let first = (b.top.max(upper)..b.bottom().min(lower))
                    .find(|&y| visible(i, x, y) && visible(i, x, y + 3));
                let last = (b.top + b.height / 2..b.bottom())
                    .rev()
                    .find(|&y| visible(i, x, y));
                [
                    first.map_or(f64::NAN, |y| y as f64),
                    last.map_or(f64::NAN, |y| y as f64),
                ]
            };
            let bounds = Bounds {
                left: next,
                width: banner.right() - next,
                ..banner
            };
            let mut edges = Vec::new();
            for &(i, b) in group.iter().rev() {
                for x in b.left..b.right().min(banner.left) {
                    edges.push((x, edge(i, b, x)));
                }
            }
            for x in banner.left..banner.right() {
                edges.push((x, edge(id, banner, x)));
            }
            let samples = sample_edges(bounds, &edges, 0.26);
            let curves = [fit(&samples[0])?, fit(&samples[1])?];
            let top = curves[0][0] + curves[0][2] / 3.0;
            // The independent bars establish the undistorted height. Using the
            // mean of the banner itself would preserve its overall compression.
            let bottom = top + bar_height as f64 - 1.0;
            let mut lean = Vec::new();
            for &(i, b) in group.iter().rev() {
                let span = |y| {
                    let first = (b.left..b.right()).find(|&x| visible(i, x, y))?;
                    let last = (b.left..b.right()).rev().find(|&x| visible(i, x, y))?;
                    Some(0.5 * (first + last) as f64)
                };
                if let Some(s) = measure_lean(b.top + b.height / 7, b.bottom() - b.height / 7, span)
                {
                    lean.push(((b.left + b.width / 2) as f64, s));
                }
            }
            if let Some(s) = measure_lean(
                (top + 0.24 * bar_height as f64) as usize,
                banner.bottom() - bar_height / 6,
                |y| {
                    (banner.right() - banner.width / 9..banner.right())
                        .rev()
                        .find(|&x| visible(id, x, y))
                        .map(|x| x as f64)
                },
            ) {
                lean.push(((banner.right() - 1) as f64, s));
            }
            if let Some(&(i, b)) = group.last() {
                let left_side = |y| {
                    (b.left..b.right())
                        .find(|&x| visible(i, x, y))
                        .map(|x| x as f64)
                };
                if let Some(s) =
                    measure_lean(b.top + b.height / 7, b.bottom() - b.height / 7, left_side)
                {
                    lean.insert(0, (b.left as f64, s));
                }
            }
            let profiles = curves.map(|c| {
                (0..=32)
                    .map(|i| {
                        let x = i as f64 / 16.0 - 1.0;
                        (x, poly(c, x))
                    })
                    .collect()
            });
            let shape = shape(profiles, lean, top, bottom, 3.0)?;
            Some(Graphic {
                bounds,
                shape,
                caption: true,
            })
        })
        .collect()
}

fn measure_lean(start: usize, end: usize, position: impl Fn(usize) -> Option<f64>) -> Option<f64> {
    let samples: Vec<_> = (start..end)
        .step_by(2)
        .filter_map(|y| position(y).map(|x| (y as f64, x)))
        .collect();
    if samples.len() < 10 || samples.len() * 5 < (end - start) * 2 {
        return None;
    }
    let mean = |i: usize| {
        let p = if i == 0 {
            &samples[..samples.len() / 4]
        } else {
            &samples[samples.len() * 3 / 4..]
        };
        let (y, x) = p.iter().fold((0.0, 0.0), |(y, x), &(a, b)| (y + a, x + b));
        (y / p.len() as f64, x / p.len() as f64)
    };
    let ((a, x), (b, z)) = (mean(0), mean(1));
    let slope = (z - x) / (b - a);
    let error = samples
        .iter()
        .map(|&(y, q)| (q - x - slope * (y - a)).abs())
        .sum::<f64>()
        / samples.len() as f64;
    (slope.abs() < 0.23 && error < 1.5).then_some(slope)
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 1600;
    const H: usize = 2400;

    #[test]
    fn aligns_barcode_edges_that_bend_differently() -> Result<()> {
        let draw = |warped: bool| {
            let mut gray = vec![227; W * H];
            for i in 0..31 {
                for x in 180 + i * 10..185 + i * 10 {
                    let t = (x - 180) as f64 / 304.0;
                    let top = if warped {
                        6.0 * (t * std::f64::consts::TAU).sin()
                    } else {
                        0.0
                    };
                    let bottom = if warped { 4.0 * (t - 0.5) } else { 0.0 };
                    let y0 = (395.0 + top).round() as usize;
                    let y1 = (439.0 + bottom).round() as usize;
                    for y in y0..=y1 {
                        gray[y * W + x] = 35;
                    }
                }
            }
            gray
        };
        let graphics = detect(&draw(true), W, H, 0.21)?;
        assert_eq!(graphics.len(), 1);
        let b = &graphics[0];
        let sample = |x: f64, y: f64| {
            b.displacement(x / (W - 1) as f64, y / (H - 1) as f64, W, H)[1] * (H - 1) as f64
        };
        assert!(sample(256.0, b.shape.top) - sample(408.0, b.shape.top) > 10.0);
        assert!(sample(256.0, b.shape.bottom).abs() < 1.8);
        assert!(detect(&draw(false), W, H, 0.21)?.is_empty());
        Ok(())
    }

    #[test]
    fn straightens_a_banner_with_separate_supporting_bars() -> Result<()> {
        let draw = |bars: bool| {
            let mut gray = vec![227; W * H];
            for x in 920..1470 {
                let t = (x - 920) as f64 / 550.0;
                let top = (138.0 + 5.0 * (std::f64::consts::PI * t).sin()).round() as usize;
                let bottom = (272.0 - 28.0 * t.powi(3)).round() as usize;
                let filled = x >= 1080 || (bars && (x - 920) % 27 < 17);
                if filled {
                    for y in top..bottom {
                        let glyph = (1092..1458).contains(&x)
                            && (x - 1092) % 24 < 11
                            && (12..41).contains(&((y - top) % 53))
                            && y < bottom - 6;
                        if !glyph {
                            gray[y * W + x] = 35;
                        }
                    }
                }
            }
            gray
        };
        let graphics = detect(&draw(true), W, H, 0.21)?;
        assert_eq!(graphics.len(), 1);
        let mark = &graphics[0];
        assert!(mark.caption);
        let at = |x: f64| {
            mark.displacement(x / (W - 1) as f64, mark.shape.bottom / (H - 1) as f64, W, H)[1]
                * (H - 1) as f64
        };
        assert!(at(1430.0) - at(950.0) < -19.0);
        assert!(detect(&draw(false), W, H, 0.21)?.is_empty());
        Ok(())
    }
}
