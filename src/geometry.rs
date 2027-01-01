pub(crate) mod aspect;

use anyhow::{Result, ensure};
use opencv::{
    core::{self, Mat, Point, Rect, Scalar, Size, Vec3f, Vector},
    imgproc,
    prelude::*,
};

use crate::{
    models::{GRID_HEIGHT, GRID_WIDTH, GridModel},
    raster::{Bilinear, Xy, inverse_rotation, rotate, unit_position},
};

#[derive(Clone)]
pub struct Grid {
    pub width: usize,
    pub height: usize,
    pub points: Vec<Xy>,
}

impl Grid {
    pub fn get(&self, x: usize, y: usize) -> Xy {
        self.points[y * self.width + x]
    }

    pub fn sample(&self, u: f64, v: f64) -> Xy {
        let xy = [u * (self.width - 1) as f64, v * (self.height - 1) as f64];
        let taps = Bilinear::at(xy, self.width, self.height);
        std::array::from_fn(|c| taps.sample(|i| self.points[i][c]))
    }

    pub(crate) fn gray_preview(
        &self,
        source: &Mat,
        width: usize,
        height: usize,
    ) -> Result<Vec<u8>> {
        let source_size = (source.cols() as usize, source.rows() as usize);
        let pixels = source.data_typed::<Vec3f>()?;
        Ok(self.preview(source_size, width, height, 0, |taps| {
            let value = if taps.inside {
                taps.sample(|index| {
                    let [red, green, blue] = pixels[index].0.map(f64::from);
                    0.299 * red + 0.587 * green + 0.114 * blue
                })
            } else {
                1.0
            };
            (value * 255.0).round() as u8
        }))
    }

    /// Warp a single analysis channel. Each row samples the original grid
    /// independently, with the same coordinates even for a partial preview.
    pub(crate) fn preview(
        &self,
        source_size: (usize, usize),
        width: usize,
        height: usize,
        start: usize,
        pixel: impl Fn(Bilinear) -> u8 + Sync,
    ) -> Vec<u8> {
        let mut output = vec![0; width * (height - start)];
        if output.is_empty() {
            return output;
        }
        let band = crate::raster::band_size(width, height - start);
        // Reuse horizontal coordinates down each column and the pair of
        // grid rows across each line. Keep Grid::sample's multiplication
        // and addition order so a rounding boundary never changes.
        let axis = |i, size, nodes| {
            let pos = unit_position(i, size) * (nodes - 1) as f64;
            let left = pos as usize;
            (left, (left + 1).min(nodes - 1), pos - left as f64)
        };
        let columns: Vec<_> = (0..width).map(|x| axis(x, width, self.width)).collect();
        let grid_row = |y: usize| &self.points[y * self.width..][..self.width];
        crate::raster::parallel_bands(output.chunks_mut(band), |index, rows| {
            let first = start + index * band / width;
            for (dy, row) in rows.chunks_exact_mut(width).enumerate() {
                let (top, bottom, t) = axis(first + dy, height, self.height);
                let (a, b) = (grid_row(top), grid_row(bottom));
                for (out, &(left, right, s)) in row.iter_mut().zip(&columns) {
                    let point = std::array::from_fn(|c| {
                        (1.0 - t) * (1.0 - s) * a[left][c]
                            + (1.0 - t) * s * a[right][c]
                            + t * (1.0 - s) * b[left][c]
                            + t * s * b[right][c]
                    });
                    *out = pixel(Bilinear::at(point, source_size.0, source_size.1));
                }
            }
        });
        output
    }

    /// Source position and local source-space displacement per output pixel.
    pub fn footprint(&self, u: f64, v: f64, width: usize, height: usize) -> (Xy, [Xy; 2]) {
        // Use the last real cell at the far endpoints so its derivatives
        // remain available even though the position lands exactly on a node.
        let x = u * (self.width - 1) as f64;
        let y = v * (self.height - 1) as f64;
        let left = (x as usize).min(self.width - 2);
        let top = (y as usize).min(self.height - 2);
        let (s, t) = (x - left as f64, y - top as f64);
        let a = self.get(left, top);
        let b = self.get(left + 1, top);
        let c = self.get(left, top + 1);
        let d = self.get(left + 1, top + 1);

        let x_step = (self.width - 1) as f64 / (width - 1) as f64;
        let y_step = (self.height - 1) as f64 / (height - 1) as f64;
        let position = std::array::from_fn(|i| {
            a[i] * ((1.0 - t) * (1.0 - s))
                + b[i] * ((1.0 - t) * s)
                + c[i] * (t * (1.0 - s))
                + d[i] * (t * s)
        });
        let dx = std::array::from_fn(|i| ((b[i] - a[i]) * (1.0 - t) + (d[i] - c[i]) * t) * x_step);
        let dy = std::array::from_fn(|i| ((c[i] - a[i]) * (1.0 - s) + (d[i] - b[i]) * s) * y_step);
        (position, [dx, dy])
    }

    pub fn map_points(mut self, transform: impl Fn(Xy) -> Xy) -> Self {
        for xy in &mut self.points {
            *xy = transform(*xy);
        }
        self
    }

    /// Recover the output coordinates of a source point near an existing UV estimate.
    pub(crate) fn unproject(&self, point: Xy, mut uv: Xy, tolerance: f64) -> Option<Xy> {
        for _ in 0..8 {
            let (at, [du, dv]) = self.footprint(uv[0], uv[1], 2, 2);
            let [x, y] = subtract(point, at);
            let det = du[0] * dv[1] - du[1] * dv[0];
            if det <= 1e-7 {
                return None;
            }
            uv[0] = (uv[0] + (x * dv[1] - y * dv[0]) / det).clamp(0.0, 1.0);
            uv[1] = (uv[1] + (du[0] * y - du[1] * x) / det).clamp(0.0, 1.0);
        }
        (distance(point, self.sample(uv[0], uv[1])) <= tolerance).then_some(uv)
    }

    pub fn validate(&self) -> Result<f64> {
        ensure!(
            self.width >= 2 && self.height >= 2,
            "expected at least two grid nodes per axis"
        );
        ensure!(
            self.points.iter().flatten().all(|v| v.is_finite()),
            "nonfinite backward grid"
        );

        let mut minimum = f64::INFINITY;
        for y in 0..self.height - 1 {
            for x in 0..self.width - 1 {
                let a = self.get(x, y);
                let b = self.get(x + 1, y);
                let c = self.get(x, y + 1);
                let d = self.get(x + 1, y + 1);
                for [dx, dy] in [subtract(b, a), subtract(d, c)] {
                    for [ex, ey] in [subtract(c, a), subtract(d, b)] {
                        minimum = minimum.min(dx * ey - dy * ex);
                    }
                }
            }
        }

        ensure!(
            minimum > 1e-8,
            "backward grid has folded, mirrored, or degenerate cells"
        );
        Ok(minimum)
    }

    pub fn output_size(&self, edge: usize) -> Result<(usize, usize)> {
        let horizontal = median(
            (0..self.height)
                .map(|y| {
                    (1..self.width)
                        .map(|x| distance(self.get(x, y), self.get(x - 1, y)))
                        .sum()
                })
                .collect(),
        );
        let vertical = median(
            (0..self.width)
                .map(|x| {
                    (1..self.height)
                        .map(|y| distance(self.get(x, y), self.get(x, y - 1)))
                        .sum()
                })
                .collect(),
        );

        size_for_aspect(edge, horizontal / vertical)
    }
}

fn size_for_aspect(edge: usize, aspect: f64) -> Result<(usize, usize)> {
    ensure!(
        (0.1..=10.0).contains(&aspect),
        "predicted width/height ratio is outside [0.1, 10]"
    );

    let short =
        (((edge - 1) as f64 * aspect.min(1.0 / aspect)).round_ties_even() as usize + 1).max(2);
    Ok(if aspect < 1.0 {
        (short, edge)
    } else {
        (edge, short)
    })
}

pub struct Prediction {
    pub grid: Grid,
    pub rescue_used: bool,
}

pub fn localized(models: &mut GridModel, photo: &Mat, mask: &Mat) -> Result<Prediction> {
    let bounds = framing_box(mask)?;
    let full = Rect::new(0, 0, photo.cols(), photo.rows());
    let (anchor, recovered) = if bounds == full {
        consensus(models, photo, true)?
    } else {
        let crop = photo.roi(bounds)?;
        let place_crop = |(grid, recovered): (Grid, bool)| {
            (
                grid.map_points(|[x, y]| [x + f64::from(bounds.x), y + f64::from(bounds.y)]),
                recovered,
            )
        };
        match consensus(models, &crop, false) {
            Ok(estimate) => place_crop(estimate),
            Err(_) => match consensus(models, photo, false) {
                Ok(estimate) => estimate,
                Err(_) => match consensus(models, &crop, true) {
                    Ok(estimate) => place_crop(estimate),
                    Err(_) => consensus(models, photo, true)?,
                },
            },
        }
    };

    let finish = |grid, rescue_used| {
        let grid = if recovered {
            crate::text_geometry::orient_recovered_grid(grid, photo)?
        } else {
            grid
        };
        Ok(Prediction {
            grid,
            rescue_used: rescue_used || recovered,
        })
    };
    let fallback = |grid| finish(grid, false);
    let Some(before) = agreement(&anchor, mask)? else {
        return fallback(anchor);
    };
    if before.purity >= 0.9 && before.coverage >= 0.9 {
        return fallback(anchor);
    }

    // A few detached mask pixels can enlarge the initial crop enough for
    // the grid model to span the table or a second sheet.
    if before.purity < 0.75
        && let Some(crop) = dominant_crop(mask, bounds)?
        && let Ok((grid, _)) = consensus(models, &photo.roi(crop)?, false)
    {
        let candidate = grid.map_points(|[x, y]| [x + f64::from(crop.x), y + f64::from(crop.y)]);
        if let Some(after) = agreement(&candidate, mask)?
            && after.purity >= 0.90
            && after.coverage >= 0.90
            && after.coverage >= before.coverage - 0.06
            && after.iou >= before.iou + 0.12
        {
            return finish(candidate, true);
        }
    }

    let Some(pose) = oriented_box(mask)? else {
        return fallback(anchor);
    };
    if pose.departure < 10.0 {
        return fallback(anchor);
    }

    let mut analysis = Mat::default();
    imgproc::warp_affine(
        photo,
        &mut analysis,
        &Mat::from_slice_2d(&pose.transform)?,
        Size::new(GRID_WIDTH as i32, GRID_HEIGHT as i32),
        imgproc::INTER_LINEAR | imgproc::WARP_INVERSE_MAP,
        core::BORDER_CONSTANT,
        Scalar::all(0.0),
    )?;

    let Ok((oriented, _)) = consensus(models, &analysis, false) else {
        return fallback(anchor);
    };
    let source = oriented.map_points(|[x, y]| pose.transform.map(|[a, b, c]| a * x + b * y + c));
    let candidate = align_chart(&source, &anchor, false);
    if candidate.validate().is_err() {
        return fallback(anchor);
    }

    let Some(after) = agreement(&candidate, mask)? else {
        return fallback(anchor);
    };
    if after.purity >= 0.98
        && after.coverage >= 0.95
        && after.iou >= before.iou + 0.05
        && after.coverage >= before.coverage - 0.01
    {
        finish(candidate, true)
    } else {
        fallback(anchor)
    }
}

fn framing_box(mask: &Mat) -> Result<Rect> {
    let page = imgproc::bounding_rect(mask)?;
    if page.width == 0 || page.height == 0 {
        return Ok(Rect::new(0, 0, mask.cols(), mask.rows()));
    }

    Ok(padded_box(page, mask.cols(), mask.rows()))
}

fn padded_box(page: Rect, width: i32, height: i32) -> Rect {
    let margin = (0.05 * f64::from(page.width.max(page.height))).round_ties_even() as i32;
    let left = (page.x - margin).max(0);
    let top = (page.y - margin).max(0);
    let right = (page.x + page.width + margin).min(width);
    let bottom = (page.y + page.height + margin).min(height);
    Rect::new(left, top, right - left, bottom - top)
}

fn dominant_crop(mask: &Mat, initial: Rect) -> Result<Option<Rect>> {
    let mut contours = Vector::<Vector<Point>>::new();
    imgproc::find_contours_def(
        mask,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
    )?;
    let mut largest = None;
    let (mut largest_area, mut total) = (0.0, 0.0);
    for contour in contours {
        let area = imgproc::contour_area_def(&contour)?;
        total += area;
        if area > largest_area {
            largest_area = area;
            largest = Some(imgproc::bounding_rect(&contour)?);
        }
    }
    let area = |rect: Rect| f64::from(rect.width) * f64::from(rect.height);
    Ok(largest
        .filter(|_| largest_area >= 0.92 * total)
        .map(|page| padded_box(page, mask.cols(), mask.rows()))
        .filter(|&crop| area(crop) <= 0.80 * area(initial)))
}

fn consensus<T: MatTraitConst + core::ToInputArray>(
    models: &mut GridModel,
    photo: &T,
    recover_invalid: bool,
) -> Result<(Grid, bool)> {
    let anchor = models.predict_grid(photo)?;
    let anchor_error = match anchor.validate() {
        Ok(_) => None,
        Err(error) if recover_invalid => Some(error),
        Err(error) => return Err(error),
    };
    // A bad anchor can still identify the chart in another prediction.
    // Only positive-orientation views can contribute to the recovery.
    let mut valid_views = Vec::new();

    let (w, h) = (photo.cols() as usize, photo.rows() as usize);
    let mut sum = anchor.clone();
    for (turns, mirror) in [(2, false), (0, true), (2, true)] {
        let mut view = Mat::default();
        let flip_code = match (turns, mirror) {
            (2, false) => -1,
            (0, true) => 1,
            (2, true) => 0,
            _ => unreachable!(),
        };
        core::flip(photo, &mut view, flip_code)?;

        let grid = models.predict_grid(&view)?.map_points(|[mut x, y]| {
            if mirror {
                x = (w - 1) as f64 - x;
            }
            inverse_rotation([x, y], w, h, turns)
        });
        let aligned = align_chart(&grid, &anchor, mirror);
        if anchor_error.is_some() && aligned.validate().is_ok() {
            valid_views.push(aligned.clone());
        }
        for (p, q) in sum.points.iter_mut().zip(aligned.points) {
            p[0] += q[0];
            p[1] += q[1];
        }
    }

    if let Some(error) = anchor_error {
        let first = valid_views.first().ok_or(error)?;
        let mut recovered = first.clone();
        let denominator = valid_views.len() as f64;
        for (i, point) in recovered.points.iter_mut().enumerate() {
            *point = std::array::from_fn(|j| {
                valid_views
                    .iter()
                    .map(|view| view.points[i][j])
                    .sum::<f64>()
                    / denominator
            });
        }
        if recovered.validate().is_ok() {
            return Ok((recovered, true));
        }
        return Ok((first.clone(), true));
    }
    let mean = sum.map_points(|[x, y]| [x / 4.0, y / 4.0]);
    Ok((
        if mean.validate().is_ok() {
            mean
        } else {
            anchor
        },
        false,
    ))
}

fn align_chart(grid: &Grid, anchor: &Grid, reflect: bool) -> Grid {
    let mut best = None;
    let mut minimum = f64::INFINITY;
    for turns in 0..4 {
        let mut points = Vec::with_capacity(anchor.points.len());
        for y in 0..anchor.height {
            let v = unit_position(y, anchor.height);
            for x in 0..anchor.width {
                let u = unit_position(x, anchor.width);
                let [u, v] = match turns {
                    0 => [u, v],
                    1 => [1.0 - v, u],
                    2 => [1.0 - u, 1.0 - v],
                    _ => [v, 1.0 - u],
                };

                let u = if reflect { 1.0 - u } else { u };
                points.push(grid.sample(u, v));
            }
        }

        let disagreement = median(
            points
                .iter()
                .zip(&anchor.points)
                .map(|(&p, &q)| distance(p, q))
                .collect(),
        );
        if disagreement < minimum {
            minimum = disagreement;
            best = Some(Grid {
                width: anchor.width,
                height: anchor.height,
                points,
            });
        }
    }
    best.expect("at least one finite chart")
}

struct Agreement {
    purity: f64,
    coverage: f64,
    iou: f64,
}

fn agreement(grid: &Grid, mask: &Mat) -> Result<Option<Agreement>> {
    const EDGE: usize = 256;
    let (w, h) = (mask.cols() as usize, mask.rows() as usize);
    let data = mask.data_typed::<u8>()?;
    let paper = data.iter().filter(|&&v| v > 0).count();
    if paper == 0 {
        return Ok(None);
    }

    let at = |x, y| grid.sample(unit_position(x, EDGE), unit_position(y, EDGE));
    let mut on_paper = 0;
    for y in 0..EDGE {
        for x in 0..EDGE {
            let [sx, sy] = at(x, y);
            let sx = (sx as f32).round_ties_even() as isize;
            let sy = (sy as f32).round_ties_even() as isize;
            if (0..w as isize).contains(&sx)
                && (0..h as isize).contains(&sy)
                && data[sy as usize * w + sx as usize] > 0
            {
                on_paper += 1;
            }
        }
    }

    let last = EDGE - 1;
    let boundary = (0..=last)
        .map(|x| at(x, 0))
        .chain((1..=last).map(|y| at(last, y)))
        .chain((0..last).rev().map(|x| at(x, last)))
        .chain((1..last).rev().map(|y| at(0, y)));
    let polygon: Vector<Point> = boundary
        .map(|[x, y]| Point::new(x.round_ties_even() as i32, y.round_ties_even() as i32))
        .collect();

    let mut footprint = Mat::zeros(mask.rows(), mask.cols(), core::CV_8UC1)?.to_mat()?;
    imgproc::fill_poly_def(
        &mut footprint,
        &Vector::<Vector<Point>>::from_iter([polygon]),
        Scalar::all(255.0),
    )?;
    let (mut intersection, mut union) = (0, 0);
    for (&a, &b) in footprint.data_typed::<u8>()?.iter().zip(data) {
        intersection += usize::from(a > 0 && b > 0);
        union += usize::from(a > 0 || b > 0);
    }

    Ok(Some(Agreement {
        purity: on_paper as f64 / (EDGE * EDGE) as f64,
        coverage: intersection as f64 / paper as f64,
        iou: intersection as f64 / union as f64,
    }))
}

struct Pose {
    transform: [[f64; 3]; 2],
    departure: f64,
}

pub(crate) fn largest_contour(mask: &Mat) -> Result<Option<(Vector<Point>, f64)>> {
    let mut contours = Vector::<Vector<Point>>::new();
    imgproc::find_contours_def(
        mask,
        &mut contours,
        imgproc::RETR_EXTERNAL,
        imgproc::CHAIN_APPROX_SIMPLE,
    )?;
    let mut largest = None;
    let mut largest_area = -1.0;
    for contour in contours {
        let area = imgproc::contour_area_def(&contour)?;
        if area > largest_area {
            largest = Some(contour);
            largest_area = area;
        }
    }

    Ok(largest.map(|contour| (contour, largest_area)))
}

fn oriented_box(mask: &Mat) -> Result<Option<Pose>> {
    let Some((contour, largest_area)) = largest_contour(mask)? else {
        return Ok(None);
    };
    let frame = imgproc::min_area_rect(&contour)?;
    let (a, b) = (f64::from(frame.size.width), f64::from(frame.size.height));
    let area = a * b;
    if a.min(b) < 0.1 * f64::from(mask.rows().min(mask.cols()))
        || area < 0.1 * f64::from(mask.rows()) * f64::from(mask.cols())
        || largest_area / area < 0.65
    {
        return Ok(None);
    }

    let (sin, cos) = f64::from(frame.angle).to_radians().sin_cos();
    let [mut vx, mut vy] = if a >= b { [cos, sin] } else { [-sin, cos] };
    if vy < 0.0 || (vy == 0.0 && vx < 0.0) {
        vx = -vx;
        vy = -vy;
    }

    let width = a.min(b) + 0.1 * a.max(b);
    let height = 1.1 * a.max(b);
    let (wx, hy) = ((GRID_WIDTH - 1) as f64, (GRID_HEIGHT - 1) as f64);
    let center = [f64::from(frame.center.x), f64::from(frame.center.y)];
    let linear = [
        [vy * width / wx, vx * height / hy],
        [-vx * width / wx, vy * height / hy],
    ];
    let transform = std::array::from_fn(|i| {
        let [a, b] = linear[i];
        [a, b, center[i] - (a * wx / 2.0 + b * hy / 2.0)]
    });

    let tilt = vx.atan2(vy).to_degrees().abs();
    Ok(Some(Pose {
        transform,
        departure: tilt.min(90.0 - tilt),
    }))
}

pub fn source_coordinates(
    grid: Grid,
    original: &Mat,
    mask: &Mat,
    turns: usize,
) -> Result<(Grid, Mat)> {
    let grid = grid.map_points(|p| {
        inverse_rotation(p, original.cols() as usize, original.rows() as usize, turns)
    });
    let source_mask = rotate(mask, (4 - turns) % 4)?;
    Ok((grid, source_mask))
}

pub(crate) fn least_squares<const N: usize>(
    rows: &[[f64; N]],
    target: &[f64],
) -> Option<([f64; N], f64)> {
    let design = Mat::from_slice_2d(rows).ok()?;
    let observations =
        Mat::new_rows_cols_with_data(target.len().try_into().ok()?, 1, target).ok()?;
    let mut solution = Mat::default();
    if !core::solve(&design, &observations, &mut solution, core::DECOMP_SVD).ok()? {
        return None;
    }
    let fit = solution.data_typed::<f64>().ok()?.try_into().ok()?;
    let error = rows
        .iter()
        .zip(target)
        .map(|(row, y)| (row.iter().zip(fit).map(|(a, b)| a * b).sum::<f64>() - y).powi(2))
        .sum();
    Some((fit, error))
}

fn subtract([x, y]: Xy, [u, v]: Xy) -> Xy {
    [x - u, y - v]
}

fn distance([x, y]: Xy, [u, v]: Xy) -> f64 {
    ((x - u).powi(2) + (y - v).powi(2)).sqrt()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    (values[(n - 1) / 2] + values[n / 2]) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banded_preview_matches_individual_samples() {
        let grid = Grid {
            width: 3,
            height: 2,
            points: vec![
                [-2., 1.],
                [7.6, -1.],
                [16., 0.3],
                [1., 9.],
                [8., 10.],
                [18., 8.],
            ],
        };
        let pixel = |taps: Bilinear| {
            if taps.inside {
                taps.sample(|i| ((i * 193) % 256) as f64).round() as u8
            } else {
                255
            }
        };
        let (w, h) = (359, 277);
        for start in [0, 29, h - 1, h] {
            let got = grid.preview((17, 11), w, h, start, pixel);
            assert_eq!(got.len(), w * (h - start));
            for (i, &v) in got.iter().enumerate() {
                let point = grid.sample(unit_position(i % w, w), unit_position(start + i / w, h));
                assert_eq!(v, pixel(Bilinear::at(point, 17, 11)));
            }
        }
    }

    #[test]
    fn endpoint_sampling_and_grid_guard() -> Result<()> {
        let mut grid = Grid {
            width: 2,
            height: 2,
            points: vec![[1.0, 2.0], [5.0, 2.0], [1.0, 4.0], [5.0, 4.0]],
        };
        assert_eq!(grid.sample(0.25, 0.5), [2.0, 3.0]);
        assert_eq!(grid.validate()?, 8.0);
        grid.points.swap(2, 3);
        assert!(grid.validate().is_err());
        Ok(())
    }

    #[test]
    fn reframes_detached_noise_without_choosing_between_comparable_sheets() -> Result<()> {
        let mut mask = Mat::zeros(400, 400, core::CV_8UC1)?.to_mat()?;
        let paint = |mask: &mut Mat, rect| {
            imgproc::rectangle(mask, rect, Scalar::all(255.0), -1, imgproc::LINE_8, 0)
        };
        paint(&mut mask, Rect::new(200, 80, 140, 240))?;
        paint(&mut mask, Rect::new(20, 200, 3, 5))?;
        let initial = framing_box(&mask)?;
        assert_eq!(
            dominant_crop(&mask, initial)?,
            Some(Rect::new(188, 68, 164, 264))
        );
        paint(&mut mask, Rect::new(20, 120, 110, 220))?;
        assert_eq!(dominant_crop(&mask, framing_box(&mask)?)?, None);
        Ok(())
    }

    #[test]
    fn footprint_tracks_a_sheared_grid_at_the_far_endpoint() {
        let grid = Grid {
            width: 3,
            height: 2,
            points: vec![
                [1.0, 2.0],
                [5.0, 3.0],
                [11.0, 5.0],
                [2.0, 8.0],
                [6.0, 9.0],
                [14.0, 13.0],
            ],
        };

        let (position, [dx, dy]) = grid.footprint(0.75, 0.5, 5, 5);
        assert_eq!(position, grid.sample(0.75, 0.5));
        assert_eq!(dx, [3.5, 1.5]);
        assert_eq!(dy, [0.5, 1.75]);

        let (end, [dx, dy]) = grid.footprint(1.0, 1.0, 5, 5);
        let left = grid.sample(0.75, 1.0);
        let above = grid.sample(1.0, 0.75);
        assert_eq!(end, [14.0, 13.0]);
        assert_eq!(dx, [end[0] - left[0], end[1] - left[1]]);
        assert_eq!(dy, [end[0] - above[0], end[1] - above[1]]);
    }
}
