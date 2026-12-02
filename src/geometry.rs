use anyhow::{Result, ensure};
use opencv::{
    core::{self, Mat, Point, Rect, Scalar, Size, Vector},
    imgproc,
    prelude::*,
};

use crate::{
    models::{GRID_HEIGHT, GRID_WIDTH, Models},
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

        let aspect = horizontal / vertical;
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
}

pub struct Prediction {
    pub grid: Grid,
    pub rescue_used: bool,
}

pub fn localized(models: &mut Models, photo: &Mat, mask: &Mat) -> Result<Prediction> {
    let bounds = framing_box(mask)?;
    let full = Rect::new(0, 0, photo.cols(), photo.rows());
    let anchor = if bounds == full {
        consensus(models, photo)?
    } else {
        match consensus(models, &photo.roi(bounds)?) {
            Ok(grid) => {
                grid.map_points(|[x, y]| [x + f64::from(bounds.x), y + f64::from(bounds.y)])
            }
            Err(_) => consensus(models, photo)?,
        }
    };

    let fallback = |grid| Prediction {
        grid,
        rescue_used: false,
    };
    let Some(before) = agreement(&anchor, mask)? else {
        return Ok(fallback(anchor));
    };
    if before.purity >= 0.9 && before.coverage >= 0.9 {
        return Ok(fallback(anchor));
    }

    let Some(pose) = oriented_box(mask)? else {
        return Ok(fallback(anchor));
    };
    if pose.departure < 10.0 {
        return Ok(fallback(anchor));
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

    let Ok(oriented) = consensus(models, &analysis) else {
        return Ok(fallback(anchor));
    };
    let source = oriented.map_points(|[x, y]| pose.transform.map(|[a, b, c]| a * x + b * y + c));
    let candidate = align_chart(&source, &anchor, false);
    if candidate.validate().is_err() {
        return Ok(fallback(anchor));
    }

    let Some(after) = agreement(&candidate, mask)? else {
        return Ok(fallback(anchor));
    };
    if after.purity >= 0.98
        && after.coverage >= 0.95
        && after.iou >= before.iou + 0.05
        && after.coverage >= before.coverage - 0.01
    {
        Ok(Prediction {
            grid: candidate,
            rescue_used: true,
        })
    } else {
        Ok(fallback(anchor))
    }
}

fn framing_box(mask: &Mat) -> Result<Rect> {
    let full = Rect::new(0, 0, mask.cols(), mask.rows());
    let page = imgproc::bounding_rect(mask)?;
    if page.width == 0 || page.height == 0 {
        return Ok(full);
    }

    let margin = (0.05 * f64::from(page.width.max(page.height))).round_ties_even() as i32;
    let left = (page.x - margin).max(0);
    let top = (page.y - margin).max(0);
    let right = (page.x + page.width + margin).min(full.width);
    let bottom = (page.y + page.height + margin).min(full.height);
    Ok(Rect::new(left, top, right - left, bottom - top))
}

fn consensus<T: MatTraitConst + core::ToInputArray>(
    models: &mut Models,
    photo: &T,
) -> Result<Grid> {
    let anchor = models.predict_grid(photo)?;
    anchor.validate()?;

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
        for (p, q) in sum.points.iter_mut().zip(aligned.points) {
            p[0] += q[0];
            p[1] += q[1];
        }
    }

    let mean = sum.map_points(|[x, y]| [x / 4.0, y / 4.0]);
    Ok(if mean.validate().is_ok() {
        mean
    } else {
        anchor
    })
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

fn oriented_box(mask: &Mat) -> Result<Option<Pose>> {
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

    let Some(contour) = largest else {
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
