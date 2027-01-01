//! Native camera entry points. Only the original photograph enters the page scanner.
use anyhow::{Result, ensure};
use clap::Parser;
use std::path::Path;

use crate::{
    Args, Output,
    device::Device,
    geometry,
    inference::Network,
    models::{MASK_EDGE, paper_probabilities},
    raster,
};
use opencv::{
    core::{self, Mat, Point, Point2d, Rect, Scalar, Size, Vec4b, Vector},
    imgproc,
    prelude::*,
};

#[cfg(target_os = "android")]
fn page_threads() -> usize {
    std::thread::available_parallelism().map_or(2, |n| n.get().min(5))
}

// Android installs models in versioned directories. Keep only the next
// page's weights while framing, never an input or a predicted mask.
#[cfg(target_os = "android")]
static NEXT_PAGE: std::sync::Mutex<Option<(std::path::PathBuf, Network)>> =
    std::sync::Mutex::new(None);

#[cfg(target_os = "android")]
pub fn prepare_page(directory: Option<&Path>) -> Result<()> {
    let mut slot = NEXT_PAGE.lock().unwrap_or_else(|e| e.into_inner());
    *slot = None;
    if let Some(dir) = directory {
        let path = dir.join("mbd.onnx");
        let network = Network::prepare_mask(&path, page_threads())?;
        *slot = Some((path, network));
    }
    Ok(())
}

#[cfg(target_os = "android")]
pub(crate) fn take_mask(path: &Path) -> Option<Network> {
    let (cached_path, network) = NEXT_PAGE.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    (cached_path == path).then_some(network)
}

pub fn scan_page(photo: &Path, output: &Path, models: &Path) -> Result<()> {
    let mut args = Args::try_parse_from([std::ffi::OsStr::new("oneshotscan"), photo.as_os_str()])?;
    args.output = Some(output.to_owned());
    args.device = Device::Cpu;
    #[cfg(target_os = "android")]
    {
        args.threads = page_threads() as u16;
    }
    args.models = Some(models.to_owned());
    super::run(args, Output::CameraPage)
}

pub struct Preview {
    mask: Network,
}

impl Preview {
    pub fn new() -> Result<Self> {
        opencv::core::set_num_threads(2)?;
        Ok(Self {
            mask: Network::load("foreground-mask.onnx", None, 2, false)?,
        })
    }

    /// Read one borrowed, possibly row-padded camera frame. The result is a closed
    /// perimeter in normalized *buffer* coordinates, before display transforms.
    pub fn outline(
        &mut self,
        pixels: &[u8],
        width: usize,
        height: usize,
        stride: usize,
        bgra: bool,
        clockwise: i32,
    ) -> Result<Vec<f32>> {
        ensure!((2..=16384).contains(&width) && (2..=16384).contains(&height));
        ensure!((4 * width..=131072).contains(&stride) && stride % 4 == 0);
        ensure!(matches!(clockwise, 0 | 90 | 180 | 270));
        // An Android image plane may stop at the last pixel, before the final
        // row's padding. Only this case needs a copy for a rectangular Mat.
        let mut padded;
        let bytes = if let Some(frame) = pixels.get(..stride * height) {
            frame
        } else {
            ensure!(
                pixels.len() >= stride * (height - 1) + width * 4,
                "short frame"
            );
            padded = pixels.to_vec();
            padded.resize(stride * height, 0);
            &padded
        };
        let frame =
            Mat::new_rows_cols_with_bytes::<Vec4b>(height as i32, (stride / 4) as i32, bytes)?;
        let frame = frame.roi(Rect::new(0, 0, width as i32, height as i32))?;
        let mut small = Mat::default();
        let edge = MASK_EDGE as i32;
        imgproc::resize(
            &frame,
            &mut small,
            Size::new(edge, edge),
            0.,
            0.,
            imgproc::INTER_LINEAR,
        )?;
        let mut rgb = Mat::default();
        let code = if bgra {
            imgproc::COLOR_BGRA2RGB
        } else {
            imgproc::COLOR_RGBA2RGB
        };
        imgproc::cvt_color_def(&small, &mut rgb, code)?;
        // Uniform frames during camera startup or exposure changes can still
        // elicit a confident mask even though no boundary is visible.
        let mut contrast = Scalar::default();
        core::mean_std_dev_def(&rgb, &mut core::no_array(), &mut contrast)?;
        if contrast.iter().all(|&value| value < 3.) {
            return Ok(Vec::new());
        }
        let turns = ((360 - clockwise) / 90 % 4) as usize;
        if turns != 0 {
            rgb = raster::rotate(&rgb, turns)?;
        }
        // Compress contrast for the small foreground network. Deep shadows and
        // dark photos on the paper would otherwise split it into several masks.
        let mut toned = Mat::default();
        rgb.convert_to(&mut toned, -1, 0.6, 90.)?;
        let probabilities = paper_probabilities(&mut self.mask, &toned)?;
        let pixels: Vec<_> = probabilities
            .into_iter()
            .map(|p| if p > 0.38 { 255u8 } else { 0 })
            .collect();
        let mask = Mat::new_rows_cols_with_data(edge, edge, &pixels)?;
        let kernel =
            |size| imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(size, size));
        let mut closed = Mat::default();
        imgproc::morphology_ex_def(&mask, &mut closed, imgproc::MORPH_CLOSE, &kernel(19)?)?;
        let mut clean = Mat::default();
        imgproc::morphology_ex_def(&closed, &mut clean, imgproc::MORPH_OPEN, &kernel(5)?)?;
        let perimeter = outline(&clean, &rgb, turns)?;
        let brightness = |p: Point2d| {
            let x = p.x * width as f64 / MASK_EDGE as f64 - 0.5;
            let y = p.y * height as f64 / MASK_EDGE as f64 - 0.5;
            raster::Bilinear::at([x, y], width, height).sample(|index| {
                let offset = index / width * stride + index % width * 4;
                // Symmetric red/blue weights work with both BGRA and RGBA.
                let [a, green, b] = [bytes[offset], bytes[offset + 1], bytes[offset + 2]];
                0.25 * (f64::from(a) + f64::from(b)) + 0.5 * f64::from(green)
            })
        };
        Ok(refine(&perimeter, brightness))
    }
}

// On a well separated sheet the outer brightness step can resolve printed
// rules that the network mistakes for the page edge. Reject backgrounds and
// shadows that change the footprint or introduce long, ragged excursions.
fn paper_rim(rgb: &Mat, predicted: Vector<Point>) -> Result<Vector<Point>> {
    let mut gray = Mat::default();
    imgproc::cvt_color_def(rgb, &mut gray, imgproc::COLOR_RGB2GRAY)?;
    let mut blurred = Mat::default();
    imgproc::gaussian_blur_def(&gray, &mut blurred, Size::new(5, 5), 0.)?;
    let mut bright = Mat::default();
    imgproc::threshold(&blurred, &mut bright, 0., 255., imgproc::THRESH_OTSU)?;
    let kernel = imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(9, 9))?;
    let mut closed = Mat::default();
    imgproc::morphology_ex_def(&bright, &mut closed, imgproc::MORPH_CLOSE, &kernel)?;
    let Some((rim, size)) = geometry::largest_contour(&closed)? else {
        return Ok(predicted);
    };
    let area = imgproc::contour_area_def(&predicted)?;
    if !(0.98..1.10).contains(&(size / area)) || size > 0.97 * rgb.total() as f64 {
        return Ok(predicted);
    }
    let mut path = Vector::<Point>::new();
    imgproc::approx_poly_dp(&rim, &mut path, 0.8, true)?;
    if imgproc::arc_length(&path, true)? > 1.08 * imgproc::arc_length(&predicted, true)? {
        return Ok(predicted);
    }
    let footprint = |points: &Vector<Point>| -> Result<Mat> {
        let mut mask = Mat::zeros(rgb.rows(), rgb.cols(), core::CV_8U)?.to_mat()?;
        imgproc::fill_poly_def(
            &mut mask,
            &Vector::<Vector<Point>>::from_iter([points.clone()]),
            Scalar::all(255.),
        )?;
        Ok(mask)
    };
    let mut difference = Mat::default();
    core::bitwise_xor_def(&footprint(&path)?, &footprint(&predicted)?, &mut difference)?;
    // Keep fine fold tips when the two estimates already agree to subpixel precision.
    let changed = f64::from(core::count_non_zero(&difference)?) / area;
    if (0.005..0.1).contains(&changed) {
        Ok(path)
    } else {
        Ok(predicted)
    }
}

fn outline(mask: &Mat, rgb: &Mat, turns: usize) -> Result<Vec<Point2d>> {
    let Some((contour, area)) = geometry::largest_contour(mask)? else {
        return Ok(Vec::new());
    };
    // Ignore specks and featureless frames. Preserve concavities and fold tips.
    if !(0.04..0.97).contains(&(area / (MASK_EDGE * MASK_EDGE) as f64)) {
        return Ok(Vec::new());
    }
    let mut path = Vector::<Point>::new();
    imgproc::approx_poly_dp(&contour, &mut path, 0.8, true)?;
    // Bridge only deep, narrow incursions into the sheet (e.g. printed bars).
    // Measure the detour along each concavity, keeping the actual curved sides.
    let mut hull = Vector::<i32>::new();
    imgproc::convex_hull(&path, &mut hull, false, false)?;
    let mut indices = hull.to_vec();
    indices.sort_unstable();
    let points = path.as_slice();
    let mut keep = vec![true; points.len()];
    let distance = |a: Point, b: Point| f64::from(a.x - b.x).hypot(f64::from(a.y - b.y));
    for (i, &start) in indices.iter().enumerate() {
        let start = start as usize;
        let end = indices
            .get(i + 1)
            .map_or(indices[0] as usize + points.len(), |&v| v as usize);
        let at = |i: usize| points[i % points.len()];
        let length: f64 = (start..end).map(|j| distance(at(j), at(j + 1))).sum();
        if length > 24.0 && length > 1.48 * distance(at(start), at(end)) {
            for j in start + 1..end {
                keep[j % points.len()] = false;
            }
        }
    }
    let predicted = points
        .iter()
        .zip(keep)
        .filter_map(|(&p, keep)| keep.then_some(p))
        .collect();
    let perimeter = paper_rim(rgb, predicted)?;
    Ok(perimeter
        .iter()
        .map(|p| {
            let [x, y] =
                raster::inverse_rotation([p.x.into(), p.y.into()], MASK_EDGE, MASK_EDGE, turns);
            Point2d::new(x + 0.5, y + 0.5)
        })
        .collect())
}

// Uniform arc length keeps the smoothing radius independent of the number of
// staircase vertices in the mask. Stay within the iOS buffer of 2048 points.
fn sample_perimeter(path: &[Point2d]) -> Vec<Point2d> {
    if path.len() < 3 {
        return Vec::new();
    }
    let segments = path
        .iter()
        .copied()
        .zip(path.iter().copied().cycle().skip(1));
    let length: f64 = segments.clone().map(|(a, b)| (b - a).norm()).sum();
    let count = ((length / 2.0).ceil() as usize).clamp(12, 2048);
    let step = length / count as f64;
    let mut samples = Vec::with_capacity(count);
    let mut start = 0.;
    for (a, b) in segments {
        let distance = (b - a).norm();
        while samples.len() < count && (samples.len() as f64) * step < start + distance {
            let fraction = (samples.len() as f64 * step - start) / distance;
            samples.push(a + (b - a) * fraction);
        }
        start += distance;
    }
    samples
}

// Search a narrow strip in the original analysis buffer, not the thresholded
// mask. The inward normal of an external OpenCV contour is (dy, -dx).
fn refine(path: &[Point2d], brightness: impl Fn(Point2d) -> f64) -> Vec<f32> {
    let samples = sample_perimeter(path);
    let n = samples.len();
    let mut edges = Vec::with_capacity(n);
    for (i, &point) in samples.iter().enumerate() {
        let tangent = samples[(i + 3) % n] - samples[(i + n - 3) % n];
        let normal = Point2d::new(tangent.y, -tangent.x) / tangent.norm().max(1.);
        let mut previous = brightness(point - normal * 3.);
        let mut strength = 0.;
        let mut moment = 0.;
        for k in 1..=12 {
            let offset = k as f64 * 0.5 - 3.;
            let value = brightness(point + normal * offset);
            let weight = (value - previous - 2.).max(0.);
            strength += weight;
            moment += weight * (offset - 0.25);
            previous = value;
        }
        // Attenuate small changes on textured or low-contrast backgrounds.
        edges.push(point + normal * (moment / strength.max(36.)));
    }
    let mut xy = Vec::with_capacity(n * 2);
    for (i, &point) in edges.iter().enumerate() {
        let before = edges[(i + n - 3) % n];
        let after = edges[(i + 3) % n];
        let incoming = point - before;
        let outgoing = after - point;
        // Preserve corners and inward folds. Along straighter spans, suppress
        // the residual mask steps with a symmetric, wraparound filter.
        let cosine = incoming.dot(outgoing) / (incoming.norm() * outgoing.norm()).max(1.);
        let pair = |j| edges[(i + n - j) % n] + edges[(i + j) % n];
        let average = (point * 6. + pair(1) * 5. + pair(2) * 3. + pair(3)) / 24.;
        let smooth = point + (average - point) * ((cosine - 0.4) * 2.).clamp(0., 1.);
        xy.extend([smooth.x, smooth.y].map(|v| (v / MASK_EDGE as f64).clamp(0., 1.) as f32));
    }
    xy
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_agrees_for_padded_bgra_and_rgba_frames() -> Result<()> {
        let photo = raster::decode_photo(include_bytes!(
            "../docs/examples/cross-folded-printout-input.jpg"
        ))?;
        let mut frame = Mat::default();
        imgproc::resize(
            &photo,
            &mut frame,
            Size::new(360, 480),
            0.,
            0.,
            imgproc::INTER_LINEAR,
        )?;
        let mut rgba = Mat::default();
        imgproc::cvt_color_def(&frame, &mut rgba, imgproc::COLOR_RGB2RGBA)?;
        let mut preview = Preview::new()?;
        let expected = preview.outline(rgba.data_bytes()?, 360, 480, 1440, false, 0)?;
        assert!(expected.len() > 8);
        let mut bgra = Vec::new();
        for row in rgba.data_bytes()?.chunks_exact(1440) {
            for p in row.chunks_exact(4) {
                bgra.extend([p[2], p[1], p[0], p[3]]);
            }
            bgra.extend([0; 32]);
        }
        assert_eq!(preview.outline(&bgra, 360, 480, 1472, true, 0)?, expected);
        bgra.truncate(bgra.len() - 32);
        assert_eq!(preview.outline(&bgra, 360, 480, 1472, true, 0)?, expected);
        bgra.pop();
        assert!(preview.outline(&bgra, 360, 480, 1472, true, 0).is_err());
        Ok(())
    }

    #[test]
    fn low_contrast_camera_startup_does_not_draw_a_phantom_sheet() -> Result<()> {
        let mut preview = Preview::new()?;
        for level in [0, 100, 190, 255] {
            let pixels = vec![level; 640 * 480 * 4];
            assert!(
                preview
                    .outline(&pixels, 640, 480, 2560, false, 90)?
                    .is_empty()
            );
        }
        Ok(())
    }

    #[test]
    fn rim_recovers_margin_beyond_print_but_rejects_an_unrelated_patch() -> Result<()> {
        let mut frame = Mat::zeros(448, 448, core::CV_8UC3)?.to_mat()?;
        let predicted = Vector::from_iter([
            Point::new(54, 18),
            Point::new(359, 18),
            Point::new(359, 429),
            Point::new(54, 429),
        ]);
        let margin = Rect::new(54, 18, 330, 412);
        imgproc::rectangle(&mut frame, margin, Scalar::all(235.), -1, 8, 0)?;
        imgproc::rectangle(
            &mut frame,
            Rect::new(360, 40, 9, 350),
            Scalar::all(12.),
            -1,
            8,
            0,
        )?;
        let recovered = paper_rim(&frame, predicted.clone())?;
        assert_eq!(imgproc::bounding_rect(&recovered)?, margin);
        let shifted = raster::rotate(&frame, 2)?;
        let rejected = paper_rim(&shifted, predicted.clone())?;
        assert_eq!(rejected.to_vec(), predicted.to_vec());
        Ok(())
    }

    #[test]
    fn overlay_follows_a_subpixel_edge_between_mask_steps() {
        // A shallow slope quantized into two-pixel stair steps by the mask.
        let edge = |y: f64| 52.3 + 0.06 * y;
        let mut path: Vec<_> = (0..=18)
            .map(|k| {
                let y = 33. + 20. * k as f64;
                Point2d::new((edge(y) / 2.).round() * 2., y)
            })
            .collect();
        path.extend([Point2d::new(390., 393.), Point2d::new(390., 33.)]);
        let xy = refine(&path, |p| {
            40. + 180. * (p.x - edge(p.y) + 0.5).clamp(0., 1.)
        });
        let mut count = 0;
        for pair in xy.chunks_exact(2) {
            let x = f64::from(pair[0]) * MASK_EDGE as f64;
            let y = f64::from(pair[1]) * MASK_EDGE as f64;
            if x < 90. && (50.0..375.0).contains(&y) {
                assert!((x - edge(y)).abs() < 0.12, "edge drift at {x}, {y}");
                count += 1;
            }
        }
        assert!(count > 150);
    }

    #[test]
    fn dense_contour_fits_the_mobile_buffer_even_for_a_long_perimeter() {
        let zigzag: Vec<_> = (0..120)
            .map(|k| Point2d::new(if k % 2 == 0 { 4. } else { 444. }, k as f64 * 3.))
            .collect();
        let xy = refine(&zigzag, |_| 100.);
        assert_eq!(xy.len(), 4096);
        assert!(xy.iter().all(|v| (0.0..=1.0).contains(v)));
        assert!(refine(&[], |_| 100.).is_empty());
    }

    #[test]
    fn live_path_keeps_inward_folds_and_maps_back_to_sensor() -> Result<()> {
        let edge = MASK_EDGE as i32;
        let mut mask = Mat::zeros(edge, edge, core::CV_8U)?.to_mat()?;
        assert!(outline(&mask, &Mat::default(), 0)?.is_empty());
        let points = Vector::from_iter(
            [
                (30, 40),
                (370, 30),
                (321, 160),
                (401, 310),
                (60, 340),
                (81, 170),
            ]
            .map(|(x, y)| Point::new(x, y)),
        );
        imgproc::fill_poly_def(
            &mut mask,
            &Vector::<Vector<Point>>::from_iter([points]),
            Scalar::all(255.),
        )?;
        imgproc::rectangle(
            &mut mask,
            Rect::new(420, 420, 12, 12),
            Scalar::all(255.),
            -1,
            8,
            0,
        )?;
        for turns in 0..4 {
            let rotated = raster::rotate(&mask, turns)?;
            let mut rgb = Mat::default();
            imgproc::cvt_color_def(&rotated, &mut rgb, imgproc::COLOR_GRAY2RGB)?;
            let path = refine(&outline(&rotated, &rgb, turns)?, |_| 0.);
            assert!(path.len() >= 12);
            for [x, y] in [[321., 160.], [81., 170.], [401., 310.]] {
                assert!(
                    path.chunks_exact(2)
                        .any(|p| (p[0] * edge as f32 - x).abs() < 3.
                            && (p[1] * edge as f32 - y).abs() < 3.)
                );
            }
            assert!(path.iter().all(|&v| (0.0..0.92).contains(&v)));
        }
        assert!(
            outline(
                &Mat::new_rows_cols_with_default(edge, edge, core::CV_8U, Scalar::all(255.))?,
                &Mat::default(),
                0
            )?
            .is_empty()
        );
        Ok(())
    }
}
