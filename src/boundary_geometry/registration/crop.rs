use super::{Grid, Mat, SAMPLES, Side, Xy, core, imgproc, median, observe, unit_position};
use opencv::prelude::*;

#[derive(Clone, Copy)]
pub(crate) struct CropEvidence {
    median_loss: f64,
    worst_loss: f64,
    close_count: usize,
    worst_close_count: usize,
}

impl CropEvidence {
    pub(crate) fn eligible(self) -> bool {
        self.median_loss >= 0.60 && 1.0 - self.close_count as f64 / (4 * SAMPLES) as f64 >= 0.12
    }
}

pub(crate) fn crop_evidence(grid: &Grid, source: &Mat) -> anyhow::Result<CropEvidence> {
    let (observed, _, unit) = observe(grid, source)?;
    let close = observed.map(|side| {
        side.iter()
            .flatten()
            .filter(|s| s.offset.abs() < 3.2 * unit)
            .count()
    });
    let losses = observed.map(|side| {
        side.iter()
            .map(|item| {
                item.as_ref()
                    .map_or(9., |s| (s.offset.abs() / unit).min(9.))
            })
            .sum::<f64>()
            / SAMPLES as f64
    });
    Ok(CropEvidence {
        median_loss: median(&losses),
        worst_loss: losses.into_iter().fold(0., f64::max),
        close_count: close.iter().sum(),
        worst_close_count: close.into_iter().min().unwrap_or_default(),
    })
}

// A displaced sheet may stick out beyond the inferred crop. Compare the
// photographic support along both complete perimeters, including the side
// with the least evidence. Dark ink alone is a poor paper boundary.
struct PaperSupport {
    mean: f64,
    weakest: f64,
    fraction: f64,
    close: f64,
}

impl PaperSupport {
    fn prefers(self, alternative: Self) -> bool {
        alternative.weakest >= 0.20
            && alternative.mean > self.mean + 0.035
            && alternative.fraction >= 0.77
            && alternative.fraction > self.fraction + 0.06
            && alternative.close > self.close + 0.06
    }
}

fn paper_support(grid: &Grid, source: &Mat) -> anyhow::Result<PaperSupport> {
    use super::{Bilinear, SIDES, advance, dot, subtract};
    use opencv::core::Vec3f;
    const COUNT: usize = 95;
    let pixels = source.data_typed::<Vec3f>()?;
    let width = source.cols() as usize;
    let height = source.rows() as usize;
    let unit = width.max(height) as f64 / 800.;
    let mut supported = 0;
    let mut close = 0;
    let scores = SIDES.map(|side| {
        let at = |i| {
            let [u, v] = side.coordinates(unit_position(i, COUNT + 4), 0.);
            grid.sample(u, v)
        };
        let mut total = 0.;
        for i in 2..COUNT + 2 {
            let point = at(i);
            let [dx, dy] = subtract(at(i + 1), at(i - 1));
            let normal = [-dy, dx];
            let (_, inward, _) = side.ray(grid, unit_position(i, COUNT + 4));
            let step = dot(normal, inward).signum() * unit / dx.hypot(dy).max(1e-8);
            let profile: [Option<[f64; 3]>; 33] = std::array::from_fn(|j| {
                let taps = Bilinear::at(
                    advance(point, normal, (j as f64 - 16.) * step),
                    width,
                    height,
                );
                taps.inside.then(|| {
                    std::array::from_fn(|c| 255. * taps.sample(|k| f64::from(pixels[k][c])))
                })
            });
            let (best, offset) = transition(&profile);
            total += best;
            if best > 0.2 {
                supported += 1;
                close += usize::from(offset < 3.);
            }
        }
        total / COUNT as f64
    });
    Ok(PaperSupport {
        mean: scores.iter().sum::<f64>() / 4.,
        weakest: scores.into_iter().fold(1., f64::min),
        fraction: supported as f64 / (4 * COUNT) as f64,
        close: close as f64 / (4 * COUNT) as f64,
    })
}

fn subtract_rgb(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}

// A transition is centered between two samples. Require the same colour
// change in a narrow and a wide interval, and favour a light interior.
fn transition(profile: &[Option<[f64; 3]>; 33]) -> (f64, f64) {
    let mut best = 0.;
    let mut offset = 0.;
    for k in 0..24 {
        let (Some(a), Some(b), Some(c), Some(d)) =
            (profile[k], profile[k + 3], profile[k + 6], profile[k + 9])
        else {
            continue;
        };
        // Compare the wide and narrow colour transitions. A thin printed
        // line returns to paper on both sides and has little support.
        let wide = subtract_rgb(d, a);
        let sharp = subtract_rgb(c, b);
        let strength = ((0..3).map(|j| wide[j] * sharp[j]).sum::<f64>() / 3.)
            .max(0.)
            .sqrt();
        let lighter = (0.76 + wide.iter().sum::<f64>() / 420.).clamp(0.25, 1.);
        let paper = (0.6 + (d.iter().sum::<f64>() / 3. - 125.) / 140.).clamp(0.25, 1.);
        let distance = k as f64 - 11.5;
        let score =
            strength / (strength + 28.) * lighter * paper * (-distance * distance / 42.).exp();
        if score > best {
            best = score;
            offset = distance.abs();
        }
    }
    (best, offset)
}

pub(crate) fn review_inner_crop(
    base: &Grid,
    candidate: &Grid,
    source: &Mat,
    before: CropEvidence,
) -> anyhow::Result<bool> {
    let (a, b) = (
        footprint(base, source.size()?)?,
        footprint(candidate, source.size()?)?,
    );
    let relation = overlap(&a, &b)?;
    if !(0.55..=1.01).contains(&relation[0]) || relation[1] < 0.93 {
        return Ok(false);
    }
    let after = crop_evidence(candidate, source)?;
    let support = (after.close_count as f64 - before.close_count as f64) / (4 * SAMPLES) as f64;
    if relation[0] <= 0.90
        && before.median_loss - after.median_loss >= 0.60
        && support >= 0.12
        && after.worst_close_count as f64 / SAMPLES as f64 >= 0.15
        && after.worst_loss <= before.worst_loss + 0.4
    {
        return Ok(true);
    }
    // One protruding sheet can move a corner substantially while changing
    // very little area. Confirm the improved edge alignment directly in RGB.
    // A neighbouring sheet can also present a sharp transition. Allow a
    // near tie in the count of nearby edges when the paper colour and the
    // fraction of supported points both favour the second outline.
    Ok(support >= -0.02 && paper_support(base, source)?.prefers(paper_support(candidate, source)?))
}

pub(crate) fn screen_inner_mask(base: &Grid, proposal: &Mat) -> anyhow::Result<bool> {
    let a = footprint(base, proposal.size()?)?;
    let mut b = Mat::default();
    imgproc::resize(proposal, &mut b, a.size()?, 0., 0., imgproc::INTER_NEAREST)?;
    let [area, contained] = overlap(&a, &b)?;
    let almost_identical = (area - 1.).abs() < 0.003 && contained >= 0.997;
    Ok((0.45..=1.04).contains(&area) && contained >= 0.87 && !almost_identical)
}

fn footprint(grid: &Grid, size: core::Size) -> anyhow::Result<Mat> {
    let scale = (500. / f64::from(size.width.max(size.height))).min(1.0);
    let width = (f64::from(size.width) * scale).ceil() as i32;
    let height = (f64::from(size.height) * scale).ceil() as i32;
    let mut mask = Mat::zeros(height, width, core::CV_8UC1)?.to_mat()?;
    let point = |[u, v]: Xy| {
        let [x, y] = grid.sample(u, v);
        core::Point::new(
            (x * scale).round_ties_even() as i32,
            (y * scale).round_ties_even() as i32,
        )
    };
    let polygon: core::Vector<core::Point> = [Side::Top, Side::Right, Side::Bottom, Side::Left]
        .into_iter()
        .flat_map(|side| {
            (0..181).map(move |i| {
                let t = unit_position(i, 181);
                let asc = matches!(side, Side::Top | Side::Right);
                point(side.coordinates(if asc { t } else { 1. - t }, 0.))
            })
        })
        .collect();
    imgproc::fill_poly_def(
        &mut mask,
        &core::Vector::<core::Vector<core::Point>>::from_iter([polygon]),
        core::Scalar::all(1.0),
    )?;
    Ok(mask)
}

fn overlap(standard: &Mat, candidate: &Mat) -> anyhow::Result<[f64; 2]> {
    let (mut original, mut proposed, mut shared) = (0, 0, 0);
    for (&x, &y) in standard
        .data_typed::<u8>()?
        .iter()
        .zip(candidate.data_typed::<u8>()?)
    {
        original += usize::from(x > 0);
        proposed += usize::from(y > 0);
        shared += usize::from(x > 0 && y > 0);
    }
    Ok([
        proposed as f64 / original.max(1) as f64,
        shared as f64 / proposed.max(1) as f64,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::{Rect, Scalar};

    fn frame(left: f64, top: f64, right: f64, bottom: f64) -> Grid {
        Grid {
            width: 2,
            height: 2,
            points: vec![[left, top], [right, top], [left, bottom], [right, bottom]],
        }
    }

    #[test]
    fn chooses_only_a_smaller_crop_with_independent_edge_support() -> anyhow::Result<()> {
        let mut photo =
            Mat::new_rows_cols_with_default(260, 260, core::CV_32FC3, Scalar::all(0.1))?;
        photo
            .roi_mut(Rect::new(40, 35, 183, 197))?
            .set_to_def(&Scalar::all(0.92))?;
        let original = frame(20.0, 15.0, 239.0, 247.0);
        let true_sheet = frame(39.5, 34.5, 222.5, 231.5);
        let printed_interior = frame(51.0, 45.0, 211.0, 218.0);
        let before = crop_evidence(&original, &photo)?;
        assert!(before.eligible());
        assert!(review_inner_crop(&original, &true_sheet, &photo, before)?);
        assert!(!review_inner_crop(
            &original,
            &printed_interior,
            &photo,
            before
        )?);
        assert!(!crop_evidence(&true_sheet, &photo)?.eligible());
        Ok(())
    }

    #[test]
    fn recovers_one_protruding_corner_with_little_change_in_area() -> anyhow::Result<()> {
        let mut photo =
            Mat::new_rows_cols_with_default(800, 800, core::CV_32FC3, Scalar::all(0.18))?;
        let region = Rect::new(110, 90, 550, 630);
        photo.roi_mut(region)?.set_to_def(&Scalar::all(0.91))?;
        let mut mask = Mat::zeros(800, 800, core::CV_8UC1)?.to_mat()?;
        mask.roi_mut(region)?.set_to_def(&Scalar::all(255.))?;
        let paper = frame(109.5, 89.5, 659.5, 719.5);
        let mut original = paper.clone();
        original.points[3] = [694., 755.];
        let edge = crop_evidence(&original, &photo)?;
        assert!(edge.eligible());
        assert!(screen_inner_mask(&original, &mask)?);
        assert!(review_inner_crop(&original, &paper, &photo, edge)?);
        let print = frame(119.5, 99.5, 649.5, 709.5);
        assert!(!review_inner_crop(&original, &print, &photo, edge)?);
        Ok(())
    }

    #[test]
    fn mask_prescreen_requires_area_and_containment() -> anyhow::Result<()> {
        let original = frame(20.0, 15.0, 239.0, 247.0);
        let mask = |region| -> anyhow::Result<Mat> {
            let mut mask = Mat::zeros(260, 260, core::CV_8UC1)?.to_mat()?;
            mask.roi_mut(region)?.set_to_def(&Scalar::all(255.0))?;
            Ok(mask)
        };
        assert!(screen_inner_mask(
            &original,
            &mask(Rect::new(40, 35, 183, 197))?
        )?);
        assert!(!screen_inner_mask(
            &original,
            &mask(Rect::new(5, 5, 155, 163))?
        )?);
        assert!(!screen_inner_mask(
            &original,
            &mask(Rect::new(90, 85, 55, 74))?
        )?);
        assert!(!screen_inner_mask(
            &original,
            &mask(Rect::new(20, 15, 220, 233))?
        )?);
        Ok(())
    }
}
