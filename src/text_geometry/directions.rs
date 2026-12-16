//! Integrate directions measured on the print, then verify the same source rows.

use anyhow::{Result, ensure};
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use ort::{session::Session, value::Tensor};

use super::{PrintComparison, PrintEvidence};
use crate::{
    geometry::Grid,
    raster::{Bilinear, unit_position},
};

const STRIDE: usize = 8;
const PREVIEW_EDGE: usize = 1136;
const MIN_ROWS: usize = 6;

pub(crate) fn refine(grid: &Grid, source: &Mat) -> Result<Option<(Grid, PrintComparison)>> {
    let Ok((width, height)) = grid.output_size(PREVIEW_EDGE) else {
        return Ok(None);
    };
    if width.min(height) < 205 {
        return Ok(None);
    }
    let (review_width, review_height) = grid.output_size(900)?;
    let evidence = PrintEvidence::read(grid, source, [review_width, review_height])?;
    if evidence.row_count() < MIN_ROWS {
        return Ok(None);
    }
    let [cols, rows] = [width, height].map(|size| (size + STRIDE / 2) / STRIDE);
    let gray = grid.gray_preview(source, cols * STRIDE, rows * STRIDE)?;
    let prediction = predict(&gray, cols, rows)?;
    let (slopes, confidence) = prediction.split_at(cols * rows);
    let supported = confidence.iter().filter(|&&value| value > 0.3).count();
    if supported * 50 < confidence.len() {
        return Ok(None);
    }
    let offsets = integrate(cols, rows, slopes, confidence)?;
    Ok(offsets
        .into_iter()
        .filter_map(|field| {
            let candidate = field.apply(grid)?;
            let review = evidence.compare(&candidate)?;
            Some((score(&review)?, candidate, review))
        })
        .max_by(|first, second| first.0.total_cmp(&second.0))
        .map(|(_, candidate, review)| (candidate, review)))
}

fn score(review: &PrintComparison) -> Option<f64> {
    let gain = review.before_px - review.after_px;
    (review.matched_rows >= MIN_ROWS
        && review.affected_rows >= 3
        && review.straighter_rows >= 2
        && review.more_bent_rows == 0
        && review.distorted_spacing_rows == 0
        && gain >= 0.085)
        .then(|| gain * (review.affected_rows as f64).sqrt())
}

fn predict(gray: &[u8], cols: usize, rows: usize) -> Result<Vec<f32>> {
    let width = cols * STRIDE;
    let height = rows * STRIDE;
    let values = gray.iter().copied().map(f32::from).collect::<Vec<_>>();
    let input = Mat::new_rows_cols_with_data(height as i32, width as i32, &values)?;
    let mut background = Mat::default();
    imgproc::gaussian_blur_def(&input, &mut background, Size::default(), 3.0)?;
    let ink = background
        .data_typed::<f32>()?
        .iter()
        .zip(&values)
        .map(|(paper, pixel)| ((paper - pixel) / 65.0).clamp(-0.65, 2.1))
        .collect::<Vec<_>>();
    let mut network = Session::builder()?
        .with_intra_threads(1)?
        .commit_from_memory(include_bytes!("../assets/print-tangent.onnx"))?;
    let tensor = Tensor::from_array(([1, 1, height, width], ink))?;
    let output = network.run(ort::inputs![tensor])?;
    let (shape, channels) = output["rows"].try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 2, rows as i64, cols as i64],
        "invalid print direction shape"
    );
    ensure!(
        channels.iter().all(|value| value.is_finite()),
        "nonfinite print direction"
    );
    Ok(channels.to_vec())
}

struct Field {
    cols: usize,
    rows: usize,
    offsets: Vec<f64>,
}

impl Field {
    fn bounded(cols: usize, rows: usize, mut offsets: Vec<f64>) -> Self {
        let gradient = offsets
            .iter()
            .zip(&offsets[cols..])
            .map(|(above, below)| (above - below).abs())
            .fold(0., f64::max);
        let scale = 0.87 * (0.26 / gradient.max(1e-6)).min(1.0) / rows as f64;
        for offset in &mut offsets {
            *offset *= scale;
        }
        Self {
            cols,
            rows,
            offsets,
        }
    }

    fn apply(&self, grid: &Grid) -> Option<Grid> {
        let mut candidate = grid.clone();
        for row in 1..grid.height - 1 {
            let down = unit_position(row, grid.height);
            for col in 0..grid.width {
                let across = unit_position(col, grid.width);
                let position = [
                    across * (self.cols - 1) as f64,
                    down * (self.rows - 1) as f64,
                ];
                let taps = Bilinear::at(position, self.cols, self.rows);
                let adjusted = down + taps.sample(|index| self.offsets[index]);
                if !(0.0..=1.0).contains(&adjusted) {
                    return None;
                }
                candidate.points[row * grid.width + col] = grid.sample(across, adjusted);
            }
        }
        candidate.validate().ok()?;
        Some(candidate)
    }
}

fn smooth(cols: usize, rows: usize, values: &[f32]) -> Result<Vec<f32>> {
    let input = Mat::new_rows_cols_with_data(rows as i32, cols as i32, values)?;
    let mut blurred = Mat::default();
    let kernel =
        |sigma: f64| imgproc::get_gaussian_kernel_def(2 * (4.0 * sigma).round() as i32 + 1, sigma);
    imgproc::sep_filter_2d_def(&input, &mut blurred, -1, &kernel(1.08)?, &kernel(3.8)?)?;
    Ok(blurred.data_typed::<f32>()?.to_vec())
}

/// The direct integral keeps long runs aligned. The regularized solution
/// anchors unsupported stretches to the current mesh across column gaps.
fn integrate(cols: usize, rows: usize, slopes: &[f32], weights: &[f32]) -> Result<[Field; 2]> {
    let mut support = Vec::with_capacity((cols - 1) * rows);
    let mut direction = Vec::with_capacity((cols - 1) * rows);
    for (tilt, quality) in slopes.chunks_exact(cols).zip(weights.chunks_exact(cols)) {
        for (pair, strength) in tilt.windows(2).zip(quality.windows(2)) {
            support.push(0.5 * (strength[0] + strength[1]));
            direction.push(0.5 * (strength[0] * pair[0] + strength[1] * pair[1]));
        }
    }
    let support = smooth(cols - 1, rows, &support)?;
    let direction = smooth(cols - 1, rows, &direction)?;
    let mut local = vec![0.; cols * rows];
    let mut global = local.clone();
    let mut diagonal = vec![0.; cols];
    for row in 1..rows - 1 {
        let edges = row * (cols - 1)..(row + 1) * (cols - 1);
        let weights = &support[edges.clone()];
        let observations = &direction[edges];
        let nodes = row * cols..(row + 1) * cols;
        let short = &mut local[nodes.clone()];
        let long = &mut global[nodes];
        diagonal.fill(0.0013);
        for (col, (&value, &confidence)) in observations.iter().zip(weights).enumerate() {
            let distance = f64::from(value);
            let strength = f64::from(confidence);
            long[col + 1] = long[col] + distance / (strength + 0.075);
            let coupling = strength + 0.058;
            diagonal[col] += coupling;
            let scale = coupling / diagonal[col];
            diagonal[col + 1] += coupling * (1.0 - scale);
            short[col] -= distance;
            short[col + 1] += distance + scale * short[col];
        }
        short[cols - 1] /= diagonal[cols - 1];
        for col in (0..cols - 1).rev() {
            short[col] =
                (short[col] + (f64::from(weights[col]) + 0.058) * short[col + 1]) / diagonal[col];
        }
        let center = long.iter().sum::<f64>() / cols as f64;
        let fade = (16.0 * row.min(rows - 1 - row) as f64 / (rows - 1) as f64).min(1.0);
        for col in 0..cols {
            short[col] *= fade;
            long[col] = (long[col] - center) * fade;
        }
    }
    Ok([global, local].map(|offsets| Field::bounded(cols, rows, offsets)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrects_a_change_in_slope_without_leaving_the_sheet() -> Result<()> {
        let (cols, rows) = (61, 89);
        let slopes = (0..cols * rows)
            .map(|index| if index % cols < cols / 2 { -0.09 } else { 0.09 })
            .collect::<Vec<_>>();
        let weights = vec![1.0; slopes.len()];
        let sheet = Grid {
            width: cols,
            height: rows,
            points: (0..cols * rows)
                .map(|index| [(index % cols) as f64, (index / cols) as f64])
                .collect(),
        };
        let [global, local] = integrate(cols, rows, &slopes, &weights)?;
        let corrected = global.apply(&sheet).unwrap();
        let center = corrected.get(cols / 2, rows / 2)[1];
        for col in [0, cols - 1] {
            let edge = corrected.get(col, rows / 2);
            assert_eq!(edge[0], col as f64);
            assert!(edge[1] - center > 1.8);
        }
        for candidate in [corrected, local.apply(&sheet).unwrap()] {
            for col in 0..cols {
                assert_eq!(candidate.get(col, 0), sheet.get(col, 0));
                assert_eq!(candidate.get(col, rows - 1), sheet.get(col, rows - 1));
            }
            assert!(candidate.validate()? > 0.7);
        }
        for field in integrate(cols, rows, &slopes, &vec![0.0; slopes.len()])? {
            assert!(field.offsets.iter().all(|&offset| offset == 0.0));
        }
        Ok(())
    }

    #[test]
    fn a_gain_in_the_average_cannot_hide_a_damaged_line() {
        let mut review = PrintComparison {
            matched_rows: 12,
            affected_rows: 5,
            straighter_rows: 4,
            more_bent_rows: 0,
            distorted_spacing_rows: 0,
            before_px: 0.7,
            after_px: 0.3,
        };
        assert!(score(&review).is_some());
        review.more_bent_rows = 1;
        assert!(score(&review).is_none());
        review.more_bent_rows = 0;
        review.distorted_spacing_rows = 1;
        assert!(score(&review).is_none());
        review.distorted_spacing_rows = 0;
        review.matched_rows = 5;
        assert!(score(&review).is_none());
    }
}
