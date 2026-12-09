use super::{Baseline, Row, outer_row};
use crate::text_geometry::{cubic_fit, poly};
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

pub(super) fn measure(gray: &[u8], w: usize, h: usize) -> Result<(Vec<Row>, Vec<Baseline>)> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        (h / 51).max(15) as i32 | 1,
        10.0,
    )?;
    let text = text_seeds(&ink, w, h, w / 10, outer_row)?;
    let kernel = |x, y| imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(x, y));
    let mut strokes = Mat::default();
    imgproc::morphology_ex_def(
        &ink,
        &mut strokes,
        imgproc::MORPH_OPEN,
        &kernel((w / 85).max(13) as i32 | 1, 1)?,
    )?;
    let mut joined = Mat::default();
    imgproc::morphology_ex_def(
        &strokes,
        &mut joined,
        imgproc::MORPH_CLOSE,
        &kernel((w / 95).max(9) as i32 | 1, 3)?,
    )?;
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centers = Mat::default();
    imgproc::connected_components_with_stats_def(&joined, &mut labels, &mut stats, &mut centers)?;
    let labels = labels.data_typed::<i32>()?;
    let strokes = strokes.data_typed::<u8>()?;

    let mut rows = Vec::new();
    for (id, s) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let [left, top, width, height, _] = std::array::from_fn(|i| s[i] as usize);
        // Only use underlines in the address area beside the header frame.
        if !(h * 15 / 100..h * 42 / 100).contains(&top)
            || left + width > w * 52 / 100
            || width < w / 10
            || height > h / 60
        {
            continue;
        }
        let samples: Vec<_> = (0..width)
            .step_by(4)
            .filter_map(|x| {
                let col = left + x;
                let bottom = (top..top + height).rev().find(|&y| {
                    let i = y * w + col;
                    labels[i] == id as i32 && strokes[i] != 0
                })?;
                Some((2.0 * x as f64 / (width - 1) as f64 - 1.0, bottom as f64))
            })
            .collect();
        if samples.len() * 5 < width {
            continue;
        }
        if let Some((mean, offsets)) = shape(&samples, h) {
            rows.push(Row {
                y: mean / (h - 1) as f64,
                left: left as f64 / (w - 1) as f64,
                right: (left + width - 1) as f64 / (w - 1) as f64,
                offsets,
            });
        }
    }
    Ok((rows, text))
}

fn shape(samples: &[(f64, f64)], h: usize) -> Option<(f64, Vec<f64>)> {
    let rough = cubic_fit(samples.iter().copied())?;
    let inliers: Vec<_> = samples
        .iter()
        .copied()
        .filter(|&(x, y)| (y - poly(rough, x)).abs() <= 2.2)
        .collect();
    if inliers.len() * 5 < samples.len() * 4
        || inliers.first()?.0 > -0.85
        || inliers.last()?.0 < 0.85
    {
        return None;
    }
    let curve = cubic_fit(inliers.iter().copied())?;
    let mean = curve[0] + curve[2] / 3.0;
    for parity in 0..2 {
        let fitted = cubic_fit(inliers.iter().copied().skip(parity).step_by(2))?;
        let (mut original, mut residual) = (0.0, 0.0);
        for &(x, y) in inliers.iter().skip(1 - parity).step_by(2) {
            original += (y - mean).powi(2);
            residual += (y - poly(fitted, x)).powi(2);
        }
        if residual >= 0.38 * original {
            return None;
        }
    }
    let offsets: Vec<_> = (0..=24)
        .map(|x| (poly(curve, x as f64 / 12.0 - 1.0) - mean) / (h - 1) as f64)
        .collect();
    let peak = offsets.iter().map(|d| d.abs()).fold(0.0, f64::max);
    (0.00085..=0.010).contains(&peak).then_some((mean, offsets))
}

// In small or blurry type several touching glyphs can form one component.
// Horizontal closing connects words, giving the tracker a second way to
// find a row without estimating individual glyph boxes.
pub(super) fn text_seeds(
    ink: &Mat,
    w: usize,
    h: usize,
    minimum_width: usize,
    eligible: impl Fn(f64, f64) -> bool,
) -> Result<Vec<Baseline>> {
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        Size::new((w / 65).max(13) as i32 | 1, 3),
    )?;
    let mut joined = Mat::default();
    imgproc::morphology_ex_def(ink, &mut joined, imgproc::MORPH_CLOSE, &kernel)?;
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centers = Mat::default();
    imgproc::connected_components_with_stats_def(&joined, &mut labels, &mut stats, &mut centers)?;
    let labels = labels.data_typed::<i32>()?;
    let ink = ink.data_typed::<u8>()?;

    let mut lines = Vec::new();
    for (id, s) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let [left, top, width, height, area] = std::array::from_fn(|i| s[i] as usize);
        let x = left as f64 / (w - 1) as f64;
        let y = (top + height) as f64 / (h - 1) as f64;
        if !eligible(x, y)
            || width < minimum_width
            || !(h / 188..=h / 61).contains(&height)
            || area < width * height / 3
        {
            continue;
        }
        let mut points = Vec::new();
        const BINS: usize = 16;
        for i in 0..BINS {
            let start = left + width * i / BINS;
            let end = left + width * (i + 1) / BINS;
            let mut rows = Vec::new();
            for y in top..top + height {
                for col in start..end {
                    let p = y * w + col;
                    if labels[p] == id as i32 && ink[p] != 0 {
                        rows.push(y);
                    }
                }
            }
            if rows.len() >= 3 * (end - start) {
                let x = 2.0 * (i as f64 + 0.5) / BINS as f64 - 1.0;
                points.push((x, rows[rows.len() * 9 / 10] as f64));
            }
        }
        if points.len() < 12 {
            continue;
        }
        if let Some(mut curve) = cubic_fit(points.into_iter()) {
            let mean = curve[0] + curve[2] / 3.0;
            curve[0] -= mean;
            lines.push(Baseline {
                left: x,
                right: (left + width - 1) as f64 / (w - 1) as f64,
                y: mean / (h - 1) as f64,
                curve: curve.map(|d| d / (h - 1) as f64),
            });
        }
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn traces_the_underline_beneath_touching_letters() -> Result<()> {
        let (w, h) = (800, 1200);
        let mut gray = vec![227; w * h];
        for x in 112..374 {
            let t = (x - 112) as f64 / 261.0;
            let y = (247.0 + 13.0 * (t - 0.4).powi(2) - 6.0 * t).round() as usize;
            gray[y * w + x] = 45;
            gray[(y - 1) * w + x] = 45;
            if x % 9 < 5 {
                for j in y - 10..y - 1 {
                    gray[j * w + x] = 45;
                }
            }
        }
        let (rules, _) = measure(&gray, w, h)?;
        assert_eq!(rules.len(), 1);
        let line = &rules[0];
        let at = |t| line.offset(line.left + t * (line.right - line.left)) * (h - 1) as f64;
        assert!(at(0.0) - at(0.65) > 4.5);
        assert!(at(1.0) - at(0.65) > 0.8);
        Ok(())
    }
}
