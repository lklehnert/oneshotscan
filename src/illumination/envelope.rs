//! Exact elliptical closing for a linear RGB image.
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

use super::Rgb;

pub(super) fn close(input: &[Rgb], width: usize, window: usize) -> Result<Vec<Rgb>> {
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_ELLIPSE,
        Size::new(window as i32, window as i32),
    )?;
    // Each half of the ellipse has nested horizontal runs. Read the actual
    // OpenCV rasterization so even the rounding at the ends stays identical.
    let insets: Vec<_> = kernel
        .data_typed::<u8>()?
        .chunks_exact(window)
        .skip(window / 2)
        .map(|row| row.iter().take_while(|&&v| v == 0).count())
        .collect();
    let mut dilated = vec![[0.; 3]; input.len()];
    let mut closed = vec![[0.; 3]; input.len()];
    filter(input, &mut dilated, width, &insets, f32::max);
    filter(&dilated, &mut closed, width, &insets, f32::min);
    // Reuse the dilation buffer for the final median instead of allocating
    // and copying another full resolution RGB image.
    let height = (input.len() / width) as i32;
    {
        let data = Mat::from_slice(closed.as_flattened())?;
        let mat = data.reshape(3, height)?;
        let mut dest = Mat::from_slice_mut(dilated.as_flattened_mut())?;
        let mut filtered = dest.reshape_mut(3, height)?;
        imgproc::median_blur(&mat, &mut filtered, 5)?;
    }
    Ok(dilated)
}

fn filter(
    input: &[Rgb],
    output: &mut [Rgb],
    width: usize,
    insets: &[usize],
    combine: impl Fn(f32, f32) -> f32 + Sync,
) {
    let stride = width * 3;
    let input = input.as_flattened();
    let band = crate::raster::band_size(width, input.len() / stride);
    crate::raster::parallel_bands(output.chunks_mut(band), |index, rows| {
        let first = index * band / width;
        let mut a = vec![0.; stride];
        let mut b = vec![0.; stride];
        let row = |y: usize| &input[y * stride..][..stride];
        for (dy, dest) in rows.chunks_exact_mut(width).enumerate() {
            let y = first + dy;
            a.copy_from_slice(row(y));
            // Grow the central rows before adding the next, narrower pair.
            // Every row ends up widened by exactly its own radius. This costs
            // O(window) comparisons per channel instead of O(window²).
            for distance in 1..insets.len() {
                for _ in insets[distance - 1]..insets[distance] {
                    for c in 0..3 {
                        b[c] = combine(a[c], a[c + 3]);
                        let end = stride - 3 + c;
                        b[end] = combine(a[end - 3], a[end]);
                    }
                    for i in 3..stride - 3 {
                        b[i] = combine(a[i], combine(a[i - 3], a[i + 3]));
                    }
                    std::mem::swap(&mut a, &mut b);
                }
                // A missing row contributes nothing, just like repeating an
                // already included border row for either min or max.
                let above = row(y.saturating_sub(distance));
                let below = row((y + distance).min(input.len() / stride - 1));
                for i in 0..stride {
                    a[i] = combine(a[i], combine(above[i], below[i]));
                }
            }
            dest.as_flattened_mut().copy_from_slice(&a);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core;

    #[test]
    fn closing_matches_opencv_including_border_pixels() -> Result<()> {
        for (width, height, window) in [(5, 6, 7), (43, 36, 15), (127, 79, 31), (323, 241, 43)] {
            let input: Vec<Rgb> = (0..width * height)
                .map(|i| std::array::from_fn(|c| ((i * 73 + c * 29) % 211) as f32 / 210.0))
                .collect();
            let actual = close(&input, width, window)?;
            let data = Mat::from_slice(input.as_flattened())?;
            let mat = data.reshape(3, height as i32)?;
            let kernel = imgproc::get_structuring_element_def(
                imgproc::MORPH_ELLIPSE,
                Size::new(window as i32, window as i32),
            )?;
            let mut closed = Mat::default();
            imgproc::morphology_ex_def(&mat, &mut closed, imgproc::MORPH_CLOSE, &kernel)?;
            let mut expected = Mat::default();
            imgproc::median_blur(&closed, &mut expected, 5)?;
            for (a, b) in actual.iter().zip(expected.data_typed::<core::Vec3f>()?) {
                assert_eq!(*a, b.0);
            }
        }
        Ok(())
    }
}
