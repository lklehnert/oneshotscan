use super::fade;
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

pub(super) struct Bars {
    bounds: [f64; 4],
    slope: f64,
}

impl Bars {
    pub(super) fn displacement(&self, u: f64, v: f64, w: usize, h: usize) -> f64 {
        let [left, top, right, bottom] = self.bounds;
        let x = u * (w - 1) as f64;
        let y = v * (h - 1) as f64;
        let xfade = fade((left - x).max(x - right).max(0.0) / (0.036 * w as f64));
        let yfade = fade((top - y).max(y - bottom).max(0.0) / (0.025 * h as f64));
        self.slope * (x.clamp(left, right) - (left + right) * 0.5) * xfade * yfade / (h - 1) as f64
    }
}

pub(super) fn detect(gray: &[u8], w: usize, h: usize) -> Result<Vec<Bars>> {
    let source = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut ink = Mat::default();
    imgproc::adaptive_threshold(
        &source,
        &mut ink,
        255.0,
        imgproc::ADAPTIVE_THRESH_MEAN_C,
        imgproc::THRESH_BINARY_INV,
        (h / 45).max(15) as i32 | 1,
        13.0,
    )?;
    let kernel = imgproc::get_structuring_element_def(
        imgproc::MORPH_RECT,
        Size::new((w / 85).max(7) as i32 | 1, 3),
    )?;
    let mut joined = Mat::default();
    imgproc::morphology_ex_def(&ink, &mut joined, imgproc::MORPH_CLOSE, &kernel)?;
    let (mut labels, mut stats, mut points) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&joined, &mut labels, &mut stats, &mut points)?;
    let ink = ink.data_typed::<u8>()?;
    let mut result = Vec::new();
    for s in stats.data_typed::<i32>()?.chunks_exact(5).skip(1) {
        let (x, y, width, height) = (s[0] as usize, s[1] as usize, s[2] as usize, s[3] as usize);
        if !(0.10..=0.36).contains(&(width as f64 / w as f64))
            || y + height > h / 4
            || !(0.010..=0.058).contains(&(height as f64 / h as f64))
            || width < 4 * height
        {
            continue;
        }
        let spans: Vec<_> = (x..x + width)
            .map(|x| {
                let present = (y..y + height)
                    .filter(|&y| ink[y * w + x] != 0)
                    .collect::<Vec<_>>();
                let first = *present.first()?;
                let last = *present.last()?;
                (present.len() >= 2 * height / 3 && last - first <= present.len() + 2)
                    .then_some([first as f64, last as f64])
            })
            .collect();

        // Both ends of the independent bars must show the same tilt.
        // A broad graphic or a row of text does not give a series of
        // narrow, continuous strokes with common top and bottom positions.
        let mut edges = Vec::new();
        let mut i = 0;
        for bar in spans.chunk_by(|a, b| a.is_some() == b.is_some()) {
            if bar[0].is_some() && bar.len() <= (width / 9).max(4) {
                let n = bar.len() as f64;
                let [top, bottom] = bar
                    .iter()
                    .flatten()
                    .fold([0.0; 2], |[a, b], [y, z]| [a + y, b + z]);
                edges.push((i as f64 + (n - 1.0) * 0.5, top / n, bottom / n));
            }
            i += bar.len();
        }
        if edges.len() < 12 {
            continue;
        }
        let Some((first, _, _)) = edges.first() else {
            continue;
        };
        let Some((last, _, _)) = edges.last() else {
            continue;
        };
        if last - first < 0.80 * width as f64 {
            continue;
        }
        let slope = |top: bool, use_odd: bool| {
            let mut x = 0.0;
            let mut y = 0.0;
            let mut xx = 0.0;
            let mut xy = 0.0;
            let mut n = 0.0;
            for &(at, a, b) in edges.iter().skip(usize::from(use_odd)).step_by(2) {
                let value = if top { a } else { b };
                x += at;
                y += value;
                xx += at * at;
                xy += at * value;
                n += 1.0;
            }
            (n * xy - x * y) / (n * xx - x * x)
        };
        let estimates = [
            slope(true, false),
            slope(true, true),
            slope(false, false),
            slope(false, true),
        ];
        let mean = estimates.iter().sum::<f64>() / 4.0;
        if (0.012..=0.085).contains(&mean.abs())
            && estimates.iter().all(|s| (s - mean).abs() <= 0.014)
        {
            result.push(Bars {
                bounds: [
                    x as f64,
                    y as f64,
                    (x + width - 1) as f64,
                    (y + height - 1) as f64,
                ],
                slope: mean,
            });
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligns_bar_ends_without_moving_an_isolated_stripe() -> Result<()> {
        let (w, h) = (800, 1200);
        let mut pixels = vec![227; w * h];
        for i in 0..29 {
            let left = 120 + 7 * i;
            let top = 120 + i / 3;
            for dy in 0..24 {
                for dx in 0..(2 + i % 3) {
                    pixels[(top + dy) * w + left + dx] = 50;
                }
            }
        }
        let correction = detect(&pixels, w, h)?;
        assert_eq!(correction.len(), 1);
        assert!(correction[0].slope > 0.035);
        assert_eq!(correction[0].displacement(0.45, 0.35, w, h), 0.0);
        Ok(())
    }
}
