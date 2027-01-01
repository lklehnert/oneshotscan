use anyhow::Result;
use opencv::{
    core::{self, Mat, Size},
    imgproc,
    prelude::*,
};

pub(super) struct Letter {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub shape: [f32; 120],
    compact: [f32; 30],
}

pub(super) fn letters(gray: &[u8], [w, h]: [usize; 2]) -> Result<Vec<Letter>> {
    let input = Mat::new_rows_cols_with_data(h as i32, w as i32, gray)?;
    let mut mask = Mat::default();
    imgproc::adaptive_threshold(
        &input,
        &mut mask,
        255.,
        imgproc::ADAPTIVE_THRESH_GAUSSIAN_C,
        imgproc::THRESH_BINARY_INV,
        39,
        13.,
    )?;
    let mut labels = Mat::default();
    let mut stats = Mat::default();
    let mut centers = Mat::default();
    imgproc::connected_components_with_stats_def(&mask, &mut labels, &mut stats, &mut centers)?;
    let mut paper = Mat::default();
    imgproc::gaussian_blur_def(&input, &mut paper, Size::default(), 4.8)?;
    let paper = paper.data_typed::<u8>()?;
    let labels = labels.data_typed::<i32>()?;
    let centers = centers.data_typed::<f64>()?;
    let mut result = Vec::new();
    let mut pixels = Vec::new();
    let mut resized = Mat::default();
    let mut blurred = Mat::default();
    for (id, component) in stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .enumerate()
        .skip(1)
    {
        let [left, top, width, height, area] = <[i32; 5]>::try_from(component).unwrap();
        let aspect = width as f64 / height as f64;
        let fill = area as f64 / (width * height) as f64;
        if !(5..=43).contains(&width)
            || !(7..=46).contains(&height)
            || !(0.28..1.6).contains(&aspect)
            || !(0.16..0.94).contains(&fill)
            || !(0.03..0.97).contains(&(centers[id * 2] / w as f64))
            || !(0.03..0.97).contains(&(centers[id * 2 + 1] / h as f64))
        {
            continue;
        }
        let mut weight = 0.;
        let (mut x, mut y, mut xx, mut yy) = (0., 0., 0., 0.);
        pixels.clear();
        for row in 0..height {
            for col in 0..width {
                let i = (top + row) as usize * w + (left + col) as usize;
                let value = if labels[i] == id as i32 {
                    f64::from(paper[i].saturating_sub(gray[i]))
                } else {
                    0.
                };
                pixels.push(value as f32);
                weight += value;
                x += value * f64::from(col);
                y += value * f64::from(row);
                xx += value * f64::from(col * col);
                yy += value * f64::from(row * row);
            }
        }
        if weight < 100. {
            continue;
        }
        x /= weight;
        y /= weight;
        let sx = (xx / weight - x * x).sqrt();
        let sy = (yy / weight - y * y).sqrt();
        if sx.min(sy) < 1.1 {
            continue;
        }
        let patch = Mat::new_rows_cols_with_data(height, width, &pixels)?;
        imgproc::resize(
            &patch,
            &mut resized,
            Size::new(10, 12),
            0.,
            0.,
            imgproc::INTER_AREA,
        )?;
        imgproc::gaussian_blur_def(&resized, &mut blurred, Size::new(3, 3), 0.65)?;
        let values = blurred.data_typed::<f32>()?;
        let mean = values.iter().sum::<f32>() / 120.;
        let norm = values
            .iter()
            .map(|v| (v - mean).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(0.01);
        let shape = std::array::from_fn(|i| (values[i] - mean) / norm);
        let compact = std::array::from_fn(|i| {
            let j = 20 * (i / 5) + 2 * (i % 5);
            (shape[j] + shape[j + 1] + shape[j + 10] + shape[j + 11]) * 0.5
        });
        result.push(Letter {
            x: f64::from(left) + x,
            y: f64::from(top) + y,
            width: sx,
            height: sy,
            shape,
            compact,
        });
        if result.len() > 5500 {
            return Ok(Vec::new());
        }
    }
    Ok(result)
}

pub(super) fn starts(chars: &[Letter]) -> Result<Vec<(usize, usize)>> {
    let features = chars.iter().flat_map(|ch| ch.compact).collect::<Vec<_>>();
    let descriptors = Mat::new_rows_cols_with_data(chars.len() as i32, 30, &features)?;
    let mut distance = Mat::default();
    let mut index = Mat::default();
    const K: usize = 33;
    core::batch_distance(
        &descriptors,
        &descriptors,
        &mut distance,
        core::CV_32F,
        &mut index,
        core::NORM_L2SQR,
        K as i32,
        &core::no_array(),
        0,
        false,
    )?;
    let mut pairs = Vec::new();
    for (k, (&error, &id)) in distance
        .data_typed::<f32>()?
        .iter()
        .zip(index.data_typed::<i32>()?)
        .enumerate()
    {
        let a = k / K;
        let b = id as usize;
        if a < b && error < 0.32 && (chars[a].x - chars[b].x).hypot(chars[a].y - chars[b].y) > 110.
        {
            pairs.push((a, b));
        }
    }
    Ok(pairs)
}
