//! The model emits four vertical phases per column at stride four. Decode
//! subpixel maxima, then join them using the recent slope of each track.
use super::{Line, Point};
use anyhow::{Result, ensure};
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use ort::{session::Session, value::Tensor};

pub(super) fn detect(
    network: &mut Session,
    gray: &[u8],
    [width, height]: [usize; 2],
) -> Result<(Vec<Line>, Vec<f32>)> {
    let input = gray.iter().copied().map(f32::from).collect::<Vec<_>>();
    let image = Mat::new_rows_cols_with_data(height as i32, width as i32, &input)?;
    let mut blurred = Mat::default();
    imgproc::gaussian_blur_def(&image, &mut blurred, Size::default(), 3.)?;
    let ink = blurred
        .data_typed::<f32>()?
        .iter()
        .zip(&input)
        .map(|(paper, pixel)| paper - pixel)
        .collect::<Vec<_>>();
    let normalized = ink
        .iter()
        .map(|value| (value / 65.).clamp(-0.65, 2.1))
        .collect::<Vec<_>>();
    let tensor = Tensor::from_array(([1, 1, height, width], normalized))?;
    let output = network.run(ort::inputs![tensor])?;
    let (shape, logits) = output["baselines"].try_extract_tensor::<f32>()?;
    ensure!(
        shape[..] == [1, 4, (height / 4) as i64, (width / 4) as i64],
        "invalid baseline dimensions"
    );
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "nonfinite baseline estimate"
    );
    let cols = width / 4;
    let rows = height / 4;
    let mut peaks = vec![Vec::new(); cols];
    for (col, column) in peaks.iter_mut().enumerate() {
        let at = |y: usize| logits[((y % 4) * rows + y / 4) * cols + col];
        let sigmoid = |s: f32| 1. / (1. + (-f64::from(s)).exp());
        for y in 1..height - 1 {
            let center = at(y);
            if center < -0.364 || center <= at(y - 1) || center < at(y + 1) {
                continue;
            }
            let [a, b, c] = [at(y - 1), center, at(y + 1)].map(sigmoid);
            let subpixel = 0.5 * (c - a) / (2. * b - a - c + 1e-6);
            column.push((y as f64 + subpixel, b));
        }
    }
    Ok((connect(&peaks, width, height), ink))
}

pub(super) fn connect(peaks: &[Vec<(f64, f64)>], width: usize, height: usize) -> Vec<Line> {
    let mut active: Vec<Line> = Vec::new();
    let mut complete = Vec::new();
    let mut links = Vec::new();
    let last_y = (height - 1) as f64;
    let last_x = (width - 1) as f64;
    for (col, points) in peaks.iter().enumerate() {
        let u = (col * 4) as f64 / last_x;
        links.clear();
        for (i, line) in active.iter().enumerate() {
            let [x, y] = line.last().unwrap().uv;
            let [start, end] = line[line.len().saturating_sub(4)].uv;
            let dx = (u - x) * last_x / 4.;
            let slope = ((y - end) * last_y / ((x - start) * last_x / 4.).max(1.)).clamp(-1.4, 1.4);
            let predicted = y * last_y + 0.75 * slope * dx;
            for (j, &(pos, _)) in points.iter().enumerate() {
                let error = (pos - predicted).abs() + 0.46 * (dx - 1.);
                if error < 2.85 {
                    links.push((error, i, j));
                }
            }
        }
        links.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut used = vec![false; points.len()];
        let point = |i: usize| Point {
            uv: [u, points[i].0 / last_y],
            confidence: points[i].1,
        };
        for &(_, i, j) in &links {
            if !used[j] && active[i].last().unwrap().uv[0] < u {
                active[i].push(point(j));
                used[j] = true;
            }
        }
        for (j, taken) in used.into_iter().enumerate() {
            if !taken {
                active.push(vec![point(j)]);
            }
        }
        active.retain_mut(|line| {
            let gap = (u - line.last().unwrap().uv[0]) * last_x;
            if gap <= 15.5 {
                return true;
            }
            if line.len() >= 16 {
                complete.push(std::mem::take(line));
            }
            false
        });
    }
    complete.extend(active);
    complete.retain(|line| {
        line.len() >= 16
            && line.iter().map(|p| p.confidence).sum::<f64>() > 0.56 * line.len() as f64
    });
    complete
}
