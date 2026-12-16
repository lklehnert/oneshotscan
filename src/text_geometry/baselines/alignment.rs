//! Restore a common baseline pitch only inside long runs of regular print.
//! Use the leading ink edge, rather than the end of a word, to locate the margin.
use super::Line;
use crate::{geometry::Grid, raster::unit_position};
use anyhow::Result;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn run(lines: &[Line]) -> Option<Vec<(f64, f64)>> {
    let mut rows = Vec::new();
    for line in lines {
        let start = line.first()?.uv[0];
        if line.last()?.uv[0] - start < 0.44 {
            continue;
        }
        let y = line.iter().map(|p| p.uv[1]).sum::<f64>() / line.len() as f64;
        rows.push((y, start));
    }
    if rows.len() < 18 {
        return None;
    }
    rows.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let pitch = median(&rows.windows(2).map(|p| p[1].0 - p[0].0).collect::<Vec<_>>());
    let block = rows
        .chunk_by(|a, b| ((b.0 - a.0) - pitch).abs() < 0.18 * pitch)
        .max_by_key(|r| r.len())?;
    (block.len() >= 18 && block.len() * 3 >= lines.len() * 2 && block.last()?.0 - block[0].0 > 0.38)
        .then(|| block.to_vec())
}

fn left_edges(
    rows: &[(f64, f64)],
    gray: &[u8],
    [width, height]: [usize; 2],
    pitch: f64,
) -> Result<Option<Vec<f64>>> {
    let input = Mat::new_rows_cols_with_data(height as i32, width as i32, gray)?;
    let mut background = Mat::default();
    imgproc::gaussian_blur_def(&input, &mut background, Size::default(), 6.)?;
    let paper = background.data_typed::<u8>()?;
    let origin = median(&rows.iter().map(|p| p.1).collect::<Vec<_>>());
    let x0 = (origin * width as f64) as usize;
    let mut starts = Vec::new();
    for &(y, _) in rows {
        let first = ((y - 0.74 * pitch) * height as f64).round() as usize;
        let last = (((y + 0.14 * pitch) * height as f64).round() as usize).min(height);
        let mut energy = vec![0.; width];
        for row in first..last {
            for (col, e) in energy.iter_mut().enumerate() {
                let i = row * width + col;
                *e += f64::from(paper[i].saturating_sub(gray[i]).saturating_sub(9));
            }
        }
        let mut body = energy[x0..x0 + width / 3].to_vec();
        let k = body.len() * 89 / 100;
        let threshold = 0.22 * *body.select_nth_unstable_by(k, f64::total_cmp).1;
        let edge = (x0.saturating_sub(width / 13)..x0 + width / 13)
            .find(|&x| energy[x] > threshold && energy[x + 1] > threshold);
        let Some(x) = edge else { return Ok(None) };
        starts.push(x as f64 / width as f64);
    }
    Ok(Some(starts))
}

fn margin(starts: &[f64]) -> Option<Vec<f64>> {
    let n = starts.len();
    let mut clean = Vec::new();
    let mut outliers = 0;
    for (i, &x) in starts.iter().enumerate() {
        let center = median(&starts[i.saturating_sub(2)..(i + 3).min(n)]);
        if (x - center).abs() > 0.006 {
            clean.push(center);
            outliers += 1;
        } else {
            clean.push(x);
        }
    }
    if outliers * 8 > n {
        return None;
    }
    let mut curve = Vec::new();
    for i in 0..n {
        let mut value = 0.;
        let mut weight = 0.;
        for j in -4isize..=4 {
            let index = i.saturating_add_signed(j).min(n - 1);
            let w = (-0.5 * (j as f64 / 1.15).powi(2)).exp();
            value += clean[index] * w;
            weight += w;
        }
        curve.push(value / weight);
    }
    let center = median(&curve);
    let mut peak = 0_f64;
    for shift in &mut curve {
        *shift -= center;
        peak = peak.max(shift.abs());
    }
    (peak <= 0.028).then_some(curve)
}

pub(super) fn align(
    grid: &Grid,
    source: &Mat,
    dims: [usize; 2],
    lines: &[Line],
) -> Result<Option<Grid>> {
    let Some(rows) = run(lines) else {
        return Ok(None);
    };
    let n = rows.len();
    let mid = (n - 1) as f64 * 0.5;
    let mean = rows.iter().map(|p| p.0).sum::<f64>() / n as f64;
    let slope = rows
        .iter()
        .enumerate()
        .map(|(i, p)| (p.0 - mean) * (i as f64 - mid))
        .sum::<f64>();
    let pitch = slope / (0..n).map(|i| (i as f64 - mid).powi(2)).sum::<f64>();
    if pitch * (dims[1] as f64) < 7.
        || rows
            .windows(2)
            .any(|p| ((p[1].0 - p[0].0) / pitch - 1.).abs() > 0.14)
    {
        return Ok(None);
    }
    let target = |i: usize| mean + (i as f64 - mid) * pitch;
    if target(0) < 0.035 || target(n - 1) > 0.965 {
        return Ok(None);
    }
    let max_shift = rows
        .iter()
        .enumerate()
        .map(|(i, p)| (p.0 - target(i)).abs())
        .fold(0., f64::max);
    if max_shift > 0.016 {
        return Ok(None);
    }
    let size = dims.map(|n| 2 * n);
    let gray = grid.gray_preview(source, size[0], size[1])?;
    let Some(starts) = left_edges(&rows, &gray, size, pitch)? else {
        return Ok(None);
    };
    let Some(x_shift) = margin(&starts) else {
        return Ok(None);
    };
    let mut anchors = vec![(0., 0., 0.)];
    for (i, (&shift, row)) in x_shift.iter().zip(&rows).enumerate() {
        anchors.push((target(i), shift, row.0));
    }
    anchors.push((1., 0., 1.));
    let mut candidate = grid.clone();
    for row in 1..grid.height - 1 {
        let y = unit_position(row, grid.height);
        let k = anchors.partition_point(|a| a.0 < y);
        let (a, b) = (anchors[k - 1], anchors[k]);
        let frac = (y - a.0) / (b.0 - a.0);
        let delta = a.1 + (b.1 - a.1) * frac;
        let v = a.2 + (b.2 - a.2) * frac;
        for col in 0..grid.width {
            let x = unit_position(col, grid.width);
            let taper = (x.min(1. - x) / 0.085).min(1.);
            candidate.points[row * grid.width + col] = grid.sample(x + delta * taper, v);
        }
    }
    Ok(candidate.validate().ok().map(|_| candidate))
}
