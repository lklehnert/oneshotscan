//! Trace thin rules through gaps and crossings. A table needs a group of rows
//! with common ends and at least two separated columns spanning those rows.
use super::{Field, Grid, Line, Resolution, review, tracks};
use anyhow::Result;
use opencv::{
    core::{Mat, Size, ToInputArray},
    imgproc,
    prelude::*,
};

fn spread(image: &impl ToInputArray, width: i32, height: i32) -> Result<Mat> {
    let kernel =
        imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(width, height))?;
    let mut out = Mat::default();
    imgproc::dilate_def(image, &mut out, &kernel)?;
    Ok(out)
}

fn average(image: &Mat, width: i32) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::blur_def(image, &mut out, Size::new(width, 1))?;
    Ok(out)
}

fn endpoints(line: &Line) -> [f64; 2] {
    [line[0].uv[0], line.last().unwrap().uv[0]]
}

// The broadened response bridges gaps. Verify the original samples to avoid
// mistaking dense runs of text or the outline of a solid block for a rule.
fn isolated(line: &Line, gray: &[u8], [w, h]: [usize; 2], min_span: f64) -> bool {
    let [start, end] = endpoints(line);
    let count = line.len() as f64;
    if 4. * count < w as f64 * (0.7 * (end - start)).max(min_span)
        || line.iter().map(|p| p.confidence).sum::<f64>() <= 0.61 * count
    {
        return false;
    }
    let mut measured = 0;
    let mut paper = 0;
    let mut clear = 0;
    for p in line {
        let x = (p.uv[0] * (w - 1) as f64).round() as usize;
        let y = (p.uv[1] * (h - 1) as f64).round() as usize;
        if y < 7 || y + 7 >= h {
            continue;
        }
        let i = y * w + x;
        let darkest = (0..5).map(|k| gray[i + k * w - 2 * w]).min().unwrap();
        let flank = gray[i - 6 * w].min(gray[i + 6 * w]);
        measured += usize::from(flank > darkest.saturating_add(12));
        paper += usize::from(flank >= 135);
        clear += usize::from((3..=6).all(|j| gray[i - j * w].min(gray[i + j * w]) >= 125));
    }
    measured * 2 > line.len() && paper * 5 > 4 * line.len() && clear * 4 > 3 * line.len()
}

fn detect(gray: &[u8], [w, h]: [usize; 2], min_span: f64) -> Result<Vec<Line>> {
    let step = ((h as f64 / 330.).round() as usize).max(2) * w;
    let mut ink = vec![0_f32; w * h];
    for i in step..w * h - step {
        let contrast = gray[i - step].min(gray[i + step]).saturating_sub(gray[i]);
        ink[i] = (f32::from(contrast) / 32.).min(1.);
    }
    let image = Mat::new_rows_cols_with_data(h as i32, w as i32, &ink)?;
    let joined = spread(&image, 9, 1)?;
    let center = average(&joined, 5)?;
    let near = average(&spread(&joined, 1, 3)?, 7)?;
    let far = average(&spread(&joined, 1, 5)?, 17)?;
    let center = center.data_typed::<f32>()?;
    let near = near.data_typed::<f32>()?;
    let far = far.data_typed::<f32>()?;
    let score = |i: usize| {
        let support = (near[i] + far[i]) * 0.5;
        if support < 0.42 {
            0.
        } else {
            f64::from(0.55 * support + 0.45 * center[i])
        }
    };
    let mut peaks = vec![vec![]; w / 4];
    for (column, points) in peaks.iter_mut().enumerate() {
        for y in 2..h - 2 {
            let i = y * w + 4 * column;
            let b = score(i);
            if b <= 0.41 {
                continue;
            }
            let a = score(i - w);
            let c = score(i + w);
            if b > a && b >= c {
                let offset = 0.5 * (c - a) / (2. * b - a - c + 1e-6);
                points.push((y as f64 + offset, b));
            }
        }
    }
    let mut rules = tracks::connect(&peaks, w, h);
    rules.retain(|line| isolated(line, gray, [w, h], min_span));
    Ok(rules)
}

fn similar(a: &Line, b: &Line) -> bool {
    let [left, right] = endpoints(a);
    let [start, end] = endpoints(b);
    (left - start).abs() < 0.095
        && (right - end).abs() < 0.095
        && (a[0].uv[1] - b[0].uv[1]).abs() > 0.012
}

fn center(line: &Line) -> f64 {
    line[line.len() / 2].uv[1]
}

fn crosses(row: &Line, col: &Line) -> bool {
    let [left, right] = endpoints(row);
    let [top, bottom] = endpoints(col);
    (left - 0.055..=right + 0.055).contains(&center(col))
        && (top - 0.035..=bottom + 0.035).contains(&center(row))
}

pub(super) fn table(gray: &[u8], [w, h]: [usize; 2]) -> Result<(Vec<Line>, Vec<Line>)> {
    let rows = detect(gray, [w, h], 0.39)?;
    let supported: Vec<_> = rows
        .iter()
        .map(|a| rows.iter().filter(|b| similar(a, b)).count() >= 3)
        .collect();
    let mut rows: Vec<_> = rows
        .into_iter()
        .zip(supported)
        .filter_map(|(line, keep)| keep.then_some(line))
        .collect();
    if rows.len() < 4 {
        return Ok((vec![], vec![]));
    }
    let mut turned = vec![0; gray.len()];
    for (i, p) in gray.iter().enumerate() {
        turned[(i % w) * h + i / w] = *p;
    }
    let mut columns = detect(&turned, [h, w], 0.26)?;
    columns.retain(|col| rows.iter().filter(|row| crosses(row, col)).count() >= 4);
    rows.retain(|row| {
        let mut left = 1_f64;
        let mut right = 0_f64;
        for col in columns.iter().filter(|col| crosses(row, col)) {
            left = left.min(center(col));
            right = right.max(center(col));
        }
        right - left > 0.14
    });
    // A small isolated table cannot constrain a page-wide correction.
    let wide_rows = rows
        .iter()
        .filter(|row| {
            let [left, right] = endpoints(row);
            right - left > 0.58
        })
        .count();
    if rows.len() < 4 || wide_rows < 3 {
        return Ok((vec![], vec![]));
    }
    Ok((rows, columns))
}

// A barcode can yield a tight cluster of steep, short tracks. Only reject
// it if those tracks also disagree with the independently fitted table.
pub(super) fn reject_bars(lines: &mut Vec<Line>, rows: &[Line], [w, h]: [usize; 2]) -> bool {
    if lines.len() < 3 {
        return false;
    }
    let guide = Field::fit(rows, [w, h], Resolution::Shared);
    let suspect = |line: &Line| {
        let start = line[0].uv;
        let end = line.last().unwrap().uv;
        let width = end[0] - start[0];
        let delta = end[1] - start[1];
        let run = width * w as f64 / h as f64;
        if width >= 0.35 || delta.abs() <= 0.1 * run {
            return None;
        }
        let predicted = guide.offset(end) - guide.offset(start);
        ((delta - predicted).abs() > 0.09 * run).then_some((
            (start[0] + end[0]) * 0.5,
            (start[1] + end[1]) * 0.5,
            delta.signum(),
        ))
    };
    let suspects: Vec<_> = lines.iter().filter_map(suspect).collect();
    let count = lines.len();
    lines.retain(|line| {
        let Some((x, y, dir)) = suspect(line) else {
            return true;
        };
        suspects
            .iter()
            .filter(|&&(u, v, d)| d == dir && (x - u).abs() < 0.14 && (y - v).abs() < 0.12)
            .take(3)
            .count()
            < 3
    });
    count != lines.len()
}

// On sparse or broken rules a fit can straighten each line by squeezing
// neighbouring cells in opposite directions. Compare the displacement
// profiles at the same heights before trusting their shared field.
fn consistent(field: &Field, columns: &[Line]) -> bool {
    let mut profile = [0.; 17];
    let mut total = 0.;
    for col in columns {
        let mut energy = 0.;
        for (i, sum) in profile.iter_mut().enumerate() {
            let shift = field.offset([i as f64 / 16., center(col)]);
            *sum += shift;
            energy += shift * shift;
        }
        total += energy.sqrt();
    }
    let common = profile.iter().map(|x| x * x).sum::<f64>().sqrt();
    common > 0.70 * total
}

pub(super) fn straighten_columns(
    grid: &Grid,
    [w, h]: [usize; 2],
    columns: &[Line],
) -> Option<Grid> {
    let field = Field::fit(columns, [h, w], Resolution::Columns);
    let check = review(None, [h, w], columns, &field);
    if check.movement < 1.2
        || check.gradient >= 0.32
        || check.strong < 2
        || check.residual >= 0.48 * check.original
        || !consistent(&field, columns)
    {
        return None;
    }
    field.compose_axis(grid, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_only_clustered_bar_tracks_inconsistent_with_table() {
        let track = |y: f64, width: f64, slope: f64| -> Line {
            (0..100)
                .map(|i| {
                    let x = width * i as f64 / 99.;
                    super::super::Point {
                        uv: [0.1 + x, y + slope * x],
                        confidence: 1.,
                    }
                })
                .collect()
        };
        let rows: Vec<_> = (3..9).map(|i| track(i as f64 / 10., 0.8, 0.)).collect();
        let mut lines = vec![
            track(0.1, 0.2, 0.2),
            track(0.12, 0.2, 0.2),
            track(0.14, 0.2, 0.2),
            track(0.75, 0.2, 0.2),
            track(0.1, 0.7, 0.2),
            track(0.1, 0.2, -0.2),
        ];
        assert!(reject_bars(&mut lines, &rows, [800, 1000]));
        assert_eq!(lines.len(), 3);
        assert!(!reject_bars(&mut lines, &rows, [800, 1000]));
        let sloped: Vec<_> = (1..9).map(|i| track(i as f64 / 10., 0.8, 0.2)).collect();
        let mut matching: Vec<_> = (3..6).map(|i| track(0.05 * i as f64, 0.2, 0.2)).collect();
        assert!(!reject_bars(&mut matching, &sloped, [800, 1000]));
    }

    #[test]
    fn dotted_rows_need_crossing_columns() -> Result<()> {
        let [w, h] = [768, 1024];
        let mut gray = vec![240; w * h];
        for y in (180..=780).step_by(60) {
            for x in 80..688 {
                if x % 9 < 6 {
                    gray[y * w + x] = 40;
                }
            }
        }
        assert!(table(&gray, [w, h])?.0.is_empty());
        for x in [80, 280, 480, 688] {
            for y in 180..=780 {
                gray[y * w + x] = 40;
            }
        }
        let (rows, columns) = table(&gray, [w, h])?;
        assert_eq!(rows.len(), 11);
        assert_eq!(columns.len(), 4);
        Ok(())
    }

    #[test]
    fn opposite_column_drift_does_not_stretch_cells() {
        let columns: Vec<Line> = [-1., 1.]
            .into_iter()
            .map(|sign| {
                (0..160)
                    .map(|i| {
                        let y = i as f64 / 159.;
                        super::super::Point {
                            uv: [y, 0.5 + sign * (0.25 + 0.025 * y)],
                            confidence: 1.,
                        }
                    })
                    .collect()
            })
            .collect();
        let field = Field::fit(&columns, [1000, 800], Resolution::Columns);
        assert!(!consistent(&field, &columns));
    }

    #[test]
    fn column_field_preserves_height_and_side_boundaries() -> Result<()> {
        let grid = Grid {
            width: 2,
            height: 2,
            points: vec![[0., 0.], [799., 0.], [0., 999.], [799., 999.]],
        };
        let columns: Vec<Line> = (1..=5)
            .map(|i| {
                (20..230)
                    .map(|j| {
                        let y = j as f64 / 250.;
                        super::super::Point {
                            uv: [y, i as f64 / 6. + 0.018 * (y - 0.5)],
                            confidence: 1.,
                        }
                    })
                    .collect()
            })
            .collect();
        let corrected =
            straighten_columns(&grid, [800, 1000], &columns).expect("supported columns");
        corrected.validate()?;
        for y in [0.1, 0.5, 0.9] {
            for x in [0., 1.] {
                let point = corrected.sample(x, y);
                assert!((point[0] - 799. * x).abs() < 1e-6);
            }
            let [u, v] = corrected.sample(0.5, y);
            assert!((v - y * 999.).abs() < 1e-6);
            assert!((u - 799. * (0.5 + 0.018 * (y - 0.5))).abs() < 1.);
        }
        Ok(())
    }
}
