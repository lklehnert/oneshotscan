//! Trace printed baselines and fit residual displacements in page coordinates.
//! Each row can have its own height. Width comes from matching short sequences
//! of glyphs, independently of the shape or spacing of the detected rows.

mod alignment;
mod field;
mod intervals;
mod rules;
mod tracks;
mod trend;
use crate::{
    geometry::Grid,
    raster::{Bilinear, Xy},
};
use anyhow::Result;
use field::{Field, Resolution};
use opencv::core::Mat;
use ort::session::Session;
use serde::Serialize;

struct Point {
    uv: Xy,
    confidence: f64,
}
type Line = Vec<Point>;

#[derive(Default, Serialize)]
struct Review {
    lines: usize,
    long: usize,
    wide: usize,
    strong: usize,
    better: usize,
    worse: usize,
    movement: f64,
    gain: f64,
    gradient: f64,
    residual: f64,
    original: f64,
}

/// Measure concentration of ink between the network sampling columns.
fn contrast(ink: &[f32], [width, height]: [usize; 2], line: &Line, field: Option<&Field>) -> f64 {
    let shift = |point: &Point| field.map_or(0., |f| f.offset(point.uv));
    let center = line.iter().map(|p| p.uv[1] - shift(p)).sum::<f64>() / line.len() as f64;
    let mut profile = [0.; 11];
    for p in line {
        let x = p.uv[0] * (width - 1) as f64 + 2.;
        let y = (center + shift(p)) * (height - 1) as f64;
        for (i, total) in profile.iter_mut().enumerate() {
            let taps = Bilinear::at([x, y + i as f64 - 7.], width, height);
            if taps.inside {
                *total += taps.sample(|j| f64::from(ink[j])).max(0.);
            }
        }
    }
    let mean = profile.iter().sum::<f64>() / profile.len() as f64;
    profile.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
        / (profile.len() * line.len().pow(2)) as f64
}

fn review(ink: Option<&[f32]>, dims: [usize; 2], lines: &[Line], field: &Field) -> Review {
    let mut result = Review {
        lines: lines.len(),
        gradient: field.gradient(),
        ..Review::default()
    };
    let mut old = 0.;
    let mut new = 0.;
    for line in lines {
        let span = line.last().unwrap().uv[0] - line[0].uv[0];
        result.long += usize::from(span > 0.4);
        result.wide += usize::from(span > 0.58);
        let avg = line.iter().map(|p| field.offset(p.uv)).sum::<f64>() / line.len() as f64;
        let variance = line
            .iter()
            .map(|p| ((field.offset(p.uv) - avg) * (dims[1] - 1) as f64).powi(2))
            .sum::<f64>()
            / line.len() as f64;
        result.strong += usize::from(variance > 0.35 * 0.35);
        result.movement += variance;
        for corrected in [true, false] {
            let value = |p: &Point| p.uv[1] - if corrected { field.offset(p.uv) } else { 0. };
            let center = line.iter().map(value).sum::<f64>() / line.len() as f64;
            let error = line
                .iter()
                .map(|p| ((value(p) - center) * (dims[1] - 1) as f64).powi(2))
                .sum::<f64>()
                / line.len() as f64;
            if corrected {
                result.residual += error;
            } else {
                result.original += error;
            }
        }
        let Some(ink) = ink else {
            continue;
        };
        let before = contrast(ink, dims, line, None);
        let after = contrast(ink, dims, line, Some(field));
        old += before;
        new += after;
        result.better += usize::from(after > before);
        result.worse += usize::from(after < 0.88 * before);
    }
    result.movement = (result.movement / lines.len() as f64).sqrt();
    result.residual = (result.residual / lines.len() as f64).sqrt();
    result.original = (result.original / lines.len() as f64).sqrt();
    result.gain = (new - old) / (old + lines.len() as f64);
    result
}

#[derive(Serialize)]
pub(crate) struct BaselineCorrection {
    vertical: &'static str,
    width: &'static str,
    aligned: bool,
    filtered_bars: bool,
    review: Option<Review>,
    stretch: Option<intervals::stretch::Review>,
}

fn qualify(check: &Review) -> bool {
    check.movement >= 0.23
        && check.strong >= 3
        && check.gain >= 0.027
        && check.better * 100 >= 48 * check.lines
        && check.worse * 7 <= check.lines
        && check.gradient < 0.44
}

fn vertical(
    grid: &Grid,
    source: &Mat,
    dims: [usize; 2],
    network: &mut Session,
    lines: &[Line],
    ink: &[f32],
    decision: &mut BaselineCorrection,
) -> Result<Option<Grid>> {
    let shared = Field::fit(lines, dims, Resolution::Shared);
    let evidence = review(Some(ink), dims, lines, &shared);
    let uniform = evidence.wide >= 16 && evidence.wide * 2 >= lines.len();
    let qualified = qualify(&evidence)
        || (uniform
            && evidence.better * 3 >= lines.len() * 2
            && evidence.worse * 12 <= lines.len()
            && evidence.movement >= 0.18
            && evidence.gain >= 0.02
            && evidence.gradient < 0.25);
    let wide = evidence.wide;
    let long = evidence.long;
    let gain = evidence.gain;
    let original = evidence.original;
    decision.review = Some(evidence);
    if !qualified {
        return Ok(None);
    }
    if let Some(trend) = trend::estimate(lines) {
        let check = review(Some(ink), dims, lines, &trend);
        if check.residual < 0.16 * original
            && check.gain > 0.72 * gain
            && let Some(candidate) = trend.compose(grid)
        {
            decision.vertical = "trend";
            return Ok(Some(candidate));
        }
    }
    let repeated = wide * 10 >= lines.len() * 3;
    let dense = wide * 2 >= lines.len() && wide >= 10 && original < 3.;
    let Some(mut updated) = shared.compose(grid) else {
        return Ok(None);
    };
    let mut use_detail = dense;
    if !repeated {
        use_detail = super::PrintEvidence::read(grid, source, dims)?
            .compare(&updated)
            .is_some_and(|r| r.straighter_rows >= 3 && r.more_bent_rows * 6 <= r.straighter_rows);
        if !use_detail && long == 0 && (lines.len() < 18 || gain < 0.1) {
            return Ok(None);
        }
    }
    decision.vertical = "shared";
    if use_detail {
        let local = Field::fit(lines, dims, Resolution::Detail);
        let check = review(Some(ink), dims, lines, &local);
        if check.gain > 0.95 * gain
            && check.gradient < 0.32
            && let Some(candidate) = local.compose(grid)
        {
            decision.vertical = "detail";
            updated = candidate;
        }
    }
    if repeated && !decision.filtered_bars {
        let gray = updated.gray_preview(source, dims[0], dims[1])?;
        let (more, ink) = tracks::detect(network, &gray, dims)?;
        if more.len() >= 6 {
            let fine = Field::fit(&more, dims, Resolution::Detail);
            let check = review(Some(&ink), dims, &more, &fine);
            if check.gain > 0.
                && check.gradient < 0.25
                && let Some(candidate) = fine.compose(&updated)
            {
                updated = candidate;
                decision.vertical = if decision.vertical == "detail" {
                    "detail-twice"
                } else {
                    "shared-detail"
                };
            }
        }
    }
    Ok(Some(updated))
}

pub(crate) fn refine(
    grid: &Grid,
    source: &Mat,
    size: [usize; 2],
) -> Result<Option<(Grid, BaselineCorrection)>> {
    let preview = |columns: f64| {
        size.map(|n| {
            let scaled = n as f64 * columns / size[0].max(size[1]) as f64;
            (scaled.round() as usize).max(1) * 4
        })
    };
    let dims = preview(284.);
    if dims[0].min(dims[1]) < 204 {
        return Ok(None);
    }
    let mut network = Session::builder()?
        .with_intra_threads(1)?
        .commit_from_memory(include_bytes!("../assets/baselines.onnx"))?;
    let mut decision = BaselineCorrection {
        vertical: "none",
        width: "none",
        aligned: false,
        filtered_bars: false,
        review: None,
        stretch: None,
    };
    let gray = grid.gray_preview(source, dims[0], dims[1])?;
    let (mut lines, ink) = tracks::detect(&mut network, &gray, dims)?;
    let (rows, columns) = rules::table(&gray, dims)?;
    if !rows.is_empty() {
        decision.filtered_bars = rules::reject_bars(&mut lines, &rows, dims);
    }
    // Table rules constrain the grid, but don't establish that there is
    // enough printed text to measure character widths.
    let enough_text = lines.len() >= 6;
    if !enough_text && columns.is_empty() {
        return Ok(None);
    }
    lines.extend(rows);
    let mut result = vertical(
        grid,
        source,
        dims,
        &mut network,
        &lines,
        &ink,
        &mut decision,
    )?;
    if !columns.is_empty() {
        if let Some(candidate) = &result
            && super::PrintEvidence::read(grid, source, dims)?
                .compare(candidate)
                .is_some_and(|check| check.more_bent_rows >= 3 && check.straighter_rows == 0)
        {
            return Ok(None);
        }
        if let Some(candidate) =
            rules::straighten_columns(result.as_ref().unwrap_or(grid), dims, &columns)
        {
            decision.width = "columns";
            return Ok(Some((candidate, decision)));
        }
    }
    if enough_text {
        let wide = preview(568.);
        let gray = grid.gray_preview(source, wide[0], wide[1])?;
        let pairs = intervals::measure(&gray, wide)?;
        let uniform = decision
            .review
            .as_ref()
            .is_some_and(|r| r.wide >= 16 && r.wide * 2 >= lines.len());
        let fine = pairs.len() >= if uniform { 900 } else { 2000 };
        if pairs.len() >= 120
            && let Some((new, check)) =
                intervals::stretch::correct(result.as_ref().unwrap_or(grid), &pairs, fine, uniform)
            && check.reliable(uniform, fine)
        {
            decision.width = if fine { "fine" } else { "coarse" };
            decision.stretch = Some(check);
            result = Some(new);
        }
    }
    if decision.vertical != "none"
        && decision.width != "none"
        && decision.review.as_ref().is_some_and(|c| c.wide >= 16)
        && let Some(active) = &result
    {
        let gray = active.gray_preview(source, dims[0], dims[1])?;
        let (tracks, _) = tracks::detect(&mut network, &gray, dims)?;
        if let Some(aligned) = alignment::align(active, source, dims, &tracks)? {
            decision.aligned = true;
            result = Some(aligned);
        }
    }
    Ok(result.map(|g| (g, decision)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_a_sharp_ridge_without_moving_the_corners() -> Result<()> {
        let size = [801, 1101];
        let lines: Vec<Line> = (1..=15)
            .map(|row| {
                (0..=160)
                    .map(|col| {
                        let x = 0.1 + col as f64 / 200.;
                        let y = row as f64 / 16. + 0.045 * (x - 0.46).abs();
                        Point {
                            uv: [x, y],
                            confidence: 1.,
                        }
                    })
                    .collect()
            })
            .collect();
        let sheet = Grid {
            width: 2,
            height: 2,
            points: vec![[0., 0.], [800., 0.], [0., 1100.], [800., 1100.]],
        };
        let field = Field::fit(&lines, size, Resolution::Detail);
        let corrected = field.compose(&sheet).expect("valid inverse field");
        corrected.validate()?;
        for x in [0., 1.] {
            for y in [0., 1.] {
                assert_eq!(corrected.sample(x, y), sheet.sample(x, y));
            }
        }
        for line in &lines[1..14] {
            let heights: Vec<_> = line
                .iter()
                .map(|p| {
                    let xy = sheet.sample(p.uv[0], p.uv[1]);
                    corrected.unproject(xy, p.uv, 0.01).unwrap()[1]
                })
                .collect();
            let mean = heights.iter().sum::<f64>() / heights.len() as f64;
            let variance =
                heights.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / heights.len() as f64;
            assert!(variance.sqrt() * 1100. < 0.5);
        }
        Ok(())
    }

    #[test]
    fn blank_sheet_produces_no_baseline_correction() -> Result<()> {
        let source = Mat::new_rows_cols_with_default(
            128,
            128,
            opencv::core::CV_32FC3,
            opencv::core::Scalar::all(1.),
        )?;
        let sheet = Grid {
            width: 2,
            height: 2,
            points: vec![[0., 0.], [127., 0.], [0., 127.], [127., 127.]],
        };
        assert!(refine(&sheet, &source, [128, 128])?.is_none());
        Ok(())
    }
}
