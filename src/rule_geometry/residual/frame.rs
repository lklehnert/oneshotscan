mod bars;
mod graphics;

use super::{Rule, fade};
use crate::{crease_geometry, geometry::Grid, rule_geometry::traces_with_margin};
use anyhow::Result;
use opencv::core::Mat;

const RAIL_STEPS: usize = 29;

pub(crate) fn refine_header(
    mut grid: Grid,
    source: &Mat,
    width: usize,
    height: usize,
) -> Result<Grid> {
    let edge = 1600.0 / width.max(height) as f64;
    let (w, h) = (
        (width as f64 * edge).round() as usize,
        (height as f64 * edge).round() as usize,
    );
    let mut header_end: f64 = 0.21;
    let mut text_frame = None;
    if w.min(h) >= 300 {
        let gray = crease_geometry::preview(&grid, source, w, h, 0)?;
        let frame = detect(&gray, w, h)?;
        if let Some(frame) = &frame {
            header_end = header_end.min(frame.top.row / (h - 1) as f64);
            text_frame = Some([
                frame.rail_x / (w - 1) as f64,
                frame.top.row / (h - 1) as f64,
                frame.top.right.max(frame.bottom.right) / (w - 1) as f64,
                frame.bottom.row / (h - 1) as f64,
            ]);
        }
        let bars = bars::detect(&gray, w, h)?;
        if frame.is_some() || !bars.is_empty() {
            crease_geometry::apply_local_warp(&mut grid, |u, v| {
                let [x, y] = frame.as_ref().map_or([0.0; 2], |f| f.offset(u, v, w, h));
                [
                    x,
                    y + bars.iter().map(|b| b.displacement(u, v, w, h)).sum::<f64>(),
                ]
            });
        }
    }
    let scale = 2400.0 / width.max(height) as f64;
    let (w, h) = (
        (width as f64 * scale).round() as usize,
        (height as f64 * scale).round() as usize,
    );
    if w.min(h) >= 450 {
        let gray = crease_geometry::preview(&grid, source, w, h, 0)?;
        let graphics = graphics::detect(&gray, w, h, header_end)?;
        if !graphics.is_empty() {
            crease_geometry::apply_local_warp(&mut grid, |u, v| {
                graphics.iter().fold([0.0, 0.0], |[x, y], graphic| {
                    let [dx, dy] = graphic.displacement(u, v, w, h);
                    [x + dx, y + dy]
                })
            });
        }
    }
    if let Some(frame) = text_frame.filter(|_| w.min(h) >= 450) {
        let gray = crease_geometry::preview(&grid, source, w, h, 0)?;
        if let Some(refined) = crate::text_geometry::refine_text_detail(&grid, &gray, w, h, frame)?
        {
            grid = refined;
        }
    }
    Ok(grid)
}

struct Frame {
    top: Rule,
    bottom: Rule,
    rail: [f64; RAIL_STEPS],
    rail_x: f64,
}

impl Frame {
    fn offset(&self, u: f64, v: f64, w: usize, h: usize) -> [f64; 2] {
        let (x, y) = (u * (w - 1) as f64, v * (h - 1) as f64);
        let yfade = fade((self.top.row - y).max(y - self.bottom.row).max(0.0) / (0.057 * h as f64));
        let xfade = fade((self.top.left - x).max(x - self.top.right).max(0.0) / (0.047 * w as f64));
        let t = ((y - self.top.row) / (self.bottom.row - self.top.row)).clamp(0.0, 1.0);
        let vertical = ((1.0 - t) * self.top.at(x) + t * self.bottom.at(x)) * xfade;
        let s = t * (RAIL_STEPS - 1) as f64;
        let low = (s as usize).min(RAIL_STEPS - 2);
        let rail_offset = self.rail[low] + (s - low as f64) * (self.rail[low + 1] - self.rail[low]);
        let x_radius = if x < self.rail_x { 0.085 } else { 0.24 };
        let horizontal = rail_offset * fade((x - self.rail_x).abs() / (x_radius * w as f64));
        let edge = (u.min(1.0 - u) / 0.023).min(1.0);
        [
            horizontal * yfade * edge / (w - 1) as f64,
            vertical * yfade * edge / (h - 1) as f64,
        ]
    }
}

fn detect(gray: &[u8], w: usize, h: usize) -> Result<Option<Frame>> {
    let mut rules: Vec<_> = traces_with_margin(gray, w, h, w * 3 / 10, w / 65)?
        .into_iter()
        .filter_map(Rule::new)
        .filter(|rule| rule.row < h as f64 * 0.44 && rule.right - rule.left < w as f64 * 0.66)
        .collect();
    rules.sort_unstable_by(|a, b| a.row.total_cmp(&b.row));
    let best = rules
        .iter()
        .enumerate()
        .flat_map(|(i, top)| {
            rules
                .iter()
                .enumerate()
                .skip(i + 1)
                .filter_map(move |(j, bottom)| {
                    let span = bottom.row - top.row;
                    if !(0.090 * h as f64..=0.28 * h as f64).contains(&span)
                        || (top.left - bottom.left).abs() > 0.022 * w as f64
                        || (top.right - bottom.right).abs() > 0.035 * w as f64
                    {
                        return None;
                    }
                    let (rail, rail_x, quality) = trace_rail(gray, w, top, bottom)?;
                    Some((i, j, rail, rail_x, quality))
                })
        })
        .max_by(|a, b| a.4.total_cmp(&b.4));
    let Some((i, j, rail, rail_x, _)) = best else {
        return Ok(None);
    };
    let bottom = rules.remove(j);
    let top = rules.remove(i);
    Ok(Some(Frame {
        top,
        bottom,
        rail,
        rail_x,
    }))
}

fn trace_rail(
    gray: &[u8],
    w: usize,
    top: &Rule,
    bottom: &Rule,
) -> Option<([f64; RAIL_STEPS], f64, f64)> {
    let span = bottom.row - top.row;
    let scores = |i| {
        let t = (i as f64 + 0.5) / RAIL_STEPS as f64;
        let y = (top.row + t * span).round() as usize;
        let x = (top.left + t * (bottom.left - top.left)).round() as isize;
        if x < 13 || x as usize + 13 >= w {
            return None;
        }
        let strength = |x: usize| {
            (y - 2..=y + 2)
                .map(|row| {
                    let px = |dx| i32::from(gray[row * w + x + dx]);
                    (px(0).min(px(8)) - px(4)).max(0) as f64
                })
                .sum::<f64>()
                / 5.0
        };
        (-8..=8)
            .map(|dx: isize| {
                (
                    (x + dx) as f64,
                    strength((x + dx - 4) as usize) - 0.8 * dx.abs() as f64,
                )
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .filter(|(_, s)| *s >= 22.0)
    };
    let observed: [_; RAIL_STEPS] = std::array::from_fn(scores);
    let points: Vec<_> = observed
        .iter()
        .enumerate()
        .filter_map(|(i, &point)| {
            let (x, quality) = point?;
            if i > 0 && i + 1 < RAIL_STEPS {
                if let (Some((a, _)), Some((b, _))) = (observed[i - 1], observed[i + 1]) {
                    if (a - b).abs() <= 3.0 && (x - a).abs().min((x - b).abs()) > 4.0 {
                        return None;
                    }
                }
            }
            Some((i, x, quality))
        })
        .collect();
    if points.len() < 4 * RAIL_STEPS / 5
        || points.first()?.0 > 2
        || points.last()?.0 < RAIL_STEPS - 3
        || points
            .windows(2)
            .any(|p| p[1].0 - p[0].0 > 4 || (p[1].1 - p[0].1).abs() > 4.0)
    {
        return None;
    }
    let center = points.iter().map(|(_, x, _)| x).sum::<f64>() / points.len() as f64;
    let quality = points.iter().map(|(_, _, q)| q).sum();
    let offsets: [_; RAIL_STEPS] = std::array::from_fn(|i| {
        let j = points
            .partition_point(|p| p.0 < i)
            .clamp(1, points.len() - 1);
        let [(a, x, _), (b, y, _)] = [points[j - 1], points[j]];
        let t = ((i as f64 - a as f64) / (b - a) as f64).clamp(0.0, 1.0);
        x + (y - x) * t - center
    });
    let smooth = std::array::from_fn(|i| {
        let lo = i.saturating_sub(1);
        let hi = (i + 1).min(RAIL_STEPS - 1);
        offsets[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64
    });
    Some((smooth, center, quality))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_a_continuous_side_to_align_the_header_frame() -> Result<()> {
        let (w, h) = (800, 1200);
        let mut pixels = vec![227; w * h];
        for row in [187, 452] {
            for x in 395..763 {
                let t = (x - 395) as f64 / 367.0;
                let y = (row as f64 - 6.0 * t.powi(6)).round() as usize;
                pixels[y * w + x] = 62;
                pixels[(y + 1) * w + x] = 62;
            }
        }
        assert!(detect(&pixels, w, h)?.is_none());
        for y in 187..454 {
            let t = (y - 187) as f64 / 266.0;
            let x = (395.0 + 5.0 * (t * std::f64::consts::PI).sin()).round() as usize;
            pixels[y * w + x] = 62;
            pixels[y * w + x + 1] = 62;
        }
        let frame = detect(&pixels, w, h)?.expect("visible connected rail");
        let p = frame.offset(0.94, 187.0 / (h - 1) as f64, w, h);
        assert!(p[1] * ((h - 1) as f64) < -2.0);
        assert_eq!(frame.offset(1.0, 0.25, w, h), [0.0; 2]);
        Ok(())
    }
}
