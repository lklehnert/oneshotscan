//! Extend exposed paper over residual shadows and backing along the silhouette.

use super::{Backdrop, EdgeRow, Rgb, SIDES, gap, luminance};

#[derive(Clone, Copy)]
struct Paper {
    raw: Rgb,
    corrected: Rgb,
    limit: usize,
}

pub(super) fn finish(
    raw: &[Rgb],
    support: &[bool],
    corrected: &mut [Rgb],
    backdrop: &Backdrop,
    w: usize,
    h: usize,
    cleaned: &mut [bool],
) {
    let short = w.min(h);
    let unit = short.div_ceil(1250);
    let band = (short * 17).div_ceil(1000);
    let guard = band + 5 * unit;
    if band < 7 || 2 * guard + 8 * unit >= short {
        return;
    }
    let mut edits = Vec::new();
    for (side, exterior) in SIDES.into_iter().zip(backdrop) {
        let (length, _) = side.dimensions(w, h);
        let index = |line, depth| side.index(line, depth, w, h);
        let row = EdgeRow {
            side,
            line: 0,
            size: (w, h),
            raw,
            lit: corrected,
            support,
        };
        let paper = references(row, length, guard, unit);
        let mut band_mask = vec![false; band * length];
        for (line, reference) in paper.iter().copied().enumerate() {
            let Some(reference) = reference else {
                continue;
            };
            for depth in 0..reference.limit {
                let i = index(line, depth);
                band_mask[line * band + depth] =
                    gap(corrected[i], reference.corrected) >= 0.017 || cleaned[i];
            }
        }

        let mut limits = vec![0; length];
        let mut stack = Vec::new();
        let mut region = Vec::new();
        let mut unresolved = vec![false; length];
        for start in 0..band_mask.len() {
            if !band_mask[start] {
                continue;
            }
            stack.push(start);
            band_mask[start] = false;
            region.clear();
            while let Some(p) = stack.pop() {
                region.push(p);
                let (line, depth) = (p / band, p % band);
                for l in line.saturating_sub(1)..=(line + 1).min(length - 1) {
                    for d in depth.saturating_sub(1)..=(depth + 1).min(band - 1) {
                        let j = l * band + d;
                        if band_mask[j] {
                            band_mask[j] = false;
                            stack.push(j);
                        }
                    }
                }
            }

            let mut min = band;
            let mut max = 0;
            let (mut backing, mut dark, mut attached, mut hard, mut colored) = (0, 0, 0, 0, 0);
            let mut residual = false;
            let mut reaches_inside = false;
            for &p in &region {
                let (line, depth) = (p / band, p % band);
                let i = index(line, depth);
                let Some(reference) = paper[line] else {
                    continue;
                };
                min = min.min(depth);
                max = max.max(depth);
                attached += usize::from(cleaned[i]);
                let color = corrected[i];
                residual |= !cleaned[i] && gap(color, reference.corrected) >= 0.045;
                let diff: Rgb = std::array::from_fn(|c| color[c] - reference.corrected[c]);
                colored += usize::from(
                    diff.into_iter().fold(f32::NEG_INFINITY, f32::max)
                        - diff.into_iter().fold(f32::INFINITY, f32::min)
                        > 0.075,
                );
                reaches_inside |= depth + 1 == reference.limit
                    && (guard..length - guard).contains(&line)
                    && gap(corrected[index(line, depth + 1)], reference.corrected) >= 0.030;
                let value = raw[i];
                let outside = &exterior[line];
                if [outside.closer, outside.near, outside.masked[0]]
                    .into_iter()
                    .flatten()
                    .any(|c| {
                        // Only the first sampling footprint can contain
                        // such a small fraction of a strongly contrasting backing.
                        let minimum = if depth < unit && gap(c, reference.raw) > 0.26 {
                            0.12
                        } else {
                            0.25
                        };
                        exterior_agrees(value, reference.raw, c, minimum)
                    })
                {
                    backing += 1;
                }
                // Opaque print has to be protected even if it is close to
                // the mapped boundary. Optical evidence can instead identify
                // very dark components as the backing outside the sheet.
                dark += usize::from(luminance(value) < 0.68 * luminance(reference.raw));
                hard += usize::from(gap(value, raw[index(line, depth + 1)]) > 0.070);
            }
            let corroborated = 9 * attached + 5 * backing >= region.len();
            if !residual
                || reaches_inside
                || min > unit && attached == 0
                || !corroborated
                    && (max > band * 2 / 3
                        || dark * 6 > region.len()
                        || colored * 5 > region.len()
                        || max >= unit && hard * 5 > region.len())
            {
                continue;
            }

            for &p in &region {
                let (line, depth) = (p / band, p % band);
                let i = index(line, depth);
                if let Some(reference) = paper[line] {
                    unresolved[line] |=
                        !cleaned[i] && gap(corrected[i], reference.corrected) >= 0.045;
                }
            }
            for &p in &region {
                let (line, depth) = (p / band, p % band);
                if unresolved[line] {
                    limits[line] = limits[line].max(depth + 1);
                }
            }
            for &p in &region {
                unresolved[p / band] = false;
            }
        }

        for (line, reference) in paper.iter().copied().enumerate() {
            let Some(reference) = reference else {
                continue;
            };
            let lo = line.saturating_sub(unit);
            let hi = (line + unit + 1).min(length);
            let depth = limits[lo..hi].iter().copied().max().unwrap_or(0);
            if depth == 0 {
                continue;
            }
            for d in 0..(depth + 3 * unit).min(reference.limit) {
                let t = (1.0 - d.saturating_sub(depth) as f32 / (3 * unit) as f32).clamp(0.0, 1.0);
                let blend = t * t * (3.0 - 2.0 * t);
                let i = index(line, d);
                // The deep paper rail corroborates the local repair. Do not
                // overwrite nearby darker ink while extending the feather.
                let difference = gap(corrected[i], reference.corrected);
                if difference < 0.002 || d >= depth && difference >= 0.044 {
                    continue;
                }
                edits.push((i, reference.corrected, blend));
            }
        }
    }

    for (i, paper, blend) in edits {
        corrected[i] = std::array::from_fn(|c| corrected[i][c] * (1.0 - blend) + paper[c] * blend);
        cleaned[i] = true;
    }
}

fn references(row: EdgeRow<'_>, length: usize, guard: usize, unit: usize) -> Vec<Option<Paper>> {
    let paper: Vec<_> = (0..length)
        .map(|line| {
            // At corners both corresponding side profiles can contain backing.
            // The reference is inset on both axes to land on the paper.
            let line = line.clamp(guard, length - 1 - guard);
            let band = guard - 5 * unit;
            // A rule or text can sit just beyond the margin. A nearer
            // reference is usable only with a correspondingly smaller repair.
            [guard, band * 2 / 3].into_iter().find_map(|inset| {
                let mut paper = mean_paper(EdgeRow { line, ..row }, inset, unit)?;
                paper.limit = if inset == guard {
                    band
                } else {
                    inset - 2 * unit
                };
                let channels = paper.corrected;
                let lo = channels.into_iter().fold(f32::INFINITY, f32::min);
                let hi = channels.into_iter().fold(f32::NEG_INFINITY, f32::max);
                (lo >= 0.86 && hi - lo <= 0.085).then_some(paper)
            })
        })
        .collect();
    let radius = 4 * unit;
    paper
        .iter()
        .enumerate()
        .map(|(line, own)| {
            let own = (*own)?;
            let start = line.saturating_sub(radius);
            let end = (line + radius + 1).min(length);
            let (mut raw, mut corrected, mut n) = ([0.0; 3], [0.0; 3], 0);
            for p in paper[start..end].iter().flatten() {
                if gap(own.corrected, p.corrected) <= 0.028 {
                    for c in 0..3 {
                        raw[c] += p.raw[c];
                        corrected[c] += p.corrected[c];
                    }
                    n += 1;
                }
            }
            (n * 4 >= 3 * (end - start)).then(|| Paper {
                raw: raw.map(|c| c / n as f32),
                corrected: corrected.map(|c| c / n as f32),
                limit: own.limit,
            })
        })
        .collect()
}

fn mean_paper(row: EdgeRow<'_>, guard: usize, unit: usize) -> Option<Paper> {
    let sample = |d| row.index(d);
    let depths = guard..guard + 6 * unit;
    let sum = |image: &[Rgb]| {
        depths
            .clone()
            .fold([0.0; 3], |mut acc, d| {
                for (s, p) in acc.iter_mut().zip(image[sample(d)]) {
                    *s += p;
                }
                acc
            })
            .map(|p| p / depths.len() as f32)
    };
    let paper = Paper {
        raw: sum(row.raw),
        corrected: sum(row.lit),
        limit: guard,
    };
    depths
        .clone()
        .all(|d| {
            let p = sample(d);
            row.support[p]
                && gap(row.raw[p], paper.raw) <= 0.045
                && gap(row.lit[p], paper.corrected) <= 0.028
        })
        .then_some(paper)
}

fn exterior_agrees(value: Rgb, paper: Rgb, outside: Rgb, minimum: f32) -> bool {
    if gap(paper, outside) < 0.07 || gap(paper, value) < 0.035 {
        return false;
    }
    let ray: Rgb = std::array::from_fn(|c| outside[c] - paper[c]);
    let sample: Rgb = std::array::from_fn(|c| value[c] - paper[c]);
    let dot = |a: Rgb, b: Rgb| a.into_iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let t = dot(ray, sample) / dot(ray, ray);
    (minimum..=1.35).contains(&t)
        && gap(value, std::array::from_fn(|c| paper[c] + t * ray[c])) < 0.035
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feathers_a_shallow_shadow_and_preserves_print_near_the_edge() {
        let (w, h) = (800, 900);
        let paper = [0.96; 3];
        let ink = [0.22, 0.29, 0.62];
        let mut raw = vec![paper; w * h];
        let mut support = vec![true; w * h];
        let backdrop = SIDES.map(|s| vec![super::super::Exterior::default(); s.dimensions(w, h).0]);
        for x in 100..400 {
            for y in 0..8 {
                raw[y * w + x] = [0.80 + 0.020 * y as f32; 3];
            }
            raw[11 * w + x] = [0.34; 3];
        }
        for y in 100..700 {
            let at = (y + 1) * w - 4;
            raw[at..at + 4].fill(ink);
            support[at..at + 4].fill(false);
        }
        let mut corrected = raw.clone();
        let mut cleaned = vec![false; raw.len()];
        finish(
            &raw,
            &support,
            &mut corrected,
            &backdrop,
            w,
            h,
            &mut cleaned,
        );
        assert!(gap(corrected[200], paper) < 0.003);
        assert_eq!(corrected[11 * w + 200], raw[11 * w + 200]);
        assert_eq!(corrected[400 * w + w - 1], ink);
        assert!(!cleaned[400 * w + w - 1]);
    }
}
