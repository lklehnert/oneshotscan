//! Exclude coherent printed panels even when a light part of the picture
//! connects to the page margin. All coordinates refer to the envelope grid.

use super::{Rgb, median, transition};

#[derive(Clone, Copy)]
struct Panel {
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
}

impl Panel {
    fn area(self) -> usize {
        (self.right - self.left) * (self.bottom - self.top)
    }

    fn fill(self, mask: &mut [bool], cols: usize) {
        for row in mask.chunks_exact_mut(cols).take(self.bottom).skip(self.top) {
            row[self.left..self.right].fill(true);
        }
    }

    // A cast shadow has a straight boundary too. Compare texture in the
    // proposed picture with the surrounding sheet, since wrinkles and
    // mottled light can produce substantial contrast on both sides. Keep
    // the boundary itself out of both sets of gradient measurements.
    fn has_print_texture(self, values: &[Rgb], cols: usize, rows: usize, peak: f32) -> bool {
        let mut interior = Vec::new();
        let mut picture = Vec::new();
        let mut paper = Vec::new();
        let radius = (cols.min(rows) / 80).max(1);
        let horizontal = self.left..self.right;
        let vertical = self.top..self.bottom;
        for y in (radius..rows - radius).step_by(3) {
            for x in (radius..cols - radius).step_by(3) {
                let i = y * cols + x;
                let inside = horizontal.contains(&x) && vertical.contains(&y);
                if inside {
                    interior.push(brightness(values[i]));
                }
                for (pos, span, d) in [(x, &horizontal, radius), (y, &vertical, radius * cols)] {
                    let distance = pos.abs_diff(span.start).min(pos.abs_diff(span.end - 1));
                    if (inside && distance < 2 * radius)
                        || (!inside && !span.contains(&pos) && distance <= radius + 1)
                    {
                        continue;
                    }
                    let contrast = (brightness(values[i - d]) - brightness(values[i + d])).abs();
                    if inside {
                        picture.push(contrast);
                    } else {
                        paper.push(contrast);
                    }
                }
            }
        }
        picture.len() >= 32
            && paper.len() >= 32
            && peak >= median(interior) + 0.13
            && median(picture) >= 1.7 * median(paper) + 0.016
    }

    // Two photographs with a printed column or a strip of paper between
    // them must retain those light measurements. Require support on both
    // sides of a continuous gap, not scattered holes in a single image.
    fn has_gutter(self, mask: &[bool], cols: usize, vertical: bool) -> bool {
        let width = self.right - self.left;
        let height = self.bottom - self.top;
        let (lines, len, step, stride, extent) = if vertical {
            (width, height, 1, cols, cols)
        } else {
            (height, width, cols, 1, mask.len() / cols)
        };
        let mut before = 0;
        let mut gap = 0;
        let mut after = 0;
        let mut separated = false;
        let mut narrow = 0;
        let mut strips = 0;
        for j in 0..lines {
            let start = self.top * cols + self.left + j * step;
            let ink = (0..len).filter(|k| mask[start + k * stride]).count();
            if ink * 5 > len * 3 {
                before += 1;
                // Repeated narrow gaps are common in charts with many swatches.
                if strips >= 3 {
                    return true;
                }
                if separated {
                    after += 1;
                    if after * 8 >= lines {
                        return true;
                    }
                }
            }
            if ink * 4 < len && before > 0 {
                narrow += 1;
                strips += usize::from(narrow == 2);
            } else {
                narrow = 0;
            }
            if ink * 15 < len && before * 8 >= lines {
                gap += 1;
                separated |= gap * 32 >= extent;
            } else {
                gap = 0;
            }
        }
        false
    }
}

// Find runs of scanlines with two stable picture boundaries. A highlight
// inside such a block may look like paper over most of its height.
pub(super) fn close_highlights(mask: &mut [bool], cols: usize, rows: usize) {
    let bounds: Vec<_> = mask
        .chunks_exact(cols)
        .map(|row| {
            let left = row.iter().position(|&b| b).unwrap_or(cols);
            let right = row.iter().rposition(|&b| b).unwrap_or(0);
            (left, right, row.iter().filter(|&&b| b).count())
        })
        .collect();
    let tolerance = (cols / 40).clamp(3, 10);
    let mut start = 0;
    while start < rows {
        let (left, right, count) = bounds[start];
        let span = right.saturating_sub(left);
        if count * 5 < cols || span * 4 < cols {
            start += 1;
            continue;
        }
        let mut end = start + 1;
        let mut aligned = 1;
        for (y, &(l, r, n)) in bounds.iter().enumerate().skip(end) {
            if y - end > rows / 16 || n * 5 < span * 2 {
                break;
            }
            if left.abs_diff(l) <= tolerance && right.abs_diff(r) <= tolerance {
                end = y + 1;
                aligned += 1;
            }
        }
        let band = &bounds[start..end];
        let ink = band.iter().map(|b| b.2).sum::<usize>();
        if aligned * 6 >= rows && aligned * 5 >= band.len() * 4 && ink * 5 >= 3 * span * band.len()
        {
            let left = median(band.iter().map(|b| b.0 as f32).collect()) as usize;
            let right = median(band.iter().map(|b| b.1 as f32).collect()) as usize;
            let panel = Panel {
                left,
                top: start,
                right: right + 1,
                bottom: end,
            };
            if left < right
                && (right - left) * 5 < cols * 4
                && left > cols / 20
                && right + cols / 20 < cols
                && !panel.has_gutter(mask, cols, true)
            {
                panel.fill(mask, cols);
            }
        }
        start = end;
    }
}

struct Edge {
    inset: usize,
    ends: [usize; 2],
    brightness: f32,
    coverage: f32,
    strong: f32,
}

fn brightness(v: Rgb) -> f32 {
    v.iter().sum::<f32>() / 3.0
}

// A panel touching an edge can be reached from inside the picture itself.
// Look inward from each margin for a long transition from smooth paper
// into darker or more saturated print. Short strokes cannot vote for it.
fn edge(
    values: &[Rgb],
    start: usize,
    len: usize,
    step: isize,
    lines: usize,
    stride: usize,
) -> Option<Edge> {
    let sample = (lines / 110).max(1);
    let total = lines.div_ceil(sample) as f32;
    let mut best = None;
    let mut best_score = 0.0;
    // Search beyond the center, too. The far side of a short picture
    // near the top can be visible only from well below the text block.
    for pos in 4..len * 9 / 10 {
        let mut matches = 0.0;
        let mut score = 0.0;
        let mut strong = 0.0;
        let mut sum = 0.0;
        let mut ends = [lines; 2];
        for line in (0..lines).step_by(sample) {
            let at =
                |i: usize| values[(start + line * stride).saturating_add_signed(i as isize * step)];
            let (outside, inside) = (at(pos - 2), at(pos + 2));
            let contrast = brightness(outside) - brightness(inside);
            if contrast < 0.085 || !transition(outside, inside) {
                continue;
            }
            let paper = at(pos.saturating_sub(6));
            if (0..3).any(|c| (outside[c] - paper[c]).abs() >= 0.18) {
                continue;
            }
            if contrast > 0.72 || (0..3).any(|c| (outside[c] - inside[c] - contrast).abs() > 0.125)
            {
                strong += 1.0;
            }
            matches += 1.0;
            sum += brightness(outside);
            score += 1.0 + 0.12 * contrast.min(2.0);
            ends[0] = ends[0].min(line);
            ends[1] = lines - 1 - line;
        }
        if score > best_score && matches > 0.49 * total {
            best_score = score;
            best = Some(Edge {
                inset: pos - 2,
                ends,
                brightness: sum / matches,
                strong: strong / total,
                coverage: matches / total,
            });
        }
    }
    best
}

fn large_panel(values: &[Rgb], mask: &[bool], cols: usize, rows: usize) -> Option<Panel> {
    if cols.min(rows) < 64 {
        return None;
    }
    let stride = cols as isize;
    let mut edges = [
        edge(values, 0, cols, 1, rows, cols),
        edge(values, cols - 1, cols, -1, rows, cols),
        edge(values, 0, rows, stride, cols, 1),
        edge(values, (rows - 1) * cols, rows, -stride, cols, 1),
    ];
    // A distant edge can delimit a picture that starts near the other
    // margin. Two distant edges alone usually belong to the artwork.
    for (pair, length) in edges.chunks_exact_mut(2).zip([cols, rows]) {
        if pair
            .iter()
            .flatten()
            .all(|edge| edge.inset * 5 >= 2 * length)
        {
            pair.fill_with(|| None);
        }
    }
    let found = edges.iter().flatten();
    if !found.clone().any(|e| e.strong > 0.25 && e.coverage > 0.55) {
        return None;
    }
    if found.clone().count() == 1
        && !found
            .clone()
            .any(|e| e.strong > 0.39 && e.coverage > 0.85 && e.inset + 2 < cols.max(rows) / 6)
    {
        return None;
    }
    // If a side is missing, use the span of the perpendicular edges.
    let inset = |side: usize, crossing: &[Option<Edge>], extent: usize| {
        if let Some(edge) = &edges[side] {
            return edge.inset;
        }
        let end = crossing
            .iter()
            .flatten()
            .map(|e| e.ends[side % 2])
            .min()
            .unwrap_or(0);
        if end > extent / 18 {
            end.saturating_sub(3)
        } else {
            0
        }
    };
    let panel = Panel {
        left: inset(0, &edges[2..], cols),
        right: cols - inset(1, &edges[2..], cols),
        top: inset(2, &edges[..2], rows),
        bottom: rows - inset(3, &edges[..2], rows),
    };
    if panel.left >= panel.right || panel.top >= panel.bottom || panel.area() * 2 < values.len() {
        return None;
    }
    let peak = found
        .map(|e| e.brightness)
        .fold(f32::NEG_INFINITY, f32::max);
    if !panel.has_print_texture(values, cols, rows, peak)
        || panel.has_gutter(mask, cols, true)
        || panel.has_gutter(mask, cols, false)
    {
        return None;
    }
    Some(panel)
}

pub(super) fn exclude_large_picture(
    values: &[Rgb],
    mask: &mut [bool],
    cols: usize,
    rows: usize,
    linear: &[Rgb],
    envelope: &[Rgb],
    width: usize,
) -> bool {
    let Some(panel) = large_panel(values, mask, cols, rows) else {
        return false;
    };
    // Header and footer bars sometimes enclose an entire text page. Check
    // the original image for strokes removed by morphological closing.
    let height = linear.len() / width;
    let step = (width.min(height) / 360).max(1);
    let mut ink = 0;
    let mut count = 0;
    for y in (panel.top * height / rows..panel.bottom * height / rows).step_by(step) {
        for x in (panel.left * width / cols..panel.right * width / cols).step_by(step) {
            let i = y * width + x;
            let in_picture = mask[(y * rows / height) * cols + x * cols / width];
            if !in_picture && (0..3).all(|c| linear[i][c] + 0.003 < 0.59 * (envelope[i][c] + 0.003))
            {
                ink += 1;
            }
            count += 1;
        }
    }
    if ink * 25 > count {
        return false;
    }
    panel.fill(mask, cols);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_a_highlight_but_keeps_the_gutter_between_two_images() {
        let (cols, rows) = (200, 120);
        let mut mask = vec![false; cols * rows];
        for row in mask.chunks_exact_mut(cols).take(100).skip(18) {
            row[30..170].fill(true);
            row[90..102].fill(false);
        }
        let mut picture = mask.clone();
        picture[18 * cols..31 * cols]
            .chunks_exact_mut(cols)
            .for_each(|row| row[90..102].fill(true));
        close_highlights(&mut mask, cols, rows);
        close_highlights(&mut picture, cols, rows);
        assert!(!mask[65 * cols + 96]);
        assert!(picture[65 * cols + 96]);
        assert!(!picture[65 * cols + 29]);
        assert!(!picture[100 * cols + 96]);
    }

    #[test]
    fn a_short_illustration_does_not_absorb_the_article_below() {
        let (cols, rows) = (200, 320);
        let mut values = vec![[-0.3; 3]; cols * rows];
        for y in 35..119 {
            for x in 6..194 {
                let tone = 0.55 * (x as f32 * 0.85 + y as f32 * 0.68).cos();
                values[y * cols + x] = [-1.6, -1.3, -1.7].map(|v| v + tone);
            }
        }
        let mask = vec![false; values.len()];
        assert!(large_panel(&values, &mask, cols, rows).is_none());
    }
}
