//! Estimate which parts of the bright envelope can measure paper white.
mod panels;

use super::{Rgb, median, smoothstep};

pub(super) fn refine_paper(
    linear: &[Rgb],
    envelope: &[Rgb],
    paper: &mut [bool],
    mut bright: Vec<bool>,
    width: usize,
    height: usize,
) {
    if width.min(height) < 32 {
        return;
    }
    // Average before taking logs so that individual camera pixels and
    // halftone dots cannot split a smooth patch of paper into little islands.
    let step = (width.min(height) / 240).max(1);
    let cols = width.div_ceil(step);
    let rows = height.div_ceil(step);
    let cell = |i: usize| (i / width / step) * cols + (i % width) / step;
    let mut values = vec![[0.0; 3]; cols * rows];
    let mut counts = vec![0; values.len()];
    for (i, &rgb) in envelope.iter().enumerate() {
        let j = cell(i);
        counts[j] += 1;
        for (sum, v) in values[j].iter_mut().zip(rgb) {
            *sum += v;
        }
    }
    for (rgb, n) in values.iter_mut().zip(counts) {
        *rgb = rgb.map(|v| (v / n as f32 + 0.008).ln());
    }
    let reachable = from_margin(&values, cols, rows);
    let mut print = pictures(&reachable, cols, rows);
    panels::close_highlights(&mut print, cols, rows);
    exclude_tints(&values, &reachable, &mut print, cols, rows);
    let panel =
        panels::exclude_large_picture(&values, &mut print, cols, rows, linear, envelope, width);

    // Connected paper can see a second illuminant quite far from the
    // global median. Unconnected samples still need the original color test.
    let mut kept = 0;
    let mut candidates = 0;
    for (i, anchor) in bright.iter_mut().enumerate() {
        let j = cell(i);
        *anchor = paper[i] || (*anchor && reachable[j]);
        candidates += usize::from(*anchor);
        *anchor &= !print[j];
        kept += usize::from(*anchor);
    }
    // A verified large picture can leave just a narrow strip of paper.
    let min_fraction = if panel { 70 } else { 9 };
    if kept >= 16 && kept * min_fraction >= candidates {
        paper.copy_from_slice(&bright);
    }
}

fn transition(a: Rgb, b: Rgb) -> bool {
    let delta: Rgb = std::array::from_fn(|c| a[c] - b[c]);
    let mean = delta.iter().sum::<f32>() / 3.0;
    // Relative channel noise rises at low exposure.
    let dark = a.iter().chain(&b).any(|&v| v < -2.0);
    let (exposure, color) = if dark { (0.26, 0.10) } else { (0.16, 0.052) };
    mean.abs() > exposure || delta.iter().any(|d| (d - mean).abs() > color)
}

fn from_margin(values: &[Rgb], cols: usize, rows: usize) -> Vec<bool> {
    let mut open = vec![false; values.len()];
    let mut reached = vec![false; values.len()];
    let mut pending = Vec::new();
    for y in 1..rows - 1 {
        for x in 1..cols - 1 {
            let i = y * cols + x;
            if transition(values[i - 1], values[i + 1])
                || transition(values[i - cols], values[i + cols])
            {
                continue;
            }
            if x.min(cols - 1 - x).min(y.min(rows - 1 - y)) <= 3 {
                pending.push(i);
            } else {
                open[i] = true;
            }
        }
    }
    flood(&mut pending, &mut open, cols);
    for i in pending {
        reached[i] = true;
    }

    // Chart lines can isolate a stretch of shaded paper from the margins.
    // Find all crossings first so a recovered patch cannot seed another one.
    let bridges: Vec<_> = (0..open.len())
        .filter(|&i| open[i] && across_ink(i, values, &open, &reached, cols, rows))
        .collect();
    let mut region = Vec::new();
    for seed in bridges {
        if !open[seed] {
            continue;
        }
        region.clear();
        region.push(seed);
        open[seed] = false;
        flood(&mut region, &mut open, cols);
        // A small highlight in a photograph can match paper by accident.
        if region.len() * 150 < values.len() {
            continue;
        }
        let uniform = region
            .iter()
            .filter(|&&i| (0..3).all(|c| (values[i][c] - values[seed][c]).abs() < 0.1))
            .count();
        if uniform * 5 >= region.len() * 4 {
            for &i in &region {
                reached[i] = true;
            }
        }
    }
    reached
}

fn flood(region: &mut Vec<usize>, open: &mut [bool], cols: usize) {
    let mut pos = 0;
    while pos < region.len() {
        let i = region[pos];
        pos += 1;
        for j in [i - 1, i + 1, i - cols, i + cols] {
            if open[j] {
                open[j] = false;
                region.push(j);
            }
        }
    }
}

fn across_ink(
    i: usize,
    values: &[Rgb],
    open: &[bool],
    reached: &[bool],
    cols: usize,
    rows: usize,
) -> bool {
    let (x, y) = (i % cols, i / cols);
    let stride = cols as isize;
    let directions = [
        (x, -1),
        (cols - 1 - x, 1),
        (y, -stride),
        (rows - 1 - y, stride),
    ];
    for (limit, step) in directions {
        if open[i.saturating_add_signed(step)] {
            continue;
        }
        for distance in 2..=limit.min(40) {
            let j = i.saturating_add_signed(distance as isize * step);
            // Cross darker strokes only, stopping at a different exposure.
            if (0..3).any(|c| values[j][c] > values[i][c] + 0.08) {
                break;
            }
            if reached[j] {
                if (0..3).all(|c| (values[i][c] - values[j][c]).abs() < 0.045) {
                    return true;
                }
                break;
            }
        }
    }
    false
}

fn pictures(reached: &[bool], cols: usize, rows: usize) -> Vec<bool> {
    // An isolated edge might just be a fold. Require an enclosed 11 × 11
    // interior and cover one extra cell for antialiasing at picture edges.
    let mut print = vec![false; reached.len()];
    for y in 6..rows - 6 {
        for x in 6..cols - 6 {
            if reached[y * cols + x] {
                continue;
            }
            let touches_paper = (y - 5..=y + 5)
                .any(|r| reached[r * cols + x - 5..=r * cols + x + 5].contains(&true));
            if !touches_paper {
                for r in y - 6..=y + 6 {
                    print[r * cols + x - 6..=r * cols + x + 6].fill(true);
                }
            }
        }
    }
    print
}

fn relative_color(log_rgb: Rgb) -> Rgb {
    let mean = log_rgb.iter().sum::<f32>() / 3.0;
    log_rgb.map(|v| v - mean)
}

// A soft gradient or a picture touching an edge may have a path to the
// margin. Look for its color independently along different sides of the page.
fn exclude_tints(values: &[Rgb], reached: &[bool], print: &mut [bool], cols: usize, rows: usize) {
    const BINS: usize = 12;
    let mut borders = vec![Vec::new(); 4 * BINS];
    for (i, &rgb) in values.iter().enumerate() {
        if !reached[i] || print[i] {
            continue;
        }
        let (x, y) = (i % cols, i / cols);
        for (side, distance) in [x, cols - 1 - x, y, rows - 1 - y].into_iter().enumerate() {
            if distance <= 10 {
                let offset = if side < 2 {
                    BINS * y / rows
                } else {
                    BINS * x / cols
                };
                borders[side * BINS + offset].push(relative_color(rgb));
            }
        }
    }
    let colors: Vec<_> = borders
        .iter()
        .enumerate()
        .filter(|(_, bin)| bin.len() >= 12)
        .map(|(i, bin)| {
            let color: Rgb =
                std::array::from_fn(|c| median(bin.iter().map(|rgb| rgb[c]).collect()));
            (i / BINS, color)
        })
        .collect();
    if colors.len() < 2 * BINS {
        return;
    }
    for (i, &rgb) in values.iter().enumerate() {
        if print[i] {
            continue;
        }
        let color = relative_color(rgb);
        let tolerance = if rgb.iter().any(|&v| v < -2.0) {
            0.15
        } else {
            0.06
        };
        let mut sides = [false; 4];
        for &(side, sample) in &colors {
            if (0..3).all(|c| (color[c] - sample[c]).abs() < tolerance) {
                sides[side] = true;
            }
        }
        print[i] = sides.iter().filter(|&&matched| matched).count() < 2;
    }
}

// Where the two axes compete, prefer the one whose exposed ends show
// the same transverse change in illumination.
fn profile_priority(
    light: &[Rgb],
    fixed: &[bool],
    ends: [usize; 2],
    neighbors: [[usize; 2]; 2],
) -> f32 {
    let [a, b] = ends.map(|i| light[i]);
    let mut matching = 0.0_f32;
    for [u, v] in neighbors {
        if !fixed[u] || !fixed[v] {
            continue;
        }
        for c in 0..3 {
            let da = (light[u][c] / a[c]).ln();
            let db = (light[v][c] / b[c]).ln();
            if da * db > 0.0 {
                matching = matching.max(da.abs().min(db.abs()));
            }
        }
    }
    1.0 + 12.0 * smoothstep((matching - 0.09) / 0.28)
}

// A shadow crossing a picture can have a sharp profile that diffusion
// would lose. Carry it across when both exposed ends agree on the residual.
pub(super) fn extend_profiles(light: &mut [Rgb], fixed: &[bool], cols: usize, rows: usize) {
    let mut residual = vec![[0.0; 3]; light.len()];
    let mut weights = vec![0.0; light.len()];
    for (lines, len, stride, step) in [(cols, rows, 1, cols), (rows, cols, cols, 1)] {
        for line in 0..lines {
            let index = |pos: usize| line * stride + pos * step;
            let mut start = None;
            for end in 0..len {
                if !fixed[index(end)] {
                    continue;
                }
                let Some(begin) = start.replace(end) else {
                    continue;
                };
                if end - begin < 8 {
                    continue;
                }
                let a = light[index(begin)];
                let b = light[index(end)];
                let diff = (0..3)
                    .map(|c| ((a[c] + 0.01) / (b[c] + 0.01)).ln().abs())
                    .fold(0.0, f32::max);
                let confidence = smoothstep((0.95 - diff) / 0.5);
                let neighbors = [line.saturating_sub(12), (line + 12).min(lines - 1)]
                    .map(|other| [begin, end].map(|pos| other * stride + pos * step));
                let priority =
                    profile_priority(light, fixed, [index(begin), index(end)], neighbors);
                for pos in begin + 1..end {
                    let i = index(pos);
                    let t = (pos - begin) as f32 / (end - begin) as f32;
                    let val = light[i].map(|v| v.max(1e-6));
                    let contrast = (0..3)
                        .map(|c| {
                            let (u, v) = (a[c] - val[c], b[c] - val[c]);
                            if u * v > 0.0 {
                                u.abs().min(v.abs()) / (val[c] + 0.01)
                            } else {
                                0.0
                            }
                        })
                        .fold(0.0, f32::max);
                    let weight = priority * confidence * smoothstep((contrast - 0.025) / 0.11);
                    for c in 0..3 {
                        residual[i][c] += weight * ((a[c] + t * (b[c] - a[c])) / val[c]).ln();
                    }
                    weights[i] += weight;
                }
            }
        }
    }
    for (i, v) in light.iter_mut().enumerate() {
        if fixed[i] {
            continue;
        }
        let x = i % cols;
        let y = i / cols;
        let mut sum = [0.0; 3];
        let mut count = 0.0;
        for r in y.saturating_sub(1)..=(y + 1).min(rows - 1) {
            for k in x.saturating_sub(1)..=(x + 1).min(cols - 1) {
                let j = r * cols + k;
                for (s, d) in sum.iter_mut().zip(residual[j]) {
                    *s += d / weights[j].max(1.0);
                }
                count += 1.0;
            }
        }
        *v = std::array::from_fn(|c| v[c] * (sum[c] / count).exp().clamp(0.1, 4.0));
    }
}
