mod directional;
mod envelope;
mod glare;
mod print;

use anyhow::{Result, ensure};
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};

use crate::raster::{self, Rgb};

pub struct Correction {
    pub image: Vec<Rgb>,
    pub gain: Option<Vec<Rgb>>,
    pub paper: Vec<bool>,
}

const BASE_GAIN_LIMIT: f32 = 8.0;
const DEEP_SHADOW_GAIN_LIMIT: f32 = 48.0;
const ANCHOR_FLOOR: f32 = 0.025;

pub fn classical(
    raw: &[Rgb],
    support: &[bool],
    width: usize,
    height: usize,
    record_gain: bool,
    folded: bool,
) -> Result<Correction> {
    ensure!(
        width.min(height) >= 5,
        "classical correction requires at least 5 × 5 pixels"
    );

    let pixels = width * height;
    let mut result = Correction {
        image: raw.to_vec(),
        gain: record_gain.then(|| vec![[1.0; 3]; pixels]),
        paper: vec![false; pixels],
    };
    let count = support.iter().filter(|&&v| v).count();
    let minimum_seeds = 16.max(count / 100);
    if count < minimum_seeds {
        return Ok(result);
    }

    let short_edge = width.min(height);
    let window = envelope_window(short_edge, 0.018);
    let fine_window = envelope_window(short_edge, 0.009);
    let band = raster::band_size(width, height);
    let mut linear = raw.to_vec();
    raster::parallel_bands(linear.chunks_mut(band), |_, pixels| {
        for pixel in pixels {
            *pixel = pixel.map(srgb_to_linear);
        }
    });
    let envelope = estimate_envelope(&linear, support, width, height, window, fine_window)?;

    let eligible: Vec<_> = support
        .iter()
        .enumerate()
        .filter_map(|(i, &inside)| {
            (inside && envelope[i].iter().all(|&v| v >= ANCHOR_FLOOR)).then_some(i)
        })
        .collect();
    if eligible.len() < minimum_seeds {
        return Ok(result);
    }

    let mut chroma = vec![[0.; 3]; eligible.len()];
    raster::parallel_bands(chroma.chunks_mut(band), |index, chunk| {
        for (out, &i) in chunk.iter_mut().zip(&eligible[index * band..]) {
            *out = log_chroma(envelope[i]);
        }
    });
    let center: Rgb = std::array::from_fn(|c| median(chroma.iter().map(|rgb| rgb[c]).collect()));
    let mut bright_paper = vec![false; pixels];
    for (&i, chroma) in eligible.iter().zip(chroma) {
        let typical_color = (0..3).all(|c| (chroma[c] - center[c]).abs() <= 0.45);
        let bright = (0..3).all(|c| linear[i][c] / envelope[i][c].max(0.003) >= 0.8);
        bright_paper[i] = bright;
        result.paper[i] = typical_color && bright;
    }

    if result.paper.iter().filter(|&&v| v).count() < minimum_seeds {
        return Ok(result);
    }

    let target = srgb_to_linear(0.97);
    let dark_floor = target / BASE_GAIN_LIMIT;
    // A verified fold can put the two faces under differently colored light.
    // The wider tolerances still require connected paper and printed strokes.
    let color = ShadowColor {
        center,
        deviation: if folded { 0.8 } else { 0.45 },
        step: if folded { 0.24 } else { 0.14 },
    };
    let mut deep_shade =
        connected_shadow_anchors(raw, &linear, &envelope, support, color, width, dark_floor)?;
    if (folded || deep_shade.is_some()) && width.max(height) > 1200 {
        if let Some(preview) =
            preview_shadow_anchors(raw, &linear, support, color, width, dark_floor)?
        {
            if let Some(existing) = &mut deep_shade {
                for (anchor, preview) in existing.iter_mut().zip(preview) {
                    *anchor |= preview;
                }
            } else {
                deep_shade = Some(preview);
            }
        }
    }
    if let Some(shade) = &deep_shade {
        for (anchor, &dark) in result.paper.iter_mut().zip(shade) {
            *anchor |= dark;
        }
    }

    print::refine_paper(
        &linear,
        &envelope,
        &mut result.paper,
        bright_paper,
        width,
        height,
    );
    if let Some(shade) = &mut deep_shade {
        for (dark, &paper) in shade.iter_mut().zip(&result.paper) {
            *dark &= paper;
        }
    }
    let deep_shade_distance = deep_shade
        .as_ref()
        .filter(|shade| shade.iter().any(|&v| v))
        .map(|shade| nearest_seeds(shade, width, height));
    let preserve_highlights = folded && deep_shade_distance.is_some();

    let nearest = nearest_seeds(&result.paper, width, height);
    let grid = LightGrid::fit(&envelope, &result.paper, width, height, (window / 3).max(2));
    let correct = |i: usize, seed: usize| {
        let (x, y) = (i % width, i / width);
        let distance_to = |j| {
            let dx = x.abs_diff(j % width) as f32;
            let dy = y.abs_diff(j / width) as f32;
            (dx * dx + dy * dy).sqrt()
        };

        // Keep the full-resolution estimate on paper and around fine print.
        // In wide gaps use the continuous field, not one seed's color or a
        // return to the uncorrected exposure in the center of the print.
        let paper_distance = distance_to(seed);
        let blend = smoothstep(paper_distance / (0.75 * window as f32));
        let local = envelope[seed];
        let light = if blend > 0.0 {
            let smooth = grid.sample(x, y, width, height);
            std::array::from_fn(|c| local[c] + blend * (smooth[c] - local[c]))
        } else {
            local
        };

        // A wide illustration may interrupt a supported deep shadow. Allow
        // for the gap when measuring the distance back to shaded paper.
        let gain_limit = deep_shade_distance
            .as_ref()
            .map_or(BASE_GAIN_LIMIT, |nearest| {
                let gap = distance_to(nearest[i]) - 1.5 * paper_distance;
                let trust = 1.0 - smoothstep((gap / window as f32 - 0.5) / 2.0);
                BASE_GAIN_LIMIT + trust * (DEEP_SHADOW_GAIN_LIMIT - BASE_GAIN_LIMIT)
            });

        // Limit exposure once for all channels. Capping the weakest channel
        // separately would turn paper yellow under warm light. The absolute
        // safety limit still bounds amplification of the noisiest channel.
        let peak = light.into_iter().fold(0.0, f32::max);
        let floor = light.into_iter().fold(1.0, f32::min);
        let white = target
            .min(gain_limit * peak)
            .min(DEEP_SHADOW_GAIN_LIMIT * floor);
        let gain = light.map(|value| white / value.max(1e-6));
        let mut gain = reduce_grain(
            &linear,
            support,
            width,
            i,
            gain,
            result.paper[i].then_some(white),
        );
        if preserve_highlights {
            // Compress the brightest colors together before encoding, so gains
            // above the normal limit don't clip individual RGB channels.
            let brightest = (0..3).map(|c| linear[i][c] * gain[c]).fold(0.0, f32::max);
            let scale = highlight_scale(brightest);
            gain = gain.map(|value| value * scale);
        }
        let rgb = std::array::from_fn(|c| linear_to_srgb(linear[i][c] * gain[c]));
        (rgb, gain)
    };

    let mut gains = result
        .gain
        .as_deref_mut()
        .unwrap_or_default()
        .chunks_mut(band);
    let bands = result
        .image
        .chunks_mut(band)
        .map(|pixels| (pixels, gains.next()));
    raster::parallel_bands(bands, |index, (pixels, mut gains)| {
        for (offset, pixel) in pixels.iter_mut().enumerate() {
            let i = index * band + offset;
            if support[i] {
                let (rgb, gain) = correct(i, nearest[i]);
                *pixel = rgb;
                if let Some(recorded) = &mut gains {
                    recorded[offset] = gain;
                }
            }
        }
    });

    if preserve_highlights {
        glare::restore(&mut result, raw, support, width, height)?;
    }

    Ok(result)
}

// Work in the same linear space as the illumination estimate. Applying the
// center gain to the whole neighborhood keeps jumps in the light field out
// of the color differences. Return the effective gain for the diagnostic map.
fn reduce_grain(
    linear: &[Rgb],
    support: &[bool],
    width: usize,
    i: usize,
    gain: Rgb,
    paper_white: Option<f32>,
) -> Rgb {
    let level = |[r, g, b]: Rgb| (r + 2.0 * g + b) * 0.25;
    let mut pixel: Rgb = std::array::from_fn(|c| gain[c] * linear[i][c]);
    // Avoid unstable ratios in deep blacks and already clipped highlights.
    if pixel.iter().any(|&v| !(0.043..1.0).contains(&v)) {
        return gain;
    }
    let luma = level(pixel);
    let x = i % width;
    if x > 0 && x + 1 < width && i >= width && i + width < linear.len() {
        let mut sum = [0.0; 3];
        let mut total = 1.0;
        let scale = 76.0 / (luma + 0.07);
        for row in [i - width, i, i + width] {
            for j in row - 1..=row + 1 {
                if j == i || !support[j] {
                    continue;
                }
                let delta: Rgb = std::array::from_fn(|c| gain[c] * (linear[j][c] - linear[i][c]));
                // Project out brightness changes along the current RGB vector.
                // Shading a saturated color must not change its hue.
                let dl = level(delta);
                let tint: Rgb = std::array::from_fn(|c| delta[c] - dl * pixel[c] / luma);
                let distance = tint.iter().map(|d| d * d).sum::<f32>() + 0.49 * dl * dl;
                let weight = (1.0 - distance * scale).max(0.0);
                for (value, d) in sum.iter_mut().zip(tint) {
                    *value += weight * d;
                }
                total += weight;
            }
        }
        for (value, adjustment) in pixel.iter_mut().zip(sum) {
            *value += adjustment / total;
        }
    }

    // Morphological closing favors the bright tail of noisy paper. Recenter
    // near-neutral measurements, tapering out at ink and colored details.
    if let Some(white) = paper_white {
        let low = pixel.into_iter().fold(1.0, f32::min);
        let high = pixel.into_iter().fold(0.0, f32::max);
        let strength = smoothstep((low - 0.63) / 0.19) * smoothstep((0.127 - (high - low)) / 0.09);
        pixel = pixel.map(|v| v + strength * (0.83 * (luma - v) + 0.54 * (white - luma)));
    }
    std::array::from_fn(|c| {
        (pixel[c] / linear[i][c])
            .clamp(0.79 * gain[c], (1.18 * gain[c]).min(DEEP_SHADOW_GAIN_LIMIT))
    })
}

fn highlight_scale(brightest: f32) -> f32 {
    const START: f32 = 0.84;
    let excess = brightest - START;
    if excess <= 0.0 {
        return 1.0;
    }
    (START + (1.0 - START) * excess / (excess + 1.0 - START)) / brightest
}

fn smoothstep(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Default)]
struct ShadowCell {
    area: usize,
    samples: usize,
    dark: usize,
    minimum: f32,
    log_luma: f32,
    chroma: Rgb,
}

#[derive(Clone, Copy)]
struct ShadowColor {
    center: Rgb,
    deviation: f32,
    step: f32,
}

fn preview_shadow_anchors(
    raw: &[Rgb],
    full_linear: &[Rgb],
    support: &[bool],
    color: ShadowColor,
    width: usize,
    dark_floor: f32,
) -> Result<Option<Vec<bool>>> {
    let height = raw.len() / width;
    // At higher output sizes, stroke connectivity can change even though the
    // scene is the same. Check the fold's paper anchors at a fixed scale too.
    let scale = 1200.0 / width.max(height) as f64;
    let (w, h) = (
        (width as f64 * scale).round() as usize,
        (height as f64 * scale).round() as usize,
    );
    let mut pixels = Vec::with_capacity(w * h);
    let mut valid = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let x0 = x * width / w;
            let x1 = (x + 1) * width / w;
            let y0 = y * height / h;
            let y1 = (y + 1) * height / h;
            let mut rgb = [0.0; 3];
            let mut count = 0;
            for row in y0..y1 {
                for i in row * width + x0..row * width + x1 {
                    if support[i] {
                        count += 1;
                        for (sum, value) in rgb.iter_mut().zip(raw[i]) {
                            *sum += value;
                        }
                    }
                }
            }

            pixels.push(rgb.map(|c| c / count.max(1) as f32));
            valid.push(2 * count > (x1 - x0) * (y1 - y0));
        }
    }

    if !valid.iter().any(|&inside| inside) {
        return Ok(None);
    }

    let mut linear = pixels.clone();
    raster::parallel_bands(linear.chunks_mut(raster::band_size(w, h)), |_, chunk| {
        for pixel in chunk {
            *pixel = pixel.map(srgb_to_linear);
        }
    });
    let envelope = estimate_envelope(
        &linear,
        &valid,
        w,
        h,
        envelope_window(w.min(h), 0.018),
        envelope_window(w.min(h), 0.009),
    )?;
    let Some(anchors) =
        connected_shadow_anchors(&pixels, &linear, &envelope, &valid, color, w, dark_floor)?
    else {
        return Ok(None);
    };

    // Transfer only the confidence in the paper. Keep the fine-resolution
    // light estimate and exclude any ink or unsupported pixels inside a cell.
    let mut result = vec![false; raw.len()];
    for (i, accepted) in result.iter_mut().enumerate() {
        let x = ((i % width + 1) * w - 1) / width;
        let y = ((i / width + 1) * h - 1) / height;
        *accepted = support[i]
            && anchors[y * w + x]
            && (0..3).all(|c| full_linear[i][c] >= 0.8 * envelope[y * w + x][c]);
    }
    Ok(result.iter().any(|&anchor| anchor).then_some(result))
}

fn connected_shadow_anchors(
    raw: &[Rgb],
    linear: &[Rgb],
    envelope: &[Rgb],
    support: &[bool],
    color: ShadowColor,
    width: usize,
    dark_floor: f32,
) -> Result<Option<Vec<bool>>> {
    // A deep shadow can have the same level as black ink. Only give it extra
    // gain if broad areas of paper lead from a safely exposed anchor down to
    // it without crossing a strong change in brightness or color.
    let height = linear.len() / width;
    let window = envelope_window(width.min(height), 0.018);
    let (cols, rows) = (width.div_ceil(window), height.div_ceil(window));
    let xs: Vec<_> = (0..width)
        .map(|x| ((2 * x + 1) * cols) / (2 * width))
        .collect();
    let ys: Vec<_> = (0..height)
        .map(|y| ((2 * y + 1) * rows) / (2 * height))
        .collect();
    let cell_at = |i: usize| ys[i / width] * cols + xs[i % width];

    let mut cells = vec![ShadowCell::default(); cols * rows];
    let mut candidates = vec![false; linear.len()];
    // Assign whole cell rows to workers. The sums within each cell must
    // retain their scanline order, including for non-divisible dimensions.
    let bands = raster::band_size(width, height).div_ceil(width);
    let cell_rows = rows.div_ceil(height.div_ceil(bands));
    let mut rest = &mut candidates[..];
    let mut first = 0;
    let groups = cells
        .chunks_mut(cols * cell_rows)
        .enumerate()
        .map(|(index, cells)| {
            let end = ys.partition_point(|&y| y < (index + 1) * cell_rows) * width;
            let start = first;
            first = end;
            let (pixels, tail) = std::mem::take(&mut rest).split_at_mut(end - start);
            rest = tail;
            (start, cells, pixels)
        });
    raster::parallel_bands(groups, |index, (start, cells, pixels)| {
        for (pos, candidate) in pixels.iter_mut().enumerate() {
            let i = start + pos;
            let cell = &mut cells[cell_at(i) - index * cols * cell_rows];
            cell.area += 1;
            let value = envelope[i];
            let minimum = value.into_iter().fold(f32::INFINITY, f32::min);
            if !support[i] || minimum < 0.007 || (0..3).any(|c| linear[i][c] < 0.8 * value[c]) {
                continue;
            }

            let chroma = log_chroma(value);
            if (0..3).any(|c| (chroma[c] - color.center[c]).abs() > color.deviation) {
                continue;
            }

            cell.samples += 1;
            cell.minimum += minimum;
            cell.log_luma += (value.iter().sum::<f32>() / 3.0).ln();
            for (sum, value) in cell.chroma.iter_mut().zip(chroma) {
                *sum += value;
            }

            let dark = minimum < dark_floor;
            *candidate = dark;
            cell.dark += usize::from(dark);
        }
    });
    let dark_pixels = cells.iter().map(|cell| cell.dark).sum::<usize>();
    if dark_pixels < linear.len() / 150 {
        return Ok(None);
    }

    let reliable = |cell: ShadowCell| cell.samples > 0 && cell.samples * 100 >= cell.area * 46;
    let mut visited = vec![false; cells.len()];
    let mut queue = std::collections::VecDeque::new();
    for (i, cell) in cells.iter_mut().enumerate() {
        if cell.samples == 0 {
            continue;
        }

        let n = cell.samples as f32;
        cell.minimum /= n;
        cell.log_luma /= n;
        cell.chroma = cell.chroma.map(|c| c / n);
        if reliable(*cell) && cell.minimum >= dark_floor {
            visited[i] = true;
            queue.push_back(i);
        }
    }

    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % cols, i / cols);
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < cols).then_some(i + 1),
            (y > 0).then(|| i - cols),
            (y + 1 < rows).then_some(i + cols),
        ]
        .into_iter()
        .flatten()
        {
            if !visited[j]
                && reliable(cells[j])
                && (cells[i].log_luma - cells[j].log_luma).abs() <= 0.36
                && (0..3).all(|c| (cells[i].chroma[c] - cells[j].chroma[c]).abs() <= color.step)
            {
                queue.push_back(j);
                visited[j] = true;
            }
        }
    }

    if !visited
        .iter()
        .zip(&cells)
        .any(|(&v, cell)| v && cell.dark * 10 >= cell.area)
    {
        return Ok(None);
    }

    let centers = shadow_strokes(raw, width, height, window)?;
    let mut strokes = vec![0; cells.len()];
    for &(x, y) in &centers {
        strokes[cell_at(y * width + x)] += 1;
    }

    let mut coherent = coherent_shadow_regions(&cells, &visited, &strokes, cols, rows);
    if coherent.iter().any(|&confirmed| confirmed) {
        let text = text_rows(centers, window, cols * rows, |x, y| cell_at(y * width + x));
        follow_shadow_text(&cells, &mut coherent, &text, cols, rows);
    }
    let mut any = false;
    for (i, dark) in candidates.iter_mut().enumerate() {
        *dark &= coherent[cell_at(i)];
        any |= *dark;
    }

    Ok(any.then_some(candidates))
}

fn shadow_strokes(
    raw: &[Rgb],
    width: usize,
    height: usize,
    window: usize,
) -> Result<Vec<(usize, usize)>> {
    let luma: Vec<_> = raw
        .iter()
        .map(|&[r, g, b]| 0.299 * r + 0.587 * g + 0.114 * b)
        .collect();
    let gray = Mat::new_rows_cols_with_data(height as i32, width as i32, &luma)?;
    let mut mean = Mat::default();
    imgproc::blur_def(&gray, &mut mean, Size::new(window as i32, window as i32))?;

    // Relative contrast still finds small strokes at low exposure.
    let ink: Vec<_> = luma
        .iter()
        .zip(mean.data_typed::<f32>()?)
        .map(|(&v, &m)| u8::from(v < 0.82 * m))
        .collect();
    let ink = Mat::new_rows_cols_with_data(height as i32, width as i32, &ink)?;
    let (mut labels, mut stats, mut centroids) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::connected_components_with_stats_def(&ink, &mut labels, &mut stats, &mut centroids)?;

    let scale = width.max(height) as f32 / 1200.0;
    Ok(stats
        .data_typed::<i32>()?
        .chunks_exact(5)
        .skip(1)
        .filter_map(|row| {
            let [x, y, w, h, area] = <[i32; 5]>::try_from(row).ok()?;
            let (ww, hh) = (w as f32, h as f32);
            ((5.0 * scale..=25.0 * scale).contains(&hh)
                && ww >= 2.0 * scale
                && ww <= 1.4 * hh
                && area as f32 > 0.15 * ww * hh)
                .then_some(((x + w / 2) as usize, (y + h / 2) as usize))
        })
        .collect())
}

fn coherent_shadow_regions(
    cells: &[ShadowCell],
    reachable: &[bool],
    strokes: &[usize],
    cols: usize,
    rows: usize,
) -> Vec<bool> {
    let mut open: Vec<_> = cells
        .iter()
        .zip(reachable)
        .map(|(cell, &reached)| reached && cell.dark > 0 && cell.dark * 10 >= cell.area)
        .collect();
    let mut coherent = vec![false; cells.len()];
    let mut component = Vec::new();

    for i in 0..cells.len() {
        if !open[i] {
            continue;
        }

        component.clear();
        component.push(i);
        open[i] = false;
        let mut head = 0;
        let (mut x_sum, mut y_sum, mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut near_margin = 0;
        let mut stroke_count = 0;
        let mut stroke_cells = 0;
        while head < component.len() {
            let index = component[head];
            let (x, y) = (index % cols, index / cols);
            head += 1;

            let (u, v) = (x as f64, y as f64);
            x_sum += u;
            y_sum += v;
            xx += u * u;
            xy += u * v;
            yy += v * v;
            near_margin += usize::from(x.min(cols - 1 - x).min(y.min(rows - 1 - y)) <= 1);
            stroke_count += strokes[index];
            stroke_cells += usize::from(strokes[index] > 0);

            for ny in y.saturating_sub(1)..=(y + 1).min(rows - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(cols - 1) {
                    let j = ny * cols + nx;
                    if open[j] {
                        open[j] = false;
                        component.push(j);
                    }
                }
            }
        }

        // Many small strokes spread across the region support the inference
        // of dark paper under ink, not a dark object in a printed photo.
        if component.len() < 25 || stroke_cells < 6 || stroke_count * 4 < component.len() {
            continue;
        }

        // An interior photographic gradient may also connect to paper via
        // similarly colored pixels. Require either darkness at the sheet
        // margin or a long, narrow interior feature consistent with a crease.
        let n = component.len() as f64;
        let (xx, xy, yy) = (
            xx / n - (x_sum / n).powi(2),
            xy / n - x_sum * y_sum / (n * n),
            yy / n - (y_sum / n).powi(2),
        );
        let spread = (xx - yy).hypot(2.0 * xy);
        let major = 0.5 * (xx + yy + spread);
        let minor = 0.5 * (xx + yy - spread);
        let crease = major >= 16.0 && major >= 11.0 * minor.max(0.25);
        if near_margin >= 6 || crease {
            for &j in &component {
                coherent[j] = true;
            }
        }
    }

    coherent
}

// Strokes aligned in rows support shaded paper even if individual cells
// contain too much print to connect to the bright side on their own.
fn text_rows(
    mut strokes: Vec<(usize, usize)>,
    window: usize,
    cells: usize,
    cell_at: impl Fn(usize, usize) -> usize,
) -> Vec<bool> {
    strokes.sort_unstable_by_key(|&(_, y)| y);
    let mut text = vec![false; cells];
    let dy = (window / 7).max(1);
    for &(x, y) in &strokes {
        let first = strokes.partition_point(|&(_, row)| row < y.saturating_sub(dy));
        let last = strokes.partition_point(|&(_, row)| row <= y + dy);
        let aligned = strokes[first..last]
            .iter()
            .filter(|&&(col, _)| col.abs_diff(x) <= 3 * window);
        if aligned.count() >= 4 {
            text[cell_at(x, y)] = true;
        }
    }
    text
}

fn follow_shadow_text(
    cells: &[ShadowCell],
    coherent: &mut [bool],
    text: &[bool],
    cols: usize,
    rows: usize,
) {
    // Limit propagation to cells that still contain matching paper samples.
    // Nearby text rows permit a small gap in the detected strokes.
    let mut queue: std::collections::VecDeque<_> = coherent
        .iter()
        .enumerate()
        .filter_map(|(i, &confirmed)| confirmed.then_some(i))
        .collect();
    while let Some(i) = queue.pop_front() {
        let (x, y) = (i % cols, i / cols);
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < cols).then_some(i + 1),
            (y > 0).then(|| i - cols),
            (y + 1 < rows).then_some(i + cols),
        ]
        .into_iter()
        .flatten()
        {
            let a = cells[i];
            let b = cells[j];
            if coherent[j]
                || b.dark * 6 < b.area
                || b.samples * 100 < b.area * 28
                || (a.log_luma - b.log_luma).abs() > 0.24
                || (0..3).any(|c| (a.chroma[c] - b.chroma[c]).abs() > 0.17)
            {
                continue;
            }

            let (x, y) = (j % cols, j / cols);
            let staggered = (y.saturating_sub(2)..=(y + 2).min(rows - 1))
                .filter(|&r| {
                    (x.saturating_sub(1)..=(x + 1).min(cols - 1)).any(|c| text[r * cols + c])
                })
                .count();
            if staggered >= 2 {
                coherent[j] = true;
                queue.push_back(j);
            }
        }
    }
}

struct LightGrid {
    width: usize,
    height: usize,
    values: Vec<Rgb>,
}

impl LightGrid {
    fn fit(envelope: &[Rgb], paper: &[bool], width: usize, height: usize, step: usize) -> Self {
        let cols = width.div_ceil(step);
        let rows = height.div_ceil(step);
        let mut values = vec![[0.0; 3]; cols * rows];
        let mut samples = vec![0; values.len()];
        let mut coverage = vec![0; values.len()];

        for (i, (&valid, &value)) in paper.iter().zip(envelope).enumerate() {
            let x = ((2 * (i % width) + 1) * cols) / (2 * width);
            let y = ((2 * (i / width) + 1) * rows) / (2 * height);
            let j = y * cols + x;
            coverage[j] += 1;
            if valid {
                samples[j] += 1;
                for (sum, v) in values[j].iter_mut().zip(value) {
                    *sum += v;
                }
            }
        }

        // Ignore isolated pixels in mostly print-covered cells. If all cells
        // are sparse, use the average of the available anchors instead.
        let fixed: Vec<_> = samples
            .iter()
            .zip(coverage)
            .map(|(&n, area)| n > 0 && n * 8 >= area)
            .collect();
        if !fixed.iter().any(|&known| known) {
            let mut mean = [0.0; 3];
            for value in &values {
                for (sum, v) in mean.iter_mut().zip(value) {
                    *sum += v;
                }
            }
            let total = samples.iter().sum::<usize>() as f32;
            values.fill(mean.map(|v| v / total));
        } else {
            for (value, n) in values.iter_mut().zip(samples) {
                if n > 0 {
                    *value = value.map(|v| v / n as f32);
                }
            }
            let fill = |grid: &mut [Rgb]| {
                diffuse_light(grid, &fixed, cols, rows);
                print::extend_profiles(grid, &fixed, cols, rows);
            };
            if let Some(profile) = directional::estimate(&values, &fixed, cols, rows) {
                // Diffuse just the residual. Keep the actual paper measurements
                // and restore the directional component only inside the gaps.
                let mut residual: Vec<Rgb> = values
                    .iter()
                    .zip(&profile)
                    .map(|(v, p)| std::array::from_fn(|c| v[c] / p[c]))
                    .collect();
                fill(&mut residual);
                for (i, value) in values.iter_mut().enumerate() {
                    if !fixed[i] {
                        *value = std::array::from_fn(|c| residual[i][c] * profile[i][c]);
                    }
                }
            } else {
                fill(&mut values);
            }
        }

        Self {
            width: cols,
            height: rows,
            values,
        }
    }

    fn sample(&self, x: usize, y: usize, width: usize, height: usize) -> Rgb {
        let coord = |pos, extent, cells| {
            ((pos as f32 + 0.5) * cells as f32 / extent as f32 - 0.5).clamp(0.0, (cells - 1) as f32)
        };
        let gx = coord(x, width, self.width);
        let gy = coord(y, height, self.height);
        let (x0, y0) = (gx as usize, gy as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let dx = gx - x0 as f32;
        let dy = gy - y0 as f32;
        let top = &self.values[y0 * self.width..];
        let bottom = &self.values[y1 * self.width..];

        std::array::from_fn(|c| {
            let a = top[x0][c] + dx * (top[x1][c] - top[x0][c]);
            let b = bottom[x0][c] + dx * (bottom[x1][c] - bottom[x0][c]);
            a + dy * (b - a)
        })
    }
}

fn diffuse_light(values: &mut [Rgb], fixed: &[bool], cols: usize, rows: usize) {
    let nearest = nearest_seeds(fixed, cols, rows);
    let mut free = [Vec::new(), Vec::new()];
    for (i, &known) in fixed.iter().enumerate() {
        if known {
            continue;
        }

        values[i] = values[nearest[i]];
        let (x, y) = (i % cols, i / cols);
        let mut neighbors = [i; 4];
        let mut count = 0;
        for j in [
            (x > 0).then(|| i - 1),
            (x + 1 < cols).then_some(i + 1),
            (y > 0).then(|| i - cols),
            (y + 1 < rows).then_some(i + cols),
        ]
        .into_iter()
        .flatten()
        {
            neighbors[count] = j;
            count += 1;
        }
        free[(x + y) % 2].push((i, neighbors, count));
    }

    // Solve the discrete Laplace equation with the measured cells fixed and
    // no flux through the grid edges. The result has no nearest-seed seams
    // or new extrema in the unmeasured region (up to solver tolerance).
    for _ in 0..512 {
        let mut max_change = 0.0f32;
        for &(i, neighbors, count) in free.iter().flatten() {
            let mut mean = [0.0; 3];
            for &j in &neighbors[..count] {
                for (sum, v) in mean.iter_mut().zip(values[j]) {
                    *sum += v;
                }
            }
            for (v, sum) in values[i].iter_mut().zip(mean) {
                let change = 1.85 * (sum / count as f32 - *v);
                *v += change;
                max_change = max_change.max(change.abs());
            }
        }
        if max_change < 2e-5 {
            break;
        }
    }
}

fn envelope_window(short_edge: usize, fraction: f64) -> usize {
    ((fraction * short_edge as f64).round_ties_even() as usize).max(7) | 1
}

fn estimate_envelope(
    linear: &[Rgb],
    support: &[bool],
    width: usize,
    height: usize,
    window: usize,
    fine_window: usize,
) -> Result<Vec<Rgb>> {
    // Out-of-bounds white fill must not participate in morphological closing.
    let filled;
    let input = if support.iter().all(|&v| v) {
        linear
    } else {
        filled = nearest_seeds(support, width, height)
            .into_iter()
            .map(|i| linear[i])
            .collect::<Vec<_>>();
        &filled
    };
    let mut envelope = envelope::close(input, width, window)?;
    if fine_window >= window {
        return Ok(envelope);
    }

    // A broad window removes print reliably but bridges narrow shadow troughs.
    // Recover a finer estimate only on a contiguous area that already looks
    // like exposed paper and differs from the coarse estimate mainly in luma.
    let fine = envelope::close(input, width, fine_window)?;
    let candidates: Vec<u8> = envelope
        .iter()
        .zip(&fine)
        .zip(linear.iter().zip(support))
        .map(|((coarse, fine), (pixel, &inside))| {
            if !inside {
                return 0;
            }

            let ratio: Rgb = std::array::from_fn(|c| fine[c] / coarse[c].max(0.003));
            let min = ratio.into_iter().fold(f32::INFINITY, f32::min);
            let max = ratio.into_iter().fold(f32::NEG_INFINITY, f32::max);
            let paper = (0..3).all(|c| pixel[c] / fine[c].max(0.003) > 0.88);
            let moderate_shadow = min > 0.62 && ratio.iter().sum::<f32>() / 3.0 < 0.97;
            let little_color_change = max - min < 0.10;

            u8::from(paper && moderate_shadow && little_color_change)
        })
        .collect();

    let mask = Mat::new_rows_cols_with_data(height as i32, width as i32, &candidates)?;
    let neighborhood =
        imgproc::get_structuring_element_def(imgproc::MORPH_ELLIPSE, Size::new(3, 3))?;
    let mut connected = Mat::default();
    imgproc::morphology_ex_def(&mask, &mut connected, imgproc::MORPH_OPEN, &neighborhood)?;

    for ((coarse, fine), &accepted) in envelope
        .iter_mut()
        .zip(fine)
        .zip(connected.data_typed::<u8>()?)
    {
        if accepted != 0 {
            *coarse = fine;
        }
    }

    Ok(envelope)
}

/// Exact squared Euclidean feature transform. On a tie use the first seed
/// in column-major order, matching SciPy's axis traversal in the reference.
fn nearest_seeds(mask: &[bool], width: usize, height: usize) -> Vec<usize> {
    let absent = usize::MAX;
    let mut columns = vec![absent; mask.len()];
    let mut previous = vec![absent; width];

    for y in 0..height {
        for (x, prior) in previous.iter_mut().enumerate() {
            let i = y * width + x;
            if mask[i] {
                *prior = i;
            }
            columns[i] = *prior;
        }
    }

    previous.fill(absent);
    for y in (0..height).rev() {
        for (x, prior) in previous.iter_mut().enumerate() {
            let i = y * width + x;
            if mask[i] {
                *prior = i;
            }

            let above = columns[i];
            let below = *prior;
            if below != absent && (above == absent || below - i < i - above) {
                columns[i] = below;
            }
        }
    }

    // Each column contributes one distance parabola to a row. Keep the
    // lower envelope and the first integer x where each new parabola wins.
    let band = raster::band_size(width, height);
    raster::parallel_bands(columns.chunks_mut(band), |index, rows| {
        // Keep the seed with its parabola so the output can overwrite the
        // row in place. Compute each vertical distance just once.
        let mut hull: Vec<(usize, i64, i64, usize)> = Vec::with_capacity(width);
        for (dy, row) in rows.chunks_exact_mut(width).enumerate() {
            let y = index * band / width + dy;
            if mask[y * width..][..width].iter().all(|&v| v) {
                continue;
            }
            hull.clear();
            for (x, &seed) in row.iter().enumerate() {
                if seed == absent {
                    continue;
                }
                let dy = y.abs_diff(seed / width) as i64;
                let offset = dy * dy + x as i64 * x as i64;
                let mut first = i64::MIN;
                while let Some(&(p, start, prior, _)) = hull.last() {
                    first = (offset - prior).div_euclid(2 * (x - p) as i64) + 1;
                    if first > start {
                        break;
                    }
                    hull.pop();
                }

                if hull.is_empty() {
                    first = i64::MIN;
                }
                hull.push((x, first, offset, seed));
            }
            let mut active = 0;
            for (x, value) in row.iter_mut().enumerate() {
                while hull
                    .get(active + 1)
                    .is_some_and(|&(_, start, _, _)| start <= x as i64)
                {
                    active += 1;
                }
                *value = hull[active].3;
            }
        }
    });

    columns
}

pub fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

pub(crate) fn linear_to_srgb(value: f32) -> f32 {
    let value = value.min(1.0);
    if value <= 0.0031308 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn log_chroma(values: Rgb) -> Rgb {
    let logs = values.map(|v| v.max(0.003).ln());
    let mean = logs.iter().sum::<f32>() / 3.0;
    logs.map(|v| v - mean)
}

fn median(mut values: Vec<f32>) -> f32 {
    let middle = values.len() / 2;
    let even = values.len() % 2 == 0;
    let (lower, middle, _) = values.select_nth_unstable_by(middle, f32::total_cmp);
    if even {
        (lower.iter().copied().max_by(f32::total_cmp).unwrap() + *middle) / 2.0
    } else {
        *middle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extends_shadow_through_shaded_text_without_crossing_a_color_boundary() {
        let (cols, rows) = (8, 8);
        let mut cells = vec![
            ShadowCell {
                area: 100,
                samples: 36,
                dark: 30,
                minimum: 0.06,
                log_luma: -2.0,
                chroma: [0.3, 0.0, -0.3]
            };
            cols * rows
        ];
        let mut coherent = vec![false; cells.len()];
        coherent[3 * cols + 1] = true;
        let mut text = vec![false; cells.len()];
        for y in 2..6 {
            for x in 2..cols {
                text[y * cols + x] = true;
                if x >= 5 {
                    cells[y * cols + x].chroma = [-0.3, 0.0, 0.3];
                }
            }
        }
        let mut unsupported = coherent.clone();
        follow_shadow_text(
            &cells,
            &mut unsupported,
            &vec![false; cols * rows],
            cols,
            rows,
        );
        assert_eq!(unsupported, coherent);
        follow_shadow_text(&cells, &mut coherent, &text, cols, rows);
        assert!(coherent[3 * cols + 4]);
        assert!(!coherent[3 * cols + 5]);
    }

    #[test]
    fn nearest_seeds_across_bands_preserves_ties_and_full_rows() {
        let (w, h) = (307, 271);
        let mut mask = vec![false; w * h];
        mask[131 * w..132 * w].fill(true);
        mask[12 * w + 15] = true;
        mask[12 * w + 141] = true;
        mask[250 * w + 245] = true;
        let result = nearest_seeds(&mask, w, h);
        for (i, &got) in result.iter().enumerate() {
            let expected = [131 * w + i % w, 12 * w + 15, 12 * w + 141, 250 * w + 245]
                .into_iter()
                .min_by_key(|&j| {
                    (
                        (i % w).abs_diff(j % w).pow(2) + (i / w).abs_diff(j / w).pow(2),
                        j % w,
                        j / w,
                    )
                })
                .unwrap();
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn feature_transform_matches_brute_force_with_reference_ties() {
        for bits in 1..(1 << 9) {
            let mask: Vec<_> = (0..9).map(|i| bits & (1 << i) != 0).collect();
            let got = nearest_seeds(&mask, 3, 3);
            for (i, &nearest) in got.iter().enumerate() {
                let expected = (0usize..9).filter(|&j| mask[j]).min_by_key(|&j| {
                    let dx = (i % 3).abs_diff(j % 3);
                    let dy = (i / 3).abs_diff(j / 3);
                    (dx * dx + dy * dy, j % 3, j / 3)
                });
                assert_eq!(Some(nearest), expected);
            }
        }
    }

    #[test]
    fn classical_uses_rgb_gains_and_preserves_unavailable_pixels() -> Result<()> {
        let mut raw = vec![[0.50, 0.45, 0.60]; 100];
        let mut support = vec![true; 100];
        raw[42] = [0.18, 0.2, 0.3];
        raw[0] = [1.0; 3];
        support[0] = false;

        let result = classical(&raw, &support, 10, 10, true, false)?;
        let gain = result.gain.as_ref().unwrap();
        let lean = classical(&raw, &support, 10, 10, false, false)?;

        assert!(lean.gain.is_none());
        assert_eq!(lean.image, result.image);
        assert_eq!(lean.paper, result.paper);
        assert_eq!(result.image[0], raw[0]);
        assert_eq!(gain[0], [1.0; 3]);
        assert_ne!(gain[42][0], gain[42][1]);
        assert!(result.image[42].iter().all(|&v| v < 0.97));
        assert!(result.image[99].iter().all(|&v| (v - 0.97).abs() < 1e-6));
        assert!(!result.paper[42]);
        Ok(())
    }

    #[test]
    fn narrow_crease_does_not_turn_dark_print_into_paper() -> Result<()> {
        let (width, height) = (936, 160);
        let mut raw = vec![[0.0; 3]; width * height];

        // Use explicit envelope sizes below so the fixture can stay short.
        for y in 0..height {
            for x in 0..width {
                let dx = (x as f32 - 470.0 - 0.30 * y as f32) / 6.0;
                let light = 0.60 + 0.10 * y as f32 / height as f32 - 0.18 * (-0.5 * dx * dx).exp();
                let print = if (40..75).contains(&y) && (490..494).contains(&x) {
                    [0.12, 0.20, 0.30]
                } else {
                    [1.0; 3]
                };

                raw[y * width + x] = print.map(|value| value * light);
            }
        }

        let support = vec![true; raw.len()];
        let coarse = estimate_envelope(&raw, &support, width, height, 17, 17)?;
        let refined = estimate_envelope(&raw, &support, width, height, 17, 9)?;
        let center = 125 * width + 508;
        let ink = 55 * width + 492;
        let clean = 125 * width + 590;

        let error = |estimate: Rgb| (estimate[0] - raw[center][0]).abs();
        assert!(error(refined[center]) < 0.5 * error(coarse[center]));
        assert_eq!(refined[ink], coarse[ink]);
        assert_eq!(refined[clean], coarse[clean]);

        Ok(())
    }

    #[test]
    fn recovers_paper_in_deep_shade_without_whitening_ink() -> Result<()> {
        let (width, height) = (480, 640);
        let mut raw = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let t = x as f32 / (width - 1) as f32;
                let light = 0.42 * (-2.8 * t).exp();
                let ink = x % 14 < 2 && y % 15 < 8;
                let reflectance = if ink { [0.09, 0.07, 0.11] } else { [1.0; 3] };
                raw.push(reflectance.map(|v| linear_to_srgb(v * light)));
            }
        }

        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        let gain = result.gain.as_ref().unwrap();
        let paper = 300 * width + 468;
        let ink = 300 * width + 463;
        assert!(gain[paper][0] > 20.0);
        assert!(result.image[paper].iter().all(|&c| c > 0.94));
        assert!(result.image[ink].iter().all(|&c| c < 0.42));
        assert!(!result.paper[ink]);
        Ok(())
    }

    #[test]
    fn supported_fold_corrects_colored_shadow_with_headroom_for_highlights() -> Result<()> {
        let (width, height) = (480, 640);
        let mut raw = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let t = x as f32 / (width - 1) as f32;
                let light = 0.42 * (-2.45 * t).exp();
                let cast = 0.67 * smoothstep((t - 0.53) / 0.40);
                let ink = x % 14 < 2 && y % 15 < 8;
                let reflectance = if ink { 0.08 } else { 1.0 };
                raw.push(
                    [cast.exp(), 1.0, (-cast).exp()]
                        .map(|channel| linear_to_srgb(channel * reflectance * light)),
                );
            }
        }

        let support = vec![true; raw.len()];
        let regular = classical(&raw, &support, width, height, false, false)?;
        let folded = classical(&raw, &support, width, height, true, true)?;
        let paper = 300 * width + 468;
        let ink = 300 * width + 463;
        assert!(
            folded.image[paper][2] > regular.image[paper][2] + 0.15,
            "regular={:?}, folded={:?}",
            regular.image[paper],
            folded.image[paper]
        );
        assert!(folded.image[paper].iter().all(|&channel| channel > 0.91));
        assert!(folded.image[ink].iter().all(|&channel| channel < 0.42));
        assert!(!folded.paper[ink]);

        assert_eq!(highlight_scale(0.7), 1.0);
        let peak = |value| value * highlight_scale(value);
        assert!(peak(0.99) < peak(1.35) && peak(1.35) < peak(2.0) && peak(2.0) < 1.0);
        Ok(())
    }

    #[test]
    fn dark_gradient_inside_a_printed_panel_keeps_the_gain_limit() -> Result<()> {
        let (width, height) = (480, 640);
        let mut raw = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let panel = (70..410).contains(&x) && (135..500).contains(&y);
                let level = if panel {
                    let t = (x - 70) as f32 / 340.0;
                    0.42 * (-2.8 * t).exp()
                } else {
                    0.42
                };
                raw.push([linear_to_srgb(level); 3]);
            }
        }

        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        let gain = result.gain.as_ref().unwrap();
        let dark_print = 300 * width + 390;
        assert!(gain[dark_print][0] <= BASE_GAIN_LIMIT);
        assert!(result.image[dark_print][0] < 0.60);
        Ok(())
    }

    #[test]
    fn warm_paper_does_not_turn_yellow_at_the_exposure_limit() -> Result<()> {
        let (width, height) = (240, 160);
        let mut raw = Vec::new();
        for _ in 0..height {
            for x in 0..width {
                let light = 0.3 - 0.17 * x as f32 / width as f32;
                raw.push([1.0, 0.73, 0.43].map(|c| linear_to_srgb(c * light)));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        for [r, g, b] in result.image {
            assert!((r - b).abs() < 0.005 && (g - b).abs() < 0.005 && b > 0.94);
        }
        Ok(())
    }

    #[test]
    fn pastel_picture_keeps_its_neutral_details_under_colored_light() -> Result<()> {
        let (width, height) = (400, 320);
        let mut raw = Vec::new();
        let mut expected = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let u = x as f32 / width as f32;
                let v = y as f32 / height as f32;
                let light = [0.48 + 0.12 * u, 0.45 + 0.14 * v, 0.39 + 0.11 * u];
                let ink = if (142..235).contains(&x) && (95..210).contains(&y) {
                    [0.54; 3]
                } else if (50..350).contains(&x) && (32..278).contains(&y) {
                    [0.65 + 0.12 * u, 0.83, 0.97]
                } else {
                    [1.0; 3]
                };
                raw.push(std::array::from_fn(|c| linear_to_srgb(ink[c] * light[c])));
                expected.push(ink.map(|v| linear_to_srgb(v * srgb_to_linear(0.97))));
            }
        }
        let support = vec![true; raw.len()];
        let result = classical(&raw, &support, width, height, true, false)?;
        let gain = result.gain.unwrap();
        for (i, &pixel) in result.image.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            if (55..345).contains(&x) && (37..273).contains(&y) {
                assert!(!result.paper[i]);
            }
            for c in 0..3 {
                assert!(
                    (pixel[c] - expected[i][c]).abs() < 0.015,
                    "{x}, {y} {pixel:?}"
                );
                let recorded = linear_to_srgb(srgb_to_linear(raw[i][c]) * gain[i][c]);
                assert!((pixel[c] - recorded).abs() < 1e-6);
            }
        }
        Ok(())
    }

    #[test]
    fn chart_rules_do_not_isolate_a_strip_of_shaded_paper() -> Result<()> {
        let (width, height) = (400, 480);
        let mut raw = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let light = if (130..270).contains(&x) { 0.26 } else { 0.71 };
                let ruled =
                    (96..308).contains(&x) && ((140..156).contains(&y) || (278..294).contains(&y));
                let ink = if ruled { [0.45, 0.15, 0.28] } else { [1.0; 3] };
                raw.push(ink.map(|c| linear_to_srgb(c * light)));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, false, false)?;
        assert!(result.paper[210 * width + 200]);
        assert!(result.image[210 * width + 200][1] > 0.95);
        assert!(result.image[148 * width + 200][1] < 0.5);
        Ok(())
    }

    #[test]
    fn shadow_seen_on_both_sides_of_a_picture_continues_through_it() -> Result<()> {
        let (width, height) = (400, 480);
        let tint = [0.20, 0.41, 0.78];
        let mut raw = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let offset = (x as f32 - 200.0) / 37.0;
                let light = 0.55 - 0.28 * (-offset * offset).exp();
                let picture = (45..355).contains(&x) && (84..396).contains(&y);
                let color = if picture { tint } else { [1.0; 3] };
                raw.push(color.map(|c| linear_to_srgb(c * light)));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, false, false)?;
        let expected = tint.map(|c| linear_to_srgb(c * srgb_to_linear(0.97)));
        for x in 60..340 {
            let pixel = result.image[240 * width + x];
            for (value, target) in pixel.into_iter().zip(expected) {
                assert!((value - target).abs() < 0.04, "{x}: {pixel:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn colored_paper_noise_is_reduced_without_bleeding_into_fine_ink() -> Result<()> {
        let (width, height) = (296, 204);
        let mut raw = Vec::new();
        let mut state = 17_u32;
        let ink = [0.67, 0.13, 0.21];
        for _ in 0..height {
            for x in 0..width {
                let reflectance = if x == 151 { ink } else { [1.0; 3] };
                raw.push(std::array::from_fn(|c| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = (state as f32 / u32::MAX as f32 - 0.5) * 0.038;
                    linear_to_srgb([0.38, 0.29, 0.24][c] * reflectance[c]) + noise
                }));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        let mut spread = 0.0;
        let mut stripe = [0.0; 3];
        for (i, (pixel, gain)) in result.image.iter().zip(result.gain.unwrap()).enumerate() {
            if i % width == 151 {
                for c in 0..3 {
                    stripe[c] += pixel[c] / height as f32;
                }
            } else {
                spread += (pixel[0] - pixel[2]).abs();
            }
            for c in 0..3 {
                let applied = linear_to_srgb(srgb_to_linear(raw[i][c]) * gain[c]);
                assert!((applied - pixel[c]).abs() < 1e-6);
            }
        }
        let grain = spread / raw.len() as f32;
        assert!(grain < 0.009, "paper chroma noise {grain}");
        for c in 0..3 {
            let expected = linear_to_srgb(ink[c] * srgb_to_linear(0.97));
            assert!((stripe[c] - expected).abs() < 0.045, "stripe {stripe:?}");
        }
        Ok(())
    }

    #[test]
    fn oblique_shadows_cross_a_photo_without_moving_paper_measurements() {
        let (width, height) = (149, 174);
        let mut paper = Vec::new();
        let mut light = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let u = x as f32 / width as f32;
                let v = y as f32 / height as f32;
                let band = (15.0 * (v - 0.41 * u)).sin();
                let shadow = 0.74 + 0.25 * (3.0 * band).tanh();
                light.push([0.63, 0.56, 0.42].map(|c| c * shadow * (0.25 * u).exp()));
                paper.push(!(20..131).contains(&x) || !(30..148).contains(&y));
            }
        }
        let grid = LightGrid::fit(&light, &paper, width, height, 1);
        let mut error = 0.0;
        let mut count = 0;
        for (i, &known) in paper.iter().enumerate() {
            if known {
                assert_eq!(grid.values[i], light[i]);
            } else {
                for (value, target) in grid.values[i].into_iter().zip(light[i]) {
                    error += (value / target).ln().abs();
                    count += 1;
                }
            }
        }
        let mean = error / count as f32;
        assert!(mean < 0.025, "relative light error inside the photo {mean}");
    }

    #[test]
    fn edge_to_edge_illustration_retains_pigment_and_neutral_details() -> Result<()> {
        let (width, height) = (360, 312);
        let mut raw = Vec::new();
        let mut expected = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let tone = 0.55 + 0.37 * (x as f32 / 41.0 + y as f32 / 23.0).sin().powi(2);
                let print = if !(43..273).contains(&y) {
                    [1.0; 3]
                } else if (90..160).contains(&x) {
                    [0.42; 3]
                } else {
                    [0.17, 0.48, 0.73].map(|v| v * tone)
                };
                let lamp = [0.58, 0.51, 0.41];
                raw.push(std::array::from_fn(|c| linear_to_srgb(print[c] * lamp[c])));
                expected.push(print.map(|v| linear_to_srgb(v * srgb_to_linear(0.97))));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, false, false)?;
        for i in 48 * width..268 * width {
            assert!(!result.paper[i]);
            for (value, target) in result.image[i].into_iter().zip(expected[i]) {
                assert!(
                    (value - target).abs() < 0.01,
                    "pixel {i}, {value} vs {target}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_broad_cast_shadow_is_still_paper() -> Result<()> {
        let (width, height) = (420, 312);
        let mut raw = Vec::new();
        for _ in 0..height {
            for x in 0..width {
                let light = if (81..366).contains(&x) {
                    [0.23, 0.19, 0.16]
                } else {
                    [0.66; 3]
                };
                raw.push(light.map(linear_to_srgb));
            }
        }
        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        let i = height / 2 * width + width / 2;
        assert!(result.paper[i]);
        assert!(result.image[i].iter().all(|v| (v - 0.97).abs() < 0.01));
        Ok(())
    }

    #[test]
    fn broad_color_print_uses_a_continuous_light_field() -> Result<()> {
        let (width, height) = (640, 720);
        let mut raw = Vec::with_capacity(width * height);
        let mut reference = Vec::with_capacity(width * height);
        let mut print = Vec::with_capacity(width * height);
        let mut crease = Vec::with_capacity(width * height);

        for y in 0..height {
            for x in 0..width {
                let u = x as f32 / width as f32;
                let v = y as f32 / height as f32;
                let offset = v - 0.51 + 0.18 * (u - 0.5);
                let trough = 0.19 * (-0.5 * (offset / 0.006).powi(2)).exp();
                let shadow = if offset > 0.0 {
                    0.20 * (-offset / 0.14).exp()
                } else {
                    0.0
                };
                let light = [0.50 + 0.16 * u, 0.54 + 0.08 * v, 0.62 - 0.10 * u];
                let is_print = (80..560).contains(&x) && (148..562).contains(&y);
                let reflectance = if is_print {
                    if (227..275).contains(&x) && (201..230).contains(&y) {
                        [0.79, 0.06, 0.08]
                    } else {
                        let tone = 0.8 + 0.2 * (9.0 * u - 4.0 * v).sin().powi(2);
                        [0.08, 0.37, 0.65].map(|c| c * tone)
                    }
                } else {
                    [1.0; 3]
                };

                raw.push(std::array::from_fn(|c| {
                    linear_to_srgb(reflectance[c] * light[c] * (1.0 - shadow - trough))
                }));
                reference.push(reflectance.map(|c| linear_to_srgb(c * srgb_to_linear(0.97))));
                print.push(is_print);
                crease.push(!is_print && offset.abs() < 0.012 && (16..624).contains(&x));
            }
        }

        let result = classical(&raw, &vec![true; raw.len()], width, height, true, false)?;
        let gain = result.gain.as_ref().unwrap();
        let mean_error = |mask: &[bool]| {
            let (mut sum, mut n) = (0.0, 0);
            for (i, &inside) in mask.iter().enumerate() {
                if inside {
                    for (a, b) in result.image[i].into_iter().zip(reference[i]) {
                        sum += (a - b).abs();
                        n += 1;
                    }
                }
            }
            255.0 * sum / n as f32
        };
        let print_error = mean_error(&print);
        let crease_error = mean_error(&crease);
        assert!(print_error < 6.0, "colored print MAE: {print_error:.2}");
        assert!(crease_error < 6.0, "crease paper MAE: {crease_error:.2}");
        assert!(!result.paper.iter().zip(print).any(|(&a, b)| a && b));

        // Across the interior of the print, the light field must not acquire
        // either the printed red logo edge or a nearest-paper boundary.
        for y in 170..540 {
            for x in 100..540 {
                let i = y * width + x;
                for j in [i + 1, i + width] {
                    for (a, b) in gain[i].into_iter().zip(gain[j]) {
                        assert!((a / b).ln().abs() < 0.018, "gain jump at {x}, {y}");
                    }
                }
            }
        }

        Ok(())
    }
}
