use super::{Bilinear, Grid, Luminance, PROBES, QUARTER, Side, Xy, advance, unit_position};

const RADIUS: usize = 33;
const WIDTH: usize = 2 * RADIUS + 1;
const PROFILE_RADIUS: usize = 14;
const STRONG_EDGE: f64 = 0.38;
const COLOR_EDGE: f64 = 0.16;

type Color = [f64; 3];

#[derive(Clone, Copy, Default)]
struct Response {
    strong: f64,
    color: f64,
    centered: f64,
}

pub(super) struct Trace {
    offsets: [f64; PROBES],
    unit: f64,
}

impl Trace {
    pub(super) fn at(&self, along: f64) -> f64 {
        let sample = ((along - position(0)) / (position(PROBES - 1) - position(0))).clamp(0.0, 1.0)
            * (PROBES - 1) as f64;
        let start = sample.floor() as usize;
        let end = (start + 1).min(PROBES - 1);
        let offset = self.offsets[start]
            + (sample - start as f64) * (self.offsets[end] - self.offsets[start]);

        offset * self.unit
    }
}

pub(super) fn find(grid: &Grid, photo: &Luminance<'_>, side: Side, unit: f64) -> Option<Trace> {
    let responses = std::array::from_fn(|i| {
        let (edge, inward, thickness) = side.ray(grid, position(i));
        let samples: [_; WIDTH + 2 * PROFILE_RADIUS] = std::array::from_fn(|j| {
            let distance = j as f64 - (RADIUS + PROFILE_RADIUS) as f64;
            rgb(photo, advance(edge, inward, distance * unit))
        });

        std::array::from_fn(|j| {
            if j.abs_diff(RADIUS) as f64 * unit > 0.036 * thickness {
                return Response::default();
            }

            response(&samples[j..j + 2 * PROFILE_RADIUS]).unwrap_or_default()
        })
    });
    let path = follow(&responses, None);

    let strong: [bool; PROBES] =
        std::array::from_fn(|i| responses[i][path[i]].strong >= STRONG_EDGE);
    let displaced = (0..PROBES)
        .filter(|&i| strong[i] && path[i].abs_diff(RADIUS) >= 5)
        .count();
    let supported_quarters = strong
        .chunks_exact(QUARTER)
        .filter(|quarter| quarter.iter().filter(|&&support| support).count() >= QUARTER / 2)
        .count();
    if displaced < PROBES / 6 || supported_quarters < 3 {
        return None;
    }

    // Strong transitions establish the edge. Once anchored, follow weaker
    // color changes across similarly bright backing without trusting them
    // to select the page on their own.
    let anchors = std::array::from_fn(|i| strong[i].then_some(path[i]));
    let path = follow(&responses, Some(&anchors));
    let supported: [bool; PROBES] =
        std::array::from_fn(|i| strong[i] || responses[i][path[i]].color >= COLOR_EDGE);

    // Bridge short breaks, but decay back to the original boundary where
    // neither the traced edge nor an extrapolation has reliable support.
    let offsets = path.map(|j| j as f64 - RADIUS as f64);
    let offsets = std::array::from_fn(|i| {
        let first = i.saturating_sub(2);
        let last = (i + 2).min(PROBES - 1);
        let nearest = (0..PROBES)
            .filter(|&j| supported[j])
            .map(|j| i.abs_diff(j))
            .min()
            .unwrap_or(PROBES);
        let confidence = (1.0 - nearest.saturating_sub(2) as f64 / 8.0).max(0.0);
        let offset = offsets[first..=last].iter().sum::<f64>() / (last - first + 1) as f64;

        // Keep the sampling footprint on the paper side of the transition.
        confidence * (1.7 + offset)
    });

    Some(Trace { offsets, unit })
}

fn follow(
    responses: &[[Response; WIDTH]; PROBES],
    anchors: Option<&[Option<usize>; PROBES]>,
) -> [usize; PROBES] {
    // Prefer a continuous edge over the strongest response on individual
    // rays, which can come from an adjacent sheet or background clutter.
    let mut previous = [0.0; WIDTH];
    let mut parents = [[0; WIDTH]; PROBES];
    for (i, (response, parent)) in responses.iter().zip(&mut parents).enumerate() {
        let mut current = [0.0; WIDTH];
        for (j, score) in current.iter_mut().enumerate() {
            if anchors.is_some_and(|anchors| anchors[i].is_some_and(|at| j.abs_diff(at) > 2)) {
                *score = f64::NEG_INFINITY;
                continue;
            }

            let cost = |k| previous[k] - 0.032 * (j.abs_diff(k) as f64).powi(2);
            let mut best = j;
            for k in j.saturating_sub(6)..=(j + 6).min(WIDTH - 1) {
                if cost(k) > cost(best) {
                    best = k;
                }
            }

            let distance = j.abs_diff(RADIUS) as f64;
            let evidence = if anchors.is_some() {
                response[j].strong.max(2.0 * response[j].color) - 0.004 * distance
            } else {
                response[j].strong - 0.010 * distance
            };
            *score = cost(best) + evidence + 0.24 * response[j].centered;
            parent[j] = best;
        }

        previous = current;
    }

    let mut at = RADIUS;
    for j in 0..WIDTH {
        if previous[j] > previous[at] {
            at = j;
        }
    }

    let mut path = [RADIUS; PROBES];
    for i in (0..PROBES).rev() {
        path[i] = at;
        at = parents[i][at];
    }

    path
}

fn response(samples: &[Option<Color>]) -> Option<Response> {
    let c = PROFILE_RADIUS;
    let outer = mean(&samples[c - 3..c - 1])?;
    let inner = mean(&samples[c + 1..c + 3])?;
    let far_outer = median(&samples[..c - 4])?;
    let far_inner = median(&samples[c + 5..])?;

    if luma(inner).min(luma(far_inner)) < 0.56 || spread(inner).max(spread(far_inner)) > 0.15 {
        return None;
    }

    // Require a step in the same color direction close to the edge and
    // farther away; a dark hairline usually has no sustained step.
    let near: Color = std::array::from_fn(|c| inner[c] - outer[c]);
    let far: Color = std::array::from_fn(|c| far_inner[c] - far_outer[c]);
    let agreement = |a: Color, b: Color| {
        let dot = a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        (dot.max(0.0) / 3.0).sqrt()
    };
    let rms = |step: Color| (step.iter().map(|d| d * d).sum::<f64>() / 3.0).sqrt();
    let (near_step, far_step) = (rms(near), rms(far));
    let interior_change = (luma(inner) - luma(far_inner)).abs();
    let strong = if far_step >= 0.025 && far_step >= 0.35 * near_step {
        let strength = agreement(near, far).min(near_step);
        ((strength - 0.018) / 0.085 - 4.0 * interior_change).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Two similarly bright sheets can have distinct white balances. This is
    // useful for extending an already anchored trace, not for starting one.
    let chroma = |step: Color| {
        let gray = step.iter().sum::<f64>() / 3.0;
        step.map(|channel| channel - gray)
    };
    let (near_chroma, far_chroma) = (chroma(near), chroma(far));
    let strength = agreement(near_chroma, far_chroma).min(rms(near_chroma));
    let color = ((strength - 0.004) / 0.045 - 3.0 * interior_change).clamp(0.0, 0.29);

    // Wide taps prove that this is a sustained transition. Narrow taps
    // locate its center so the distance prior cannot favor the near shoulder.
    let (a, b) = (samples[c - 1]?, samples[c + 1]?);
    let local: Color = std::array::from_fn(|k| b[k] - a[k]);
    let centered = strong.max(color) * (agreement(local, near) / near_step.max(0.01)).min(1.0);

    Some(Response {
        strong,
        color,
        centered,
    })
}

fn luma([r, g, b]: Color) -> f64 {
    0.299 * r + 0.587 * g + 0.114 * b
}

fn spread(rgb: Color) -> f64 {
    rgb.into_iter().fold(f64::MIN, f64::max) - rgb.into_iter().fold(f64::MAX, f64::min)
}

fn rgb(photo: &Luminance<'_>, point: Xy) -> Option<Color> {
    let taps = Bilinear::at(point, photo.width, photo.height);
    taps.inside
        .then(|| std::array::from_fn(|c| taps.sample(|i| f64::from(photo.pixels[i][c]))))
}

fn mean(samples: &[Option<Color>]) -> Option<Color> {
    let mut sum = [0.0; 3];
    for sample in samples {
        for (total, value) in sum.iter_mut().zip((*sample)?) {
            *total += value;
        }
    }

    Some(sum.map(|value| value / samples.len() as f64))
}

fn median(samples: &[Option<Color>]) -> Option<Color> {
    let mut colors = [Color::default(); PROFILE_RADIUS];
    let colors = &mut colors[..samples.len()];
    for (out, sample) in colors.iter_mut().zip(samples) {
        *out = (*sample)?;
    }

    colors.sort_unstable_by(|a, b| luma(*a).total_cmp(&luma(*b)));
    Some(colors[colors.len() / 2])
}

fn position(i: usize) -> f64 {
    0.015 + 0.97 * unit_position(i, PROBES)
}
