//! Trace a common sequence of rows across separately observed text strips.

use super::{Run, least_squares, median, rms, seed};

pub(super) struct Field {
    columns: Vec<f64>,
    offsets: Vec<Vec<f64>>,
    pub(super) rms: f64,
}

impl Field {
    pub(super) fn offset(&self, u: f64, row: usize, v: f64) -> f64 {
        let columns = &self.columns;
        let i = columns
            .partition_point(|&x| x < u)
            .clamp(1, columns.len() - 1);
        let t = ((u - columns[i - 1]) / (columns[i] - columns[i - 1])).clamp(0., 1.);
        let at = |i: usize| {
            let a = self.offsets[i][row - 1];
            a + v * (self.offsets[i][row] - a)
        };
        (1. - t) * at(i - 1) + t * at(i)
    }
}

struct Observation {
    strength: f64,
    strips: Vec<usize>,
    rows: Vec<Vec<f64>>,
    center: Vec<f64>,
    period: f64,
}

pub(super) fn measure(
    wide: &[Vec<f32>],
    narrow: &[Vec<f32>],
    x: &[usize],
    w: usize,
    h: usize,
) -> Option<Run> {
    let observations: Vec<_> = [0.26, 0.37, 0.49, 0.61, 0.72]
        .into_iter()
        .filter_map(|u| {
            let anchor = x
                .iter()
                .enumerate()
                .min_by_key(|(_, x)| x.abs_diff((u * w as f64) as usize))?
                .0;
            observe(wide, narrow, x, anchor, w, h)
        })
        .collect();
    let anchor = observations
        .iter()
        .max_by(|a, b| a.strength.total_cmp(&b.strength))?;
    let period = anchor.period;
    let compatible = |o: &&Observation| {
        if o.center.len() != anchor.center.len() {
            return false;
        }
        let mut errors: Vec<_> = o
            .center
            .iter()
            .zip(&anchor.center)
            .map(|(a, b)| (a - b).abs())
            .collect();
        errors.sort_by(f64::total_cmp);
        errors[errors.len() * 65 / 100] <= 0.22 * period
            && errors[errors.len() - 1] <= 0.44 * period
    };
    let compatible: Vec<_> = observations.iter().filter(compatible).collect();
    if compatible.len() < 2 {
        return None;
    }
    let mut matched = vec![Vec::<&[f64]>::new(); x.len()];
    for group in compatible {
        for (&i, rows) in group.strips.iter().zip(&group.rows) {
            matched[i].push(rows);
        }
    }
    let mut columns = Vec::new();
    let mut measured = Vec::new();
    for (i, strips) in matched.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
        let consensus = consolidate(strips, anchor.center.len());
        let mut errors: Vec<_> = strips
            .iter()
            .flat_map(|strip| strip.iter().zip(&consensus).map(|(a, b)| (a - b).abs()))
            .collect();
        errors.sort_by(f64::total_cmp);
        if errors[errors.len() * 9 / 10] > 0.22 * period {
            continue;
        }
        columns.push(x[i] as f64 / (w - 1) as f64);
        measured.push(consensus);
    }
    let (left, right) = (*columns.first()?, *columns.last()?);
    if columns.len() < 14 || right - left < 0.43 || columns.windows(2).any(|p| p[1] - p[0] > 0.11) {
        return None;
    }
    let rows: Vec<_> = measured.iter().map(Vec::as_slice).collect();
    let center = consolidate(&rows, anchor.center.len());
    let differences: Vec<Vec<_>> = measured
        .iter()
        .map(|line| line.iter().zip(&center).map(|(a, b)| a - b).collect())
        .collect();
    let (bending_error, bending_cross) = bend_support(&differences);
    let bending = (bending_error >= 1.8 && bending_cross <= 0.7_f64.max(0.74 * bending_error))
        .then_some(Field {
            columns,
            offsets: differences,
            rms: bending_error,
        });
    let spacing = uniform_rows(&center, period);
    if spacing.is_none() && bending.is_none() {
        return None;
    }
    let (after, residual) = spacing.unwrap_or_else(|| (center.clone(), 0.));
    Some(Run {
        y: center,
        after,
        period,
        left,
        right,
        count: measured.len(),
        residual,
        bending,
    })
}

fn observe(
    wide: &[Vec<f32>],
    narrow: &[Vec<f32>],
    x: &[usize],
    anchor: usize,
    w: usize,
    h: usize,
) -> Option<Observation> {
    let (reference, period) = seed(&wide[anchor])?;
    let a = trace(wide, anchor, &reference, period);
    let b = trace(narrow, anchor, &reference, period);
    let consistent: Vec<_> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter_map(|(i, (a, b))| {
            let a = a.as_ref()?;
            let b = b.as_ref()?;
            let error = a
                .iter()
                .zip(b)
                .map(|(a, b)| a.abs_diff(*b) as f64)
                .sum::<f64>()
                / a.len() as f64;
            (error < 0.22 * period).then(|| {
                (
                    i,
                    a.iter()
                        .zip(b)
                        .map(|(&a, &b)| 0.6 * a as f64 + 0.4 * b as f64)
                        .collect::<Vec<_>>(),
                )
            })
        })
        .collect();
    let band = consistent
        .chunk_by(|a, b| b.0 - a.0 <= 3)
        .find(|group| group.iter().any(|e| e.0 == anchor))?;
    if band.len() < 9 || ((x[band.last()?.0] - x[band.first()?.0]) as f64) < 0.33 * w as f64 {
        return None;
    }
    let observations: Vec<_> = band.iter().map(|entry| entry.1.as_slice()).collect();
    let center = consolidate(&observations, reference.len());
    if center.windows(2).any(|p| p[1] - p[0] < 0.55 * period) {
        return None;
    }
    let differences: Vec<Vec<_>> = observations
        .iter()
        .map(|row| row.iter().zip(&center).map(|(a, b)| a - b).collect())
        .collect();
    if differences
        .iter()
        .flatten()
        .any(|x| x.abs() > 0.072 * h as f64)
    {
        return None;
    }
    let (energy, disagreement) = bend_support(&differences);
    if energy > 0.025 * h as f64 || disagreement > 0.20 * period {
        return None;
    }
    Some(Observation {
        strength: (band.len() * reference.len()) as f64
            * (1. - (disagreement / energy.max(0.1)).min(0.6)),
        strips: band.iter().map(|e| e.0).collect(),
        rows: observations.iter().map(|p| p.to_vec()).collect(),
        center,
        period,
    })
}

fn consolidate(strips: &[&[f64]], rows: usize) -> Vec<f64> {
    (0..rows)
        .map(|i| median(&mut strips.iter().map(|strip| strip[i]).collect::<Vec<_>>()))
        .collect()
}

fn bend_support(offsets: &[Vec<f64>]) -> (f64, f64) {
    let rows = offsets[0].len();
    let base = rms(offsets.iter().flatten().copied(), offsets.len() * rows);
    let cross = rms(
        offsets.iter().flat_map(|row| {
            row.windows(3)
                .step_by(2)
                .map(|w| w[1] - 0.5 * (w[0] + w[2]))
        }),
        offsets.len() * ((rows - 1) / 2),
    );
    (base, cross)
}

fn uniform_rows(y: &[f64], period: f64) -> Option<(Vec<f64>, f64)> {
    let [a, b] = [0, 1].map(|part| {
        let (rows, target): (Vec<_>, Vec<_>) = y
            .iter()
            .enumerate()
            .skip(part)
            .step_by(2)
            .map(|(i, &y)| ([1., i as f64], y))
            .unzip();
        least_squares(&rows, &target).map(|val| val.0)
    });
    let fits = [a?, b?];
    if (fits[0][1] / fits[1][1] - 1.).abs() > 0.08 {
        return None;
    }
    let expected = |i: usize, part: usize| fits[part][0] + i as f64 * fits[part][1];
    let cross = rms(
        y.iter()
            .enumerate()
            .map(|(i, &y)| y - expected(i, 1 - i % 2)),
        y.len(),
    );
    if !(0.067 * period..=0.55 * period).contains(&cross) {
        return None;
    }
    let shifts: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, &y)| 0.5 * (expected(i, 0) + expected(i, 1)) - y)
        .collect();
    if shifts.iter().any(|p| p.abs() > 0.93 * period) {
        return None;
    }
    Some((
        y.iter().zip(shifts).map(|(&y, d)| y + 0.80 * d).collect(),
        cross,
    ))
}

fn trace(
    profiles: &[Vec<f32>],
    anchor: usize,
    seed: &[usize],
    period: f64,
) -> Vec<Option<Vec<usize>>> {
    let mut result = vec![None; profiles.len()];
    result[anchor] = Some(seed.to_vec());
    let radius = (0.44 * period).round().max(4.) as usize;
    for step in [-1, 1] {
        let mut i = anchor;
        let mut prior = seed.to_vec();
        let mut misses = 0;
        while let Some(next) = i.checked_add_signed(step).filter(|&j| j < profiles.len()) {
            i = next;
            let (now, supported) = track_column(&profiles[i], &prior, period, radius);
            prior = now;
            if supported {
                result[i] = Some(prior.clone());
                misses = 0;
            } else {
                misses += 1;
                if misses == 3 {
                    break;
                }
            }
        }
    }
    result
}

fn track_column(profile: &[f32], rows: &[usize], period: f64, radius: usize) -> (Vec<usize>, bool) {
    let states = 2 * radius + 1;
    let sample = |row: usize, state: usize| {
        ((row + state).saturating_sub(radius)).clamp(2, profile.len() - 3)
    };
    let response = |i: usize| profile[i - 1].max(profile[i]).max(profile[i + 1]);
    let offset = |state: usize| state.abs_diff(radius) as f64 / period;
    let cost = |row: usize, state: usize| {
        -(f64::from(response(sample(row, state))) / 0.10).clamp(0., 1.35) + 0.12 * offset(state)
    };
    let mut prior: Vec<_> = (0..states).map(|s| cost(rows[0], s)).collect();
    let mut current = vec![0.; states];
    let mut paths = Vec::with_capacity((rows.len() - 1) * states);
    for &row in &rows[1..] {
        for (next, new) in current.iter_mut().enumerate() {
            let (source, value) = (0..states)
                .map(|i| {
                    let continuity = i.abs_diff(next) as f64 / period;
                    (
                        i,
                        prior[i] + 0.15 * continuity + 0.32 * (continuity - 0.26).max(0.),
                    )
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap_or((next, 0.));
            paths.push(source);
            *new = value + cost(row, next);
        }
        std::mem::swap(&mut prior, &mut current);
    }
    let mut state = (0..states)
        .min_by(|&a, &b| prior[a].total_cmp(&prior[b]))
        .unwrap_or(radius);
    let mut result = vec![0; rows.len()];
    for i in (0..rows.len()).rev() {
        result[i] = sample(rows[i], state);
        if i > 0 {
            state = paths[(i - 1) * states + state];
        }
    }
    let supportive = result.iter().filter(|&&p| response(p) > 0.022).count();
    let good = supportive as f64 > 0.56 * rows.len() as f64
        && result
            .windows(2)
            .all(|p| p[1] as f64 - p[0] as f64 >= 0.47 * period);
    (result, good)
}
