//! Align repeated text rows across a previously verified crease.

use super::Fold;

const COLUMNS: usize = 17;
const SPAN: f64 = 0.068;
const ROW_STEP: usize = 18;

pub(super) struct Residual {
    rows: Vec<[f64; COLUMNS]>,
    height: usize,
}

impl Residual {
    pub(super) fn offset(&self, x: f64, y: f64, fold: &Fold) -> f64 {
        let center = fold.shape(y).0;
        let column = ((x - center) / SPAN + 1.0) * (COLUMNS - 1) as f64 / 2.0;
        if !(0.0..(COLUMNS - 1) as f64).contains(&column) {
            return 0.0;
        }
        let row = y * (self.height - 1) as f64 / ROW_STEP as f64;
        let i = row.floor() as usize;
        let j = column.floor() as usize;
        let interpolate = |probes: &[f64; COLUMNS]| {
            let t = column - j as f64;
            (1.0 - t) * probes[j] + t * probes[j + 1]
        };

        // Printed edges remain fixed where the primary fit has a direct guide.
        let distance = fold
            .guides
            .iter()
            .map(|guide| (guide.row - y).abs())
            .fold(1.0, f64::min);
        let taper = (distance / 0.015).min(1.0) * (y.min(1.0 - y) / 0.035).min(1.0);
        let t = row - i as f64;
        let a = interpolate(&self.rows[i]);
        let b = interpolate(&self.rows[(i + 1).min(self.rows.len() - 1)]);
        let displacement = ((1.0 - t) * a + t * b) / (self.height - 1) as f64;
        displacement.clamp(-0.004, 0.004) * taper
    }
}

pub(super) fn measure(
    w: usize,
    h: usize,
    fold: &Fold,
    at: impl Fn(usize, usize) -> f64,
) -> Residual {
    let texture = ink_texture(w, h, at);
    let mut rows = vec![[0.0; COLUMNS]; (h - 1).div_ceil(ROW_STEP) + 1];
    let half_window = (h / 28).clamp(23, 38);

    for (i, row) in rows.iter_mut().enumerate() {
        let y = i * ROW_STEP;
        if y < half_window + 4 || y + half_window + 4 >= h {
            continue;
        }
        let center = fold.shape(y as f64 / (h - 1) as f64).0;
        if !(0.092..=0.908).contains(&center) {
            continue;
        }
        let top = y - half_window - 4;
        let bottom = y + half_window + 4;
        let profile = |at: f64, half_width: f64| {
            let start = ((at - half_width) * (w - 1) as f64).round() as usize;
            let end = ((at + half_width) * (w - 1) as f64).round() as usize;
            (top..bottom)
                .map(|y| {
                    texture[y * w + start..=y * w + end].iter().sum::<f64>()
                        / (end - start + 1) as f64
                })
                .collect::<Vec<_>>()
        };

        let distances = [0.054, 0.065, 0.077];
        let left = distances.map(|d| profile(center - d, 0.012));
        let right = distances.map(|d| profile(center + d, 0.012));
        // A crease need not bisect a text column. Compare several flank
        // strips so the reference can stay inside the same column.
        let reference = left
            .iter()
            .flat_map(|left| {
                right
                    .iter()
                    .map(move |right| (agreement(left, right), left, right))
            })
            .filter(|(score, _, _)| *score >= 0.35)
            .max_by(|a, b| a.0.total_cmp(&b.0));
        let Some((_, left, right)) = reference else {
            continue;
        };
        let reference: Vec<_> = left.iter().zip(right).map(|(l, r)| (l + r) * 0.5).collect();
        if !has_text_spacing(&reference) {
            continue;
        }

        let mut shifts = [None; COLUMNS];
        for (j, shift) in shifts.iter_mut().enumerate().skip(1).take(COLUMNS - 2) {
            let across = (2.0 * j as f64 / (COLUMNS - 1) as f64 - 1.0) * SPAN;
            *shift = supported_shift(&reference, &profile(center + across, 0.007));
        }
        for (j, window) in shifts.windows(3).enumerate() {
            let [Some(a), Some(b), Some(c)] = window else {
                continue;
            };
            if a.signum() == b.signum() && b.signum() == c.signum() {
                for (column, measured) in row[j..j + 3].iter_mut().zip([a, b, c]) {
                    *column = *measured * 0.85;
                }
            }
        }
    }

    Residual { rows, height: h }
}

fn ink_texture(w: usize, h: usize, at: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    // Estimate contrast down each column so a vertical shadow does not make
    // adjacent bands of the same text look unrelated.
    let mut dark = vec![0.0; w * h];
    let mut sum = vec![0.0; h + 1];
    for x in 0..w {
        for y in 0..h {
            sum[y + 1] = sum[y] + at(x, y);
        }
        for y in 0..h {
            let a = y.saturating_sub(5);
            let b = (y + 6).min(h);
            let value = sum[y + 1] - sum[y];
            dark[y * w + x] = ((sum[b] - sum[a]) / (b - a) as f64 - value).max(0.0);
        }
        for y in 0..h {
            sum[y + 1] = sum[y] + dark[y * w + x];
        }
        for y in 0..h {
            let a = y.saturating_sub(16);
            let b = (y + 17).min(h);
            let local = (sum[b] - sum[a]) / (b - a) as f64;
            dark[y * w + x] = (dark[y * w + x] / (local + 2.0)).min(3.0);
        }
    }
    dark
}

fn has_text_spacing(profile: &[f64]) -> bool {
    let mean = profile.iter().sum::<f64>() / profile.len() as f64;
    let peaks: Vec<_> = (3..profile.len() - 3)
        .filter(|&i| {
            profile[i] > mean + 0.12 && profile[i] >= profile[i - 3] && profile[i] > profile[i + 3]
        })
        .fold(Vec::new(), |mut peaks, i| {
            if peaks.last().is_none_or(|&j| i - j >= 6) {
                peaks.push(i);
            }
            peaks
        });
    peaks
        .windows(2)
        .filter(|pair| (8..=24).contains(&(pair[1] - pair[0])))
        .count()
        >= 3
}

fn supported_shift(reference: &[f64], sample: &[f64]) -> Option<f64> {
    let score = |shift, from, to| {
        agreement(
            &reference[from..to],
            &sample[from + shift - 4..to + shift - 4],
        )
    };
    // Leave room to shift either way. Require the displacement to increase
    // agreement in both halves of the window, across distinct text rows.
    let end = reference.len() - 4;
    let middle = reference.len() / 2;
    let candidates: [f64; 7] = std::array::from_fn(|i| score(i + 1, 4, end));
    let best = (0..candidates.len()).max_by(|&a, &b| candidates[a].total_cmp(&candidates[b]))?;
    if best == 3
        || [(4, middle), (middle, end)].into_iter().any(|(a, b)| {
            let aligned = score(best + 1, a, b);
            aligned < 0.54 || aligned - score(4, a, b) < 0.045
        })
    {
        return None;
    }

    Some(best as f64 - 3.0)
}

pub(super) fn agreement(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (a_mean, b_mean) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let (ab, aa, bb) = a
        .iter()
        .zip(b)
        .fold((0.0, 0.0, 0.0), |(ab, aa, bb), (&a, &b)| {
            let (a, b) = (a - a_mean, b - b_mean);
            (ab + a * b, aa + a * a, bb + b * b)
        });
    ab / (aa * bb).sqrt().max(1.0e-8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crease_geometry::Kink;

    #[test]
    fn aligns_repeated_rows_locally_without_overriding_printed_edges() {
        let fold = Fold {
            guides: [0.2, 0.5, 0.8]
                .map(|row| Kink {
                    center: 0.5,
                    radius: 0.045,
                    row,
                    amplitude: 0.01,
                    score: 2.0,
                })
                .to_vec(),
        };
        let (w, h) = (1000, 900);
        let sample = |x: usize, y: usize, shift: f64| {
            let u = x as f64 / (w - 1) as f64;
            let nearby = (1.0 - ((u - 0.466) / 0.028).abs()).max(0.0);
            let row = ((y as f64 - shift * nearby) % 14.0).abs();
            let ink = row > 6.0 && row < 11.0 && (x + y / 14) % 7 > 1;
            if ink && (315..580).contains(&y) {
                150.0
            } else {
                220.0
            }
        };
        let measured = measure(w, h, &fold, |x, y| sample(x, y, -3.2));
        let flat = measure(w, h, &fold, |x, y| sample(x, y, 0.0));
        assert!(measured.offset(0.466, 0.555, &fold) * (h as f64) < -1.0);
        assert_eq!(measured.offset(0.466, 0.5, &fold), 0.0);
        assert_eq!(measured.offset(0.42, 0.555, &fold), 0.0);
        assert_eq!(measured.offset(0.466, 0.72, &fold), 0.0);
        assert!(flat.rows.iter().flatten().all(|&shift| shift == 0.0));
    }
}
