use super::{CENTER, COLUMNS, X_STEP};

const LAGS: usize = 13;

pub(super) fn measure(
    gradient: &[f32],
    width: usize,
    center: f64,
    lines: &[f64],
    interval: f64,
) -> [f64; COLUMNS] {
    let pattern = |u: f64, radius, parity| {
        let x = (u * (width - 1) as f64).round() as usize;
        let mut sums = [0.0; LAGS];
        let mut counts = [0; LAGS];
        for &baseline in lines.iter().skip(parity).step_by(2) {
            let from = (baseline - 0.53 * interval).round() as usize;
            let to = (baseline - 0.10 * interval).round() as usize;
            for y in from..to {
                let row = &gradient[y * width + x - radius..=y * width + x + radius];
                for (d, (sum, n)) in sums.iter_mut().zip(&mut counts).enumerate() {
                    *sum += f64::from(row.iter().zip(&row[d..]).map(|(a, b)| a * b).sum::<f32>());
                    *n += row.len() - d;
                }
            }
        }
        let energy = sums[0] / counts[0].max(1) as f64;
        std::array::from_fn(|d| sums[d] / counts[d].max(1) as f64 / energy.max(1.0e-8))
    };
    if !(0.13..=0.87).contains(&center) || width < 750 {
        return [0.0; COLUMNS];
    }
    let references: [_; 2] = std::array::from_fn(|half| {
        let left = pattern(center - 0.063, 40, half);
        let right = pattern(center + 0.058, 38, half);
        std::array::from_fn(|i| (left[i] + right[i]) * 0.5)
    });
    let measured: [_; COLUMNS] = std::array::from_fn(|i| {
        let offset = (i as f64 - CENTER as f64) * X_STEP;
        if offset.abs() > 0.043 {
            return 1.0;
        }
        let a = fit(&pattern(center + offset, 16, 0), &references[0]);
        let b = fit(&pattern(center + offset, 16, 1), &references[1]);
        match (a, b) {
            (Some(a), Some(b)) if (a - b).abs() <= 0.072 && (a - 1.0) * (b - 1.0) > 0.0 => {
                (0.5 * (a + b)).clamp(0.86, 1.15)
            }
            _ => 1.0,
        }
    });
    invert(measured)
}

fn fit(sample: &[f64; LAGS], reference: &[f64; LAGS]) -> Option<f64> {
    let loss = |ratio: f64| {
        (1..=7)
            .map(|i| {
                let p = i as f64 / ratio;
                let j = p as usize;
                let expected = reference[j] + (p - j as f64) * (reference[j + 1] - reference[j]);
                (expected - sample[i]).powi(2)
            })
            .sum::<f64>()
    };
    let unchanged = loss(1.0);
    let (ratio, error) = (39..=62)
        .map(|i| f64::from(i) * 0.02)
        .map(|ratio| (ratio, loss(ratio)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    ((ratio - 1.0).abs() >= 0.049 && unchanged - error >= 0.025 && error <= 0.11).then_some(ratio)
}

fn invert(scale: [f64; COLUMNS]) -> [f64; COLUMNS] {
    let mut density = [0.0; COLUMNS - 1];
    let at = |j: usize| {
        let middle = scale[j] - 1.0;
        if j == 0 || j + 1 == COLUMNS || middle == 0.0 {
            return 0.0;
        }
        let neighbors = [scale[j - 1], scale[j + 1]];
        if neighbors.iter().all(|&s| (s - 1.0) * middle <= 0.0) {
            return 0.0;
        }
        scale[j].recip() - 1.0
    };
    for (i, dst) in density.iter_mut().enumerate() {
        *dst = (at(i) + at(i + 1)) * 0.5;
    }
    let balance = density.iter().sum::<f64>() / 8.0;
    let mut forward = [0.0; COLUMNS];
    for (i, &v) in density.iter().enumerate() {
        let shoulder = !(4..COLUMNS - 5).contains(&i);
        forward[i + 1] = forward[i] + 1.0 + v - if shoulder { balance } else { 0.0 };
    }
    std::array::from_fn(|i| {
        if i == 0 || i + 1 == COLUMNS {
            return 0.0;
        }
        let x = i as f64;
        let j = forward.partition_point(|&v| v <= x) - 1;
        (j as f64 + (x - forward[j]) / (forward[j + 1] - forward[j]) - x) * X_STEP
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverts_width_changes_in_both_directions() {
        let mut scale = [1.0; COLUMNS];
        scale[6..9].fill(1.13);
        scale[11..14].fill(0.88);
        let offsets = invert(scale);
        assert!(offsets[8] - offsets[6] > X_STEP * 0.15);
        assert!(offsets[13] - offsets[11] < -X_STEP * 0.15);
        assert_eq!(offsets[0], 0.0);
        assert_eq!(offsets[COLUMNS - 1], 0.0);
    }
}
