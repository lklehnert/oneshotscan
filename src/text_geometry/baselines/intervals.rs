//! Estimate horizontal stretch from repeated strings, using the distance
//! between two ink centres and the intervening print as a consistency check.
mod letters;
pub(super) mod stretch;
use crate::raster::Xy;
use anyhow::Result;
use letters::Letter;

struct Interval {
    start: usize,
    end: usize,
    dx: f64,
    slope: f64,
    center: Xy,
    ink: [f32; 44 * 13],
}

fn sample(gray: &[u8], [w, h]: [usize; 2], x: f64, y: f64) -> f32 {
    let (col, row) = (x as usize, y as usize);
    if col >= w - 1 || row >= h - 1 || x < 0. || y < 0. {
        return 255.;
    }
    let i = row * w + col;
    let (a, b) = ((x - col as f64) as f32, (y - row as f64) as f32);
    let lerp = |j: usize| (1. - a) * f32::from(gray[j]) + a * f32::from(gray[j + 1]);
    lerp(i) * (1. - b) + lerp(i + w) * b
}

impl Interval {
    fn new(start: usize, end: usize, chars: &[Letter], gray: &[u8], dims: [usize; 2]) -> Self {
        let a = &chars[start];
        let b = &chars[end];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let slope = dy / dx;
        let center = [
            (a.x + b.x) * 0.5 / dims[0] as f64,
            (a.y + b.y) * 0.5 / dims[1] as f64,
        ];
        let mut ink: [f32; 44 * 13] = std::array::from_fn(|i| {
            let t = (i % 44) as f64 * (1.22 / 43.) - 0.11;
            let y = ((i / 44) as f64 - 6.) * (1.85 / 6.) * (a.height + b.height) * 0.5;
            sample(gray, dims, a.x + t * dx - slope * y, a.y + t * dy + y)
        });
        let mean = ink.iter().sum::<f32>() / ink.len() as f32;
        let length = ink
            .iter()
            .map(|p| (p - mean).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(0.01);
        for p in &mut ink {
            *p = (*p - mean) / length;
        }
        Self {
            start,
            end,
            dx,
            slope,
            center,
            ink,
        }
    }
}

fn intervals(chars: &[Letter], gray: &[u8], dims: [usize; 2]) -> Vec<Vec<Interval>> {
    let mut order = (0..chars.len()).collect::<Vec<_>>();
    order.sort_unstable_by(|&i, &j| chars[i].x.total_cmp(&chars[j].x));
    let mut result = (0..chars.len()).map(|_| Vec::new()).collect::<Vec<_>>();
    for (index, &start) in order.iter().enumerate() {
        let a = &chars[start];
        let mut candidates = Vec::new();
        for &end in &order[index + 1..] {
            let b = &chars[end];
            let dx = b.x - a.x;
            if dx >= 82. {
                break;
            }
            let dy = (b.y - a.y).abs();
            if dx < 5. || dy > 0.85 * a.height + 14. {
                continue;
            }
            let distance = dx.hypot(dy);
            if (10.0..82.0).contains(&distance) && dy < 0.85 * a.height + 0.16 * distance {
                candidates.push((distance, end));
            }
        }
        candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, end) in candidates.iter().take(4) {
            result[start].push(Interval::new(start, end, chars, gray, dims));
        }
    }
    result
}

pub(super) struct Pair {
    a: Xy,
    b: Xy,
    distance: f64,
    height: f64,
    width: f64,
    similarity: f64,
    length: f64,
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn compare(a: &Interval, b: &Interval, chars: &[Letter]) -> Option<Pair> {
    let ratio = a.dx / b.dx;
    if !(0.735..1.36).contains(&ratio) || (a.slope - b.slope).abs() > 0.17 {
        return None;
    }
    let mut height = 1.;
    let mut width = 1.;
    let mut agreement = 0.;
    for (i, j) in [(a.start, b.start), (a.end, b.end)] {
        let h = chars[i].height / chars[j].height;
        let w = chars[i].width / chars[j].width;
        if !(0.81..1.235).contains(&h) || !(0.8..1.25).contains(&(ratio / w)) {
            return None;
        }
        height *= h;
        width *= w;
        agreement += dot(&chars[i].shape, &chars[j].shape);
    }
    if agreement < 1.64 {
        return None;
    }
    let similarity = f64::from(dot(&a.ink, &b.ink));
    (similarity > 0.83).then(|| Pair {
        a: a.center,
        b: b.center,
        distance: ratio.ln(),
        height: height.ln() * 0.5,
        width: width.ln() * 0.5,
        similarity,
        length: (a.dx * b.dx).sqrt(),
    })
}

pub(super) fn measure(gray: &[u8], dims: [usize; 2]) -> Result<Vec<Pair>> {
    let chars = letters::letters(gray, dims)?;
    if chars.len() < 80 {
        return Ok(Vec::new());
    }
    let groups = intervals(&chars, gray, dims);
    let mut matches = Vec::new();
    for (i, j) in letters::starts(&chars)? {
        for a in &groups[i] {
            for b in &groups[j] {
                if let Some(pair) = compare(a, b, &chars) {
                    matches.push(pair);
                }
            }
        }
    }
    if matches.len() > 6500 {
        let count = matches.len();
        let mut i = 0;
        matches.retain(|_| {
            i += 1;
            i * 6500 / count != (i - 1) * 6500 / count
        });
    }
    Ok(matches)
}
