//! Small MATLAB built-ins whose exact behaviour the port depends on.

/// `linspace(a, b, n)`: n evenly spaced values from a to b, both included.
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    match n {
        0 => Vec::new(),
        1 => vec![b],
        _ => {
            let step = (b - a) / (n - 1) as f64;
            let mut v: Vec<f64> = (0..n).map(|i| a + i as f64 * step).collect();
            v[n - 1] = b;
            v
        }
    }
}

/// `gradient` of a list of points along the list: central differences
/// inside, one-sided differences at both ends.
pub fn gradient_rows(p: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let n = p.len();
    let mut g = vec![[0.0; 2]; n];
    if n < 2 {
        return g;
    }
    for d in 0..2 {
        g[0][d] = p[1][d] - p[0][d];
        g[n - 1][d] = p[n - 1][d] - p[n - 2][d];
        for i in 1..n - 1 {
            g[i][d] = (p[i + 1][d] - p[i - 1][d]) / 2.0;
        }
    }
    g
}

/// Index k with `x[k] <= xi <= x[k + 1]` for strictly increasing `x`, as
/// `interp1` picks it, or `None` outside the range (where `interp1` gives NaN).
pub fn bracket(x: &[f64], xi: f64) -> Option<usize> {
    let n = x.len();
    if n < 2 || !(xi >= x[0] && xi <= x[n - 1]) {
        return None;
    }
    // partition_point: first index with x > xi
    let k = x.partition_point(|&v| v <= xi);
    Some(k.saturating_sub(1).min(n - 2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linspace_matches_matlab() {
        assert_eq!(linspace(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(linspace(2.0, 3.0, 1), vec![3.0]);
        assert!(linspace(0.0, 1.0, 0).is_empty());
    }

    #[test]
    fn gradient_ends_and_middle() {
        let g = gradient_rows(&[[0.0, 0.0], [1.0, 2.0], [4.0, 4.0]]);
        assert_eq!(g, vec![[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]]);
    }

    #[test]
    fn bracket_edges() {
        let x = [0.0, 0.5, 1.0];
        assert_eq!(bracket(&x, 0.0), Some(0));
        assert_eq!(bracket(&x, 0.5), Some(1));
        assert_eq!(bracket(&x, 1.0), Some(1));
        assert_eq!(bracket(&x, 1.1), None);
        assert_eq!(bracket(&x, f64::NAN), None);
    }
}

/// `a : d : b` for d > 0, built like MATLAB's colon: the first half counts
/// up from a and the second half counts down from b, so the last value is b
/// exactly when b is on the grid.
pub fn colon(a: f64, d: f64, b: f64) -> Vec<f64> {
    if !(d > 0.0) || b < a {
        return Vec::new();
    }
    let q = (b - a) / d;
    let n = (q + q.abs().max(1.0) * f64::EPSILON * 4.0).floor() as usize;
    let on_grid = (a + n as f64 * d - b).abs() <= b.abs().max(a.abs()) * f64::EPSILON * 4.0;
    let end = if on_grid { b } else { a + n as f64 * d };
    (0..=n)
        .map(|i| {
            if i <= n / 2 {
                a + i as f64 * d
            } else {
                end - (n - i) as f64 * d
            }
        })
        .collect()
}

#[cfg(test)]
mod colon_tests {
    #[test]
    fn ends_exactly() {
        let v = super::colon(0.0, 1.0 / 60.0, 1.0);
        assert_eq!(v.len(), 61);
        assert_eq!(v[0], 0.0);
        assert_eq!(v[60], 1.0);
        assert!((v[30] - 0.5).abs() < 1e-15);
    }
}

/// Read a count from JSON written by MATLAB: `jsonencode` writes every
/// number as a double, and large ones as e.g. `1010025.0`.
pub fn de_count<'de, D: serde::Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    use serde::de::Error;
    let v = <f64 as serde::Deserialize>::deserialize(d)?;
    if v >= 0.0 && v.fract() == 0.0 && v <= usize::MAX as f64 {
        Ok(v as usize)
    } else {
        Err(D::Error::custom(format!(
            "expected a whole number, found {v}"
        )))
    }
}

#[cfg(test)]
mod de_count_tests {
    #[derive(serde::Deserialize)]
    struct S {
        #[serde(deserialize_with = "super::de_count")]
        n: usize,
    }

    #[test]
    fn reads_whole_numbers_written_as_doubles() {
        for (txt, n) in [("1010025.0", 1010025), ("12", 12), ("1.5e6", 1500000)] {
            let s: S = serde_json::from_str(&format!("{{\"n\": {txt}}}")).unwrap();
            assert_eq!(s.n, n);
        }
        assert!(serde_json::from_str::<S>("{\"n\": 2.5}").is_err());
        assert!(serde_json::from_str::<S>("{\"n\": -1}").is_err());
    }
}
