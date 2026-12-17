//! `patternsearch` for bound constraints, following MATLAB's documented
//! default algorithm: generalized pattern search with the 2N positive basis
//! [+e1 .. +eN, -e1 .. -eN], polled in that fixed order and stopping at the
//! first improvement; the mesh doubles after a successful poll and halves
//! after an unsuccessful one. Poll points outside the bounds are skipped.
//!
//! MATLAB's own implementation is closed source. Its mesh scaling
//! [`ScaleMesh`] and some tie-breaking details are not documented, so the
//! search can take a slightly different path and end at a slightly different
//! point than MATLAB, within the stopping tolerances.

#[derive(Clone, Copy, Debug)]
pub struct PatternOptions {
    /// MaxIterations [MATLAB default 100 * N; tracking passes 500]
    pub max_iter: usize,
    /// MaxFunctionEvaluations; `None` means MATLAB's default of 2000 * N
    pub max_fun_evals: Option<usize>,
    /// FunctionTolerance [TolFun; default 1e-6]
    pub tol_fun: f64,
    /// StepTolerance [TolX; default 1e-6]
    pub tol_x: f64,
    /// MeshTolerance [default 1e-6]
    pub tol_mesh: f64,
    /// InitialMeshSize [default 1]
    pub initial_mesh: f64,
    /// MeshExpansionFactor [default 2]
    pub expansion: f64,
    /// MeshContractionFactor [default 0.5]
    pub contraction: f64,
}

impl Default for PatternOptions {
    fn default() -> Self {
        PatternOptions {
            max_iter: 200,
            max_fun_evals: None,
            tol_fun: 1e-6,
            tol_x: 1e-6,
            tol_mesh: 1e-6,
            initial_mesh: 1.0,
            expansion: 2.0,
            contraction: 0.5,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PatternResult {
    pub x: Vec<f64>,
    pub fval: f64,
    pub iterations: usize,
    pub evals: usize,
}

pub fn patternsearch(
    mut f: impl FnMut(&[f64]) -> f64,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    o: &PatternOptions,
) -> PatternResult {
    search(x0, lb, ub, o, |pts, fx, budget| {
        // In order, up to the first improvement
        let mut vals = Vec::with_capacity(pts.len());
        for y in pts.iter().take(budget) {
            let fy = f(y);
            vals.push(fy);
            if fy < fx {
                break;
            }
        }
        vals
    })
}

/// `patternsearch` with the points of each poll graded at the same time on
/// several threads. Same result and evaluation count as `patternsearch`:
/// the values are then read in poll order, up to the first improvement.
pub fn patternsearch_par(
    f: impl Fn(&[f64]) -> f64 + Sync,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    o: &PatternOptions,
) -> PatternResult {
    use rayon::prelude::*;
    search(x0, lb, ub, o, |pts, _, budget| {
        let n = pts.len().min(budget);
        pts[..n].par_iter().map(|y| f(y)).collect()
    })
}

/// The search, with `poll(points, f(x), budget)` grading poll points in
/// order: at least up to the first one better than f(x) or the budget.
fn search(
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    o: &PatternOptions,
    mut poll: impl FnMut(&[Vec<f64>], f64, usize) -> Vec<f64>,
) -> PatternResult {
    let n = x0.len();
    assert!(lb.len() == n && ub.len() == n, "bounds must match x0");
    let max_evals = o.max_fun_evals.unwrap_or(2000 * n);

    // Start inside the bounds
    let mut x: Vec<f64> = (0..n).map(|i| x0[i].max(lb[i]).min(ub[i])).collect();
    let mut fx = poll(std::slice::from_ref(&x), f64::NEG_INFINITY, 1)[0];
    let mut evals = 1;
    let mut mesh = o.initial_mesh;
    let mut iter = 0;
    let mut pts: Vec<Vec<f64>> = Vec::with_capacity(2 * n);

    while iter < o.max_iter && evals < max_evals && mesh >= o.tol_mesh {
        iter += 1;
        // Poll points inside the bounds, in order
        pts.clear();
        for k in 0..2 * n {
            let (i, s) = if k < n { (k, 1.0) } else { (k - n, -1.0) };
            let mut y = x.clone();
            y[i] += s * mesh;
            if y[i] >= lb[i] && y[i] <= ub[i] {
                pts.push(y);
            }
        }
        let vals = poll(&pts, fx, max_evals - evals);
        let mut improved = None;
        for (j, &fy) in vals.iter().enumerate() {
            evals += 1;
            if fy < fx {
                improved = Some((j, fy));
                break;
            }
            if evals >= max_evals {
                break;
            }
        }

        match improved {
            Some((j, fy)) => {
                let step = mesh;
                let df = fx - fy;
                x.copy_from_slice(&pts[j]);
                fx = fy;
                mesh *= o.expansion;
                // Small change in value from a small step: done
                if df < o.tol_fun && step < o.tol_x {
                    break;
                }
            }
            None => {
                mesh *= o.contraction;
                if mesh < o.tol_x && mesh < o.tol_mesh {
                    break;
                }
            }
        }
    }
    PatternResult {
        x,
        fval: fx,
        iterations: iter,
        evals,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quadratic_inside_bounds() {
        let o = PatternOptions {
            max_iter: 500,
            tol_fun: 1e-8,
            tol_x: 1e-8,
            ..Default::default()
        };
        let r = patternsearch(
            |v| (v[0] - 0.42).powi(2) + 3.0 * (v[1] - 1.1).powi(2),
            &[0.5, 1.0],
            &[0.4, 1.0],
            &[0.6, 1.3],
            &o,
        );
        assert!(
            (r.x[0] - 0.42).abs() < 1e-5 && (r.x[1] - 1.1).abs() < 1e-5,
            "{r:?}"
        );
    }

    #[test]
    fn parallel_polls_give_the_same_search() {
        let f = |v: &[f64]| {
            (v[0] - 0.42).powi(2) + 3.0 * (v[1] - 1.1).powi(2) + (7.0 * v[0]).sin() * 0.01
        };
        let o = PatternOptions {
            max_iter: 500,
            max_fun_evals: Some(300),
            tol_fun: 1e-10,
            tol_x: 1e-10,
            ..Default::default()
        };
        let a = patternsearch(f, &[0.5, 1.0], &[0.4, 1.0], &[0.6, 1.3], &o);
        let b = patternsearch_par(f, &[0.5, 1.0], &[0.4, 1.0], &[0.6, 1.3], &o);
        assert_eq!(
            (a.x, a.fval, a.iterations, a.evals),
            (b.x, b.fval, b.iterations, b.evals)
        );
    }

    #[test]
    fn minimum_on_a_bound() {
        let r = patternsearch(
            |v| v[0] + v[1],
            &[0.5, 1.2],
            &[0.4, 1.0],
            &[0.6, 1.3],
            &Default::default(),
        );
        assert!(
            (r.x[0] - 0.4).abs() < 1e-5 && (r.x[1] - 1.0).abs() < 1e-5,
            "{r:?}"
        );
    }

    #[test]
    fn start_outside_bounds_is_moved_in() {
        let r = patternsearch(
            |v| (v[0] - 0.5).powi(2),
            &[2.0],
            &[0.0],
            &[1.0],
            &Default::default(),
        );
        assert!((r.x[0] - 0.5).abs() < 1e-5, "{r:?}");
    }
}
