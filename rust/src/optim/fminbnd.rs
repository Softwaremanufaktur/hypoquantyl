//! `fminbnd`: minimum of a function of one variable on an interval, by golden
//! section search with parabolic steps [Brent's method, as in Forsythe,
//! Malcolm and Moler, which MATLAB's `fminbnd` follows], with MATLAB's default
//! options.

#[derive(Clone, Copy, Debug)]
pub struct FminbndOptions {
    /// TolX [default 1e-4]
    pub tol_x: f64,
    /// MaxFunEvals [default 500]
    pub max_fun_evals: usize,
    /// MaxIter [default 500]
    pub max_iter: usize,
}

impl Default for FminbndOptions {
    fn default() -> Self {
        FminbndOptions {
            tol_x: 1e-4,
            max_fun_evals: 500,
            max_iter: 500,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FminbndResult {
    pub x: f64,
    pub fval: f64,
    pub evals: usize,
}

/// MATLAB's `sign(v) + (v == 0)`: +1 or -1, never 0.
fn sgn(v: f64) -> f64 {
    if v < 0.0 {
        -1.0
    } else {
        1.0
    }
}

pub fn fminbnd(
    mut f: impl FnMut(f64) -> f64,
    ax: f64,
    bx: f64,
    o: &FminbndOptions,
) -> FminbndResult {
    let seps = f64::EPSILON.sqrt();
    let c = 0.5 * (3.0 - 5f64.sqrt());
    let (mut a, mut b) = (ax, bx);
    let mut v = a + c * (b - a);
    let mut w = v;
    let mut xf = v;
    let (mut d, mut e) = (0.0f64, 0.0f64);
    let mut fx = f(xf);
    let mut num = 1usize;
    let mut iter = 0usize;
    let (mut fv, mut fw) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = seps * xf.abs() + o.tol_x / 3.0;
    let mut tol2 = 2.0 * tol1;

    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        // Try a parabolic fit
        if e.abs() > tol1 {
            golden = false;
            let mut r = (xf - w) * (fx - fv);
            let mut q = (xf - v) * (fx - fw);
            let mut p = (xf - v) * q - (xf - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            r = e;
            e = d;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                // Parabolic step
                d = p / q;
                let x = xf + d;
                // Do not evaluate too close to the ends
                if (x - a) < tol2 || (b - x) < tol2 {
                    d = tol1 * sgn(xm - xf);
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            d = c * e;
        }

        // Do not evaluate too close to the current best
        let x = xf + sgn(d) * d.abs().max(tol1);
        let fu = f(x);
        num += 1;
        iter += 1;

        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            v = w;
            fv = fw;
            w = xf;
            fw = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fw || w == xf {
                v = w;
                fv = fw;
                w = x;
                fw = fu;
            } else if fu <= fv || v == xf || v == w {
                v = x;
                fv = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = seps * xf.abs() + o.tol_x / 3.0;
        tol2 = 2.0 * tol1;

        if num >= o.max_fun_evals || iter >= o.max_iter {
            break;
        }
    }
    FminbndResult {
        x: xf,
        fval: fx,
        evals: num,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parabola() {
        let r = fminbnd(|x| (x - 0.3).powi(2), 0.0, 1.0, &Default::default());
        assert!((r.x - 0.3).abs() < 1e-4, "{r:?}");
    }

    #[test]
    fn minimum_at_an_end() {
        let r = fminbnd(|x| x, 0.0, 1.0, &Default::default());
        assert!(r.x < 1e-3, "{r:?}");
    }

    #[test]
    fn kink() {
        let r = fminbnd(|x| (x - 0.71).abs(), 0.0, 1.0, &Default::default());
        assert!((r.x - 0.71).abs() < 1e-4, "{r:?}");
    }
}
