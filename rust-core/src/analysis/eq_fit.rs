//! Pure-Rust nonlinear least squares (TRF) and constrained gain polytope solvers.
//!
//! Direct port of `mic_eq.analysis.auto_eq_parts.eq_fit` replacing SciPy's
//! `least_squares(method="trf", tr_solver="exact", jac="2-point")` and the
//! Goldfarb-Idnani dual active-set QP + Gauss-Newton/SQP refinement solvers.
//!
//! The least-squares part is derived from SciPy, which is distributed under this licence:
//!
//! ```text
//! Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
//! All rights reserved.
//!
//! Redistribution and use in source and binary forms, with or without
//! modification, are permitted provided that the following conditions
//! are met:
//!
//! 1. Redistributions of source code must retain the above copyright
//!    notice, this list of conditions and the following disclaimer.
//!
//! 2. Redistributions in binary form must reproduce the above
//!    copyright notice, this list of conditions and the following
//!    disclaimer in the documentation and/or other materials provided
//!    with the distribution.
//!
//! 3. Neither the name of the copyright holder nor the names of its
//!    contributors may be used to endorse or promote products derived
//!    from this software without specific prior written permission.
//!
//! THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
//! "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
//! LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
//! A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
//! OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
//! SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
//! LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
//! DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
//! THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
//! (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
//! OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//! ```
//!
//! The projection and refinement solvers are original code (a Goldfarb-Idnani dual active-set QP
//! for the identity Hessian and a Gauss-Newton/SQP loop around it).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::catch_panic;
use crate::py_buffer;

const EPS: f64 = f64::EPSILON;
const FEASIBILITY_TOLERANCE: f64 = 1e-12;

/// Outcome of a bounded least-squares solve.
#[derive(Clone, Debug)]
pub struct LeastSquaresResult {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    pub cost: f64,
    pub jac: Vec<f64>,
    pub grad: Vec<f64>,
    pub optimality: f64,
    pub active_mask: Vec<i64>,
    pub nfev: usize,
    pub njev: usize,
    pub status: i32,
    pub success: bool,
    pub message: String,
}

/// Error from `bounded_least_squares` or `refine_gains`.
///
/// Keeps validation errors separate from callback errors so Python exceptions
/// (for example `AnalysisCancelled`) propagate completely unchanged.
#[derive(Clone, Debug)]
pub enum FitError<E> {
    InvalidInput(String),
    Callback(E),
}

impl<E> FitError<E> {
    fn into_py_err(self) -> PyErr
    where
        E: Into<PyErr>,
    {
        match self {
            FitError::InvalidInput(msg) => PyValueError::new_err(msg),
            FitError::Callback(err) => err.into(),
        }
    }
}

fn termination_message(status: i32) -> &'static str {
    match status {
        0 => "The maximum number of function evaluations is exceeded.",
        1 => "`gtol` termination condition is satisfied.",
        2 => "`ftol` termination condition is satisfied.",
        3 => "`xtol` termination condition is satisfied.",
        4 => "Both `ftol` and `xtol` termination conditions are satisfied.",
        _ => "Unknown termination status.",
    }
}

// ---------------------------------------------------------------------------------------
// Dense f64 linear algebra primitives (no external crates).
// ---------------------------------------------------------------------------------------

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn norm2(v: &[f64]) -> f64 {
    // Scaled Euclidean norm to avoid overflow/underflow in intermediate squares.
    let mut scale = 0.0_f64;
    let mut ssq = 1.0_f64;
    for &x in v {
        if !x.is_finite() {
            // Match numpy.linalg.norm propagation for NaN/Inf.
            return dot(v, v).sqrt();
        }
        let ax = x.abs();
        if ax != 0.0 {
            if scale < ax {
                let r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                let r = ax / scale;
                ssq += r * r;
            }
        }
    }
    scale * ssq.sqrt()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    let mut max_val = 0.0_f64;
    for &x in v {
        if x.is_nan() {
            return f64::NAN;
        }
        let ax = x.abs();
        if ax > max_val {
            max_val = ax;
        }
    }
    max_val
}

#[inline]
fn nextafter(x: f64, to: f64) -> f64 {
    if x.is_nan() || to.is_nan() {
        return f64::NAN;
    }
    if x == to {
        return to;
    }
    if to > x {
        x.next_up()
    } else {
        x.next_down()
    }
}

#[inline]
fn py_sign(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Matrix-vector product `y = A * x` where `A` is row-major `m x n`.
fn mat_vec(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; m];
    for (i, yi) in y.iter_mut().enumerate() {
        let row = &a[i * n..(i + 1) * n];
        *yi = dot(row, x);
    }
    y
}

/// Transpose matrix-vector product `y = A^T * x` where `A` is row-major `m x n`.
fn mat_t_vec(a: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for (i, &xi) in x.iter().enumerate().take(m) {
        let row = &a[i * n..(i + 1) * n];
        for (yj, &aij) in y.iter_mut().zip(row.iter()) {
            *yj += aij * xi;
        }
    }
    y
}

/// Transpose a row-major `m x n` matrix into row-major `n x m`.
fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut t = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// Thin Householder QR factorization of row-major `m x n` matrix `a` (`m >= n`).
///
/// Forms only the `m x n` thin `Q` factor by accumulating Householder
/// reflectors backward from `col = n - 1` down to `0`, avoiding the
/// `O(m^2 n)` work and `O(m^2)` allocation of full QR.
fn householder_qr_thin(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    debug_assert!(m >= n);
    let mut r_work = a.to_vec();
    let mut betas = vec![0.0_f64; n];

    for col in 0..n {
        let mut norm_x_sq = 0.0;
        for i in col..m {
            let val = r_work[i * n + col];
            norm_x_sq += val * val;
        }
        let norm_x = norm_x_sq.sqrt();
        if norm_x == 0.0 {
            continue;
        }
        let x0 = r_work[col * n + col];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm_x;
        let v0 = x0 - alpha;
        let inv_v0 = 1.0 / v0;

        let mut v_norm_sq = 1.0;
        for i in (col + 1)..m {
            let scaled = r_work[i * n + col] * inv_v0;
            r_work[i * n + col] = scaled;
            v_norm_sq += scaled * scaled;
        }
        let beta = 2.0 / v_norm_sq;
        betas[col] = beta;

        // Apply H = I - beta * v * v^T from the left to R[col..m, col+1..n].
        for j in (col + 1)..n {
            let mut s = r_work[col * n + j];
            for i in (col + 1)..m {
                s += r_work[i * n + col] * r_work[i * n + j];
            }
            let factor = beta * s;
            r_work[col * n + j] -= factor;
            for i in (col + 1)..m {
                r_work[i * n + j] -= factor * r_work[i * n + col];
            }
        }
        r_work[col * n + col] = alpha;
    }

    let mut r_top = vec![0.0_f64; n * n];
    for i in 0..n {
        r_top[i * n + i..i * n + n].copy_from_slice(&r_work[i * n + i..i * n + n]);
    }

    // Accumulate thin Q (m x n) = H_0 * ... * H_{n-1} * [I_n; 0].
    let mut q_thin = vec![0.0_f64; m * n];
    for i in 0..n {
        q_thin[i * n + i] = 1.0;
    }
    for col in (0..n).rev() {
        let beta = betas[col];
        if beta == 0.0 {
            continue;
        }
        for j in col..n {
            let mut s = q_thin[col * n + j];
            for i in (col + 1)..m {
                s += r_work[i * n + col] * q_thin[i * n + j];
            }
            let factor = beta * s;
            q_thin[col * n + j] -= factor;
            for i in (col + 1)..m {
                q_thin[i * n + j] -= factor * r_work[i * n + col];
            }
        }
    }

    (q_thin, r_top)
}

/// Full Householder QR factorization into caller-provided scratch buffers.
///
/// `q` is resized to `m * m`, `r` to `m * n`, and `v` to at least `m`.
fn householder_qr_full_into(
    a: &[f64],
    m: usize,
    n: usize,
    q: &mut Vec<f64>,
    r: &mut Vec<f64>,
    v: &mut Vec<f64>,
) {
    r.clear();
    r.extend_from_slice(a);
    q.clear();
    q.resize(m * m, 0.0);
    for i in 0..m {
        q[i * m + i] = 1.0;
    }
    if v.len() < m {
        v.resize(m, 0.0);
    }
    let k = m.min(n);

    for col in 0..k {
        let len = m - col;
        let mut norm_x_sq = 0.0;
        for i in col..m {
            let val = r[i * n + col];
            norm_x_sq += val * val;
        }
        let norm_x = norm_x_sq.sqrt();
        if norm_x == 0.0 {
            continue;
        }
        let x0 = r[col * n + col];
        let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
        let alpha = -sign * norm_x;
        let v0 = x0 - alpha;

        v[0] = v0;
        let mut v_norm_sq = v0 * v0;
        for idx in 1..len {
            let val = r[(col + idx) * n + col];
            v[idx] = val;
            v_norm_sq += val * val;
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply H = I - beta * v * v^T from the left to R[col..m, col..n].
        for j in col..n {
            let mut s = 0.0;
            for idx in 0..len {
                s += v[idx] * r[(col + idx) * n + j];
            }
            let factor = beta * s;
            for idx in 0..len {
                r[(col + idx) * n + j] -= factor * v[idx];
            }
        }
        r[col * n + col] = alpha;
        for i in (col + 1)..m {
            r[i * n + col] = 0.0;
        }

        // Accumulate H into Q from the right: Q[:, col..m] *= (I - beta * v * v^T).
        for i in 0..m {
            let mut s = 0.0;
            for idx in 0..len {
                s += q[i * m + (col + idx)] * v[idx];
            }
            let factor = beta * s;
            for idx in 0..len {
                q[i * m + (col + idx)] -= factor * v[idx];
            }
        }
    }
}

/// Complete an orthonormal basis for the columns of `u` (row-major `n x n`)
/// for columns marked `false` in `nonzero`, using modified Gram-Schmidt with
/// reorthogonalization.
fn complete_orthonormal_columns(u: &mut [f64], n: usize, nonzero: &[bool]) {
    let mut cand = vec![0.0; n];
    for col in 0..n {
        if nonzero[col] {
            continue;
        }
        let mut best_norm = -1.0_f64;
        let mut best_vec = vec![0.0; n];
        for e in 0..n {
            cand.fill(0.0);
            cand[e] = 1.0;
            // Two passes of modified Gram-Schmidt against all already-valid columns.
            for _pass in 0..2 {
                for j in 0..n {
                    if j == col || (j > col && !nonzero[j]) {
                        continue;
                    }
                    let mut s = 0.0;
                    for i in 0..n {
                        s += u[i * n + j] * cand[i];
                    }
                    for i in 0..n {
                        cand[i] -= s * u[i * n + j];
                    }
                }
            }
            let cnorm = norm2(&cand);
            if cnorm > best_norm {
                best_norm = cnorm;
                best_vec.copy_from_slice(&cand);
            }
            if cnorm > 0.5 {
                break;
            }
        }
        if best_norm > 0.0 {
            let inv = 1.0 / best_norm;
            for i in 0..n {
                u[i * n + col] = best_vec[i] * inv;
            }
        } else {
            for i in 0..n {
                u[i * n + col] = if i == col { 1.0 } else { 0.0 };
            }
        }
    }
}

/// Thin SVD of row-major `m x n` matrix `a`.
///
/// Result of [`thin_svd`]: `(u, s, vt)` where `u` is `m x k`, `s` is `k`, and `vt` is `k x n`.
pub type ThinSvdFactors = (Vec<f64>, Vec<f64>, Vec<f64>);

/// Thin singular value decomposition of a row-major `m x n` matrix.
///
/// Returns `(u, s, vt)` where `k = m.min(n)`, `u` is row-major `m x k`,
/// `s` has length `k` sorted descending, and `vt` is row-major `k x n`,
/// satisfying `U * diag(s) * Vt = A`, `U^T * U = I_k`, and `Vt * Vt^T = I_k`
/// to near machine precision (~1e-15).
///
/// Implemented via Householder QR reduction followed by one-sided Jacobi SVD
/// on the `k x k` upper-triangular factor `R` (operating on `A^T` when `m < n`).
pub fn thin_svd(a: &[f64], m: usize, n: usize) -> Result<ThinSvdFactors, String> {
    if a.len() != m * n {
        return Err("matrix slice length does not match dimensions".to_string());
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("array must not contain infs or NaNs".to_string());
    }
    let k = m.min(n);
    if k == 0 {
        return Ok((vec![0.0; m * k], Vec::new(), vec![0.0; k * n]));
    }
    if m < n {
        let at = transpose(a, m, n);
        let (u_t, s, vt_t) = thin_svd(&at, n, m)?;
        // A = (U_t * diag(s) * Vt_t)^T = Vt_t^T * diag(s) * U_t^T
        let u = transpose(&vt_t, k, m);
        let vt = transpose(&u_t, n, k);
        return Ok((u, s, vt));
    }

    // m >= n: thin Householder QR -> Q_thin (m x n), R (n x n).
    let (q_thin, mut w) = householder_qr_thin(a, m, n);

    // One-sided Jacobi on columns of W, accumulating right rotations into V (n x n).
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    // Scale tolerance to machine precision.
    let tol = 10.0 * EPS;
    let max_sweeps = 100usize;

    for _sweep in 0..max_sweeps {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = 0.0;
                for i in 0..n {
                    let wp = w[i * n + p];
                    let wq = w[i * n + q];
                    alpha += wp * wp;
                    beta += wq * wq;
                    gamma += wp * wq;
                }
                let denom = (alpha * beta).sqrt();
                if denom == 0.0 || gamma.abs() <= tol * denom {
                    continue;
                }
                converged = false;

                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign_zeta = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign_zeta / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for i in 0..n {
                    let wp = w[i * n + p];
                    let wq = w[i * n + q];
                    w[i * n + p] = c * wp - s * wq;
                    w[i * n + q] = s * wp + c * wq;
                }
                for i in 0..n {
                    let vp = v[i * n + p];
                    let vq = v[i * n + q];
                    v[i * n + p] = c * vp - s * vq;
                    v[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sigma = vec![0.0; n];
    let mut u_r = vec![0.0; n * n];
    let mut nonzero = vec![false; n];
    let max_sigma = (0..n)
        .map(|j| {
            let mut ssq = 0.0;
            for i in 0..n {
                let val = w[i * n + j];
                ssq += val * val;
            }
            ssq.sqrt()
        })
        .fold(0.0_f64, f64::max);
    let zero_thresh = max_sigma * EPS * 0.1;

    for j in 0..n {
        let mut ssq = 0.0;
        for i in 0..n {
            let val = w[i * n + j];
            ssq += val * val;
        }
        let s_j = ssq.sqrt();
        sigma[j] = s_j;
        if s_j > 0.0 && s_j >= zero_thresh {
            let inv = 1.0 / s_j;
            for i in 0..n {
                u_r[i * n + j] = w[i * n + j] * inv;
            }
            nonzero[j] = true;
        }
    }
    if nonzero.iter().any(|&nz| !nz) {
        complete_orthonormal_columns(&mut u_r, n, &nonzero);
    }

    // Sort singular values descending.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a_idx, &b_idx| sigma[b_idx].total_cmp(&sigma[a_idx]));

    let mut s_sorted = Vec::with_capacity(n);
    let mut vt = vec![0.0; n * n];
    let mut u_r_sorted = vec![0.0; n * n];
    for (new_idx, &old_idx) in order.iter().enumerate() {
        s_sorted.push(sigma[old_idx]);
        for i in 0..n {
            u_r_sorted[i * n + new_idx] = u_r[i * n + old_idx];
            vt[new_idx * n + i] = v[i * n + old_idx];
        }
    }

    // Compute U (m x n) = Q_thin (m x n) * U_r_sorted (n x n).
    let mut u = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..n {
                sum += q_thin[i * n + p] * u_r_sorted[p * n + j];
            }
            u[i * n + j] = sum;
        }
    }

    Ok((u, s_sorted, vt))
}

/// Solve `R * x = b` into caller-provided `x` where `R` is upper triangular
/// with row stride `r_stride` and size `k`.
fn solve_upper_triangular_into(r: &[f64], r_stride: usize, k: usize, b: &[f64], x: &mut [f64]) {
    for i in (0..k).rev() {
        let mut s = b[i];
        for j in (i + 1)..k {
            s -= r[i * r_stride + j] * x[j];
        }
        x[i] = s / r[i * r_stride + i];
    }
}

/// Solve `L * x = b` into caller-provided `x` where `L` is lower triangular row-major `n x n`.
fn solve_lower_triangular_into(l: &[f64], n: usize, b: &[f64], x: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
}

/// Solve `L^T * x = b` into caller-provided `x` where `L` is lower triangular row-major `n x n`.
fn solve_lower_transpose_into(l: &[f64], n: usize, b: &[f64], x: &mut [f64]) {
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
}

/// Lower-triangular Cholesky factorization `A = L * L^T` into caller-provided `l`.
fn cholesky_into(a: &[f64], n: usize, l: &mut [f64]) -> bool {
    l.fill(0.0);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return false;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    true
}

// ---------------------------------------------------------------------------------------
// scipy/optimize/_lsq/common.py (the parts trf_bounds with the exact solver uses)
// ---------------------------------------------------------------------------------------

pub fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Result<(f64, f64), String> {
    let a = dot(s, s);
    if a == 0.0 {
        return Err("`s` is zero.".to_string());
    }
    let b = dot(x, s);
    let mut c = dot(x, x) - delta * delta;
    if c > 0.0 {
        if c <= 1e-12 * delta * delta {
            c = 0.0;
        } else {
            return Err("`x` is not within the trust region.".to_string());
        }
    }
    let d = (b * b - a * c).max(0.0).sqrt();
    let q = -(b + d.copysign(b));
    if q == 0.0 {
        return Ok((0.0, 0.0));
    }
    let t1 = q / a;
    let t2 = c / q;
    if t1 < t2 {
        Ok((t1, t2))
    } else {
        Ok((t2, t1))
    }
}

/// Solve the trust-region least-squares subproblem.
///
/// `v` is row-major `n x k` where `k = s.len()` (matches `V = Vh.T` in SciPy).
#[allow(clippy::too_many_arguments)]
pub fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    uf: &[f64],
    s: &[f64],
    v: &[f64],
    delta: f64,
    initial_alpha: Option<f64>,
    rtol: f64,
    max_iter: usize,
) -> (Vec<f64>, f64) {
    let k = s.len();
    let phi_and_derivative = |alpha: f64, suf: &[f64], s: &[f64], delta: f64| -> (f64, f64) {
        let mut norm_sq = 0.0;
        let mut dsum = 0.0;
        for (&suf_i, &s_i) in suf.iter().zip(s.iter()) {
            let denom = s_i * s_i + alpha;
            if denom == 0.0 {
                continue;
            }
            let ratio = suf_i / denom;
            norm_sq += ratio * ratio;
            dsum += (suf_i * suf_i) / (denom * denom * denom);
        }
        let p_norm = norm_sq.sqrt();
        if p_norm == 0.0 {
            return (-delta, 0.0);
        }
        let phi = p_norm - delta;
        let phi_prime = -dsum / p_norm;
        (phi, phi_prime)
    };

    let suf: Vec<f64> = s
        .iter()
        .zip(uf.iter())
        .map(|(&si, &ufi)| si * ufi)
        .collect();

    if delta == 0.0 || norm2(&suf) == 0.0 {
        return (vec![0.0; n], 0.0);
    }

    let full_rank = if m >= n && k > 0 {
        let threshold = EPS * m as f64 * s[0];
        s[k - 1] > threshold
    } else {
        false
    };

    if full_rank {
        let div: Vec<f64> = uf.iter().zip(s.iter()).map(|(&u, &si)| u / si).collect();
        let mut p = mat_vec(v, n, k, &div);
        for pi in &mut p {
            *pi = -*pi;
        }
        if norm2(&p) <= delta {
            return (p, 0.0);
        }
    }

    let alpha_upper = norm2(&suf) / delta;
    let mut alpha_upper_cur = alpha_upper;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0, &suf, s, delta);
        if phi_prime != 0.0 && phi_prime.is_finite() {
            -phi / phi_prime
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut alpha = match initial_alpha {
        None => (0.001 * alpha_upper_cur).max((alpha_lower * alpha_upper_cur).sqrt()),
        Some(a) if !full_rank && a == 0.0 => {
            (0.001 * alpha_upper_cur).max((alpha_lower * alpha_upper_cur).sqrt())
        }
        Some(a) => a,
    };

    for _ in 0..max_iter {
        if alpha < alpha_lower || alpha > alpha_upper_cur {
            alpha = (0.001 * alpha_upper_cur).max((alpha_lower * alpha_upper_cur).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha, &suf, s, delta);
        if phi < 0.0 {
            alpha_upper_cur = alpha;
        }
        if phi_prime == 0.0 || !phi_prime.is_finite() {
            break;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < rtol * delta {
            break;
        }
    }

    let rhs: Vec<f64> = suf
        .iter()
        .zip(s.iter())
        .map(|(&sufi, &si)| {
            let denom = si * si + alpha;
            if denom == 0.0 {
                0.0
            } else {
                sufi / denom
            }
        })
        .collect();
    let mut p = mat_vec(v, n, k, &rhs);
    for pi in &mut p {
        *pi = -*pi;
    }
    let p_norm = norm2(&p);
    if p_norm > 0.0 {
        let scale = delta / p_norm;
        for pi in &mut p {
            *pi *= scale;
        }
    }
    (p, alpha)
}

fn update_tr_radius(
    mut delta: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    step_norm: f64,
    bound_hit: bool,
) -> (f64, f64) {
    let ratio = if predicted_reduction > 0.0 {
        actual_reduction / predicted_reduction
    } else if predicted_reduction == 0.0 && actual_reduction == 0.0 {
        1.0
    } else {
        0.0
    };
    if ratio < 0.25 {
        delta = 0.25 * step_norm;
    } else if ratio > 0.75 && bound_hit {
        delta *= 2.0;
    }
    (delta, ratio)
}

fn build_quadratic_1d(
    j_mat: &[f64],
    m: usize,
    n: usize,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
    s0: Option<&[f64]>,
) -> (f64, f64, f64) {
    let v = mat_vec(j_mat, m, n, s);
    let mut a = dot(&v, &v);
    if let Some(d) = diag {
        for i in 0..n {
            a += s[i] * d[i] * s[i];
        }
    }
    a *= 0.5;
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0_vec) = s0 {
        let u = mat_vec(j_mat, m, n, s0_vec);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0_vec);
        if let Some(d) = diag {
            for i in 0..n {
                b += s0_vec[i] * d[i] * s[i];
                c += 0.5 * s0_vec[i] * d[i] * s0_vec[i];
            }
        }
    }
    (a, b, c)
}

pub fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut candidates = [lb, ub, 0.0];
    let mut count = 2usize;
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            candidates[2] = extremum;
            count = 3;
        }
    }
    let mut best_t = candidates[0];
    let mut best_y = best_t * (a * best_t + b) + c;
    for &t in &candidates[1..count] {
        let y = t * (a * t + b) + c;
        if y < best_y {
            best_y = y;
            best_t = t;
        }
    }
    (best_t, best_y)
}

fn evaluate_quadratic(
    j_mat: &[f64],
    m: usize,
    n: usize,
    g: &[f64],
    s: &[f64],
    diag: Option<&[f64]>,
) -> f64 {
    let js = mat_vec(j_mat, m, n, s);
    let mut q = dot(&js, &js);
    if let Some(d) = diag {
        for i in 0..n {
            q += s[i] * d[i] * s[i];
        }
    }
    let linear = dot(s, g);
    0.5 * q + linear
}

fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter()
        .zip(lb.iter().zip(ub.iter()))
        .all(|(&xi, (&li, &ui))| xi >= li && xi <= ui)
}

fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i64>) {
    let n = x.len();
    let mut steps = vec![f64::INFINITY; n];
    let mut min_step = f64::INFINITY;
    for i in 0..n {
        if s[i] != 0.0 {
            let st = ((lb[i] - x[i]) / s[i]).max((ub[i] - x[i]) / s[i]);
            steps[i] = st;
            if st < min_step {
                min_step = st;
            }
        }
    }
    let hits = (0..n)
        .map(|i| {
            if steps[i] == min_step {
                py_sign(s[i]) as i64
            } else {
                0
            }
        })
        .collect();
    (min_step, hits)
}

fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i64> {
    let n = x.len();
    let mut active = vec![0i64; n];
    if rtol == 0.0 {
        for i in 0..n {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
        }
        return active;
    }
    for i in 0..n {
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_threshold = rtol * 1.0_f64.max(lb[i].abs());
        let upper_threshold = rtol * 1.0_f64.max(ub[i].abs());
        if lb[i].is_finite() && lower_dist <= upper_dist.min(lower_threshold) {
            active[i] = -1;
        }
        if ub[i].is_finite() && upper_dist <= lower_dist.min(upper_threshold) {
            active[i] = 1;
        }
    }
    active
}

fn make_strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let n = x.len();
    let mut x_new = x.to_vec();
    let active = find_active_constraints(x, lb, ub, rstep);
    for i in 0..n {
        if active[i] == -1 {
            x_new[i] = if rstep == 0.0 {
                nextafter(lb[i], ub[i])
            } else {
                lb[i] + rstep * 1.0_f64.max(lb[i].abs())
            };
        } else if active[i] == 1 {
            x_new[i] = if rstep == 0.0 {
                nextafter(ub[i], lb[i])
            } else {
                ub[i] - rstep * 1.0_f64.max(ub[i].abs())
            };
        }
        if x_new[i] < lb[i] || x_new[i] > ub[i] {
            x_new[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
    x_new
}

fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let mut v = vec![1.0; n];
    let mut dv = vec![0.0; n];
    for i in 0..n {
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
    (v, dv)
}

fn check_termination(
    d_f: f64,
    f_cost: f64,
    dx_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<i32> {
    let ftol_satisfied = d_f < ftol * f_cost && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    match (ftol_satisfied, xtol_satisfied) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        (false, false) => None,
    }
}

// ---------------------------------------------------------------------------------------
// scipy/optimize/_numdiff.py: approx_derivative(method="2-point", bounds=...)
// ---------------------------------------------------------------------------------------

fn adjust_scheme_to_bounds_one_sided(x0: &[f64], h: &[f64], lb: &[f64], ub: &[f64]) -> Vec<f64> {
    if lb
        .iter()
        .zip(ub.iter())
        .all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY)
    {
        return h.to_vec();
    }
    let n = x0.len();
    let mut h_adj = h.to_vec();
    for i in 0..n {
        let lower_dist = x0[i] - lb[i];
        let upper_dist = ub[i] - x0[i];
        let x = x0[i] + h[i];
        let violated = x < lb[i] || x > ub[i];
        let fitting = h[i].abs() <= lower_dist.max(upper_dist);
        if violated && fitting {
            h_adj[i] = -h_adj[i];
        } else if !fitting {
            if upper_dist >= lower_dist {
                h_adj[i] = upper_dist;
            } else {
                h_adj[i] = -lower_dist;
            }
        }
    }
    h_adj
}

fn two_point_jacobian_with_col_eval<E, J>(
    fun_col: &mut J,
    x0: &[f64],
    f0: &[f64],
    lb: &[f64],
    ub: &[f64],
    f_eval_buf: &mut Vec<f64>,
) -> Result<Vec<f64>, E>
where
    J: FnMut(usize, &[f64], &mut [f64]) -> Result<(), E>,
{
    let n = x0.len();
    let m = f0.len();
    let rstep = EPS.sqrt();
    let h_raw: Vec<f64> = x0
        .iter()
        .map(|&xi| {
            let sign = if xi >= 0.0 { 1.0 } else { -1.0 };
            rstep * sign * 1.0_f64.max(xi.abs())
        })
        .collect();
    let h = adjust_scheme_to_bounds_one_sided(x0, &h_raw, lb, ub);

    // Return row-major m x n Jacobian.
    let mut jac = vec![0.0; m * n];
    let mut x1 = x0.to_vec();
    f_eval_buf.resize(m, 0.0);
    for col in 0..n {
        let mut x_probe = x0[col] + h[col];
        let mut dx = x_probe - x0[col];
        if dx == 0.0 {
            let alt = x0[col] - h[col];
            if alt >= lb[col] && alt <= ub[col] && alt != x0[col] {
                x_probe = alt;
                dx = x_probe - x0[col];
            } else {
                // Leave column zero rather than dividing by 0.0 on 0.5-ULP underflow.
                continue;
            }
        }
        x1[col] = x_probe;
        fun_col(col, &x1, f_eval_buf)?;
        x1[col] = x0[col];
        let inv_dx = 1.0 / dx;
        for row in 0..m {
            jac[row * n + col] = (f_eval_buf[row] - f0[row]) * inv_dx;
        }
    }
    Ok(jac)
}

// ---------------------------------------------------------------------------------------
// scipy/optimize/_lsq/trf.py
// ---------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn select_step(
    x: &[f64],
    j_h: &[f64],
    m: usize,
    n: usize,
    diag_h: &[f64],
    g_h: &[f64],
    p_in: &[f64],
    p_h_in: &[f64],
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
) -> (Vec<f64>, Vec<f64>, f64) {
    let x_plus_p: Vec<f64> = x.iter().zip(p_in.iter()).map(|(&a, &b)| a + b).collect();
    if in_bounds(&x_plus_p, lb, ub) {
        let p_value = evaluate_quadratic(j_h, m, n, g_h, p_h_in, Some(diag_h));
        return (p_in.to_vec(), p_h_in.to_vec(), -p_value);
    }

    let (p_stride, hits) = step_size_to_bound(x, p_in, lb, ub);

    let mut r_h = p_h_in.to_vec();
    for (rh, &h) in r_h.iter_mut().zip(hits.iter()) {
        if h != 0 {
            *rh = -*rh;
        }
    }
    let mut r: Vec<f64> = d
        .iter()
        .zip(r_h.iter())
        .map(|(&di, &rhi)| di * rhi)
        .collect();

    let mut p: Vec<f64> = p_in.iter().map(|&pi| pi * p_stride).collect();
    let mut p_h: Vec<f64> = p_h_in.iter().map(|&phi| phi * p_stride).collect();
    let x_on_bound: Vec<f64> = x.iter().zip(p.iter()).map(|(&xi, &pi)| xi + pi).collect();

    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta).unwrap_or((0.0, 0.0));
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);

    let r_stride_max = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride_max > 0.0 {
        let l = (1.0 - theta) * p_stride / r_stride_max;
        let u = if r_stride_max == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        (l, u)
    } else {
        (0.0, -1.0)
    };

    let r_value = if r_stride_l <= r_stride_u {
        let (a, b, c) = build_quadratic_1d(j_h, m, n, g_h, &r_h, Some(diag_h), Some(&p_h));
        let (r_stride, val) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        for i in 0..n {
            r_h[i] = r_h[i] * r_stride + p_h[i];
            r[i] = r_h[i] * d[i];
        }
        val
    } else {
        f64::INFINITY
    };

    for i in 0..n {
        p[i] *= theta;
        p_h[i] *= theta;
    }
    let p_value = evaluate_quadratic(j_h, m, n, g_h, &p_h, Some(diag_h));

    let mut ag_h: Vec<f64> = g_h.iter().map(|&gi| -gi).collect();
    let mut ag: Vec<f64> = d
        .iter()
        .zip(ag_h.iter())
        .map(|(&di, &ai)| di * ai)
        .collect();
    let ag_norm = norm2(&ag_h);
    let ag_value = if ag_norm == 0.0 {
        ag_h.fill(0.0);
        ag.fill(0.0);
        0.0
    } else {
        let ag_to_tr = delta / ag_norm;
        let (ag_to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
        let ag_stride_ub = if ag_to_bound < ag_to_tr {
            theta * ag_to_bound
        } else {
            ag_to_tr
        };
        let (a, b, _) = build_quadratic_1d(j_h, m, n, g_h, &ag_h, Some(diag_h), None);
        let (ag_stride, val) = minimize_quadratic_1d(a, b, 0.0, ag_stride_ub, 0.0);
        for i in 0..n {
            ag_h[i] *= ag_stride;
            ag[i] *= ag_stride;
        }
        val
    };

    if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r, r_h, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    }
}

/// Bounded Trust Region Reflective least-squares solver (`x_scale = 1.0`).
#[allow(clippy::too_many_arguments)]
pub fn bounded_least_squares<E, F>(
    fun: F,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
) -> Result<LeastSquaresResult, FitError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    bounded_least_squares_scaled(fun, x0, lb, ub, ftol, xtol, gtol, max_nfev, None)
}

/// Bounded Trust Region Reflective least-squares solver with optional per-variable `x_scale`.
#[allow(clippy::too_many_arguments)]
pub fn bounded_least_squares_scaled<E, F>(
    mut fun: F,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: Option<&[f64]>,
) -> Result<LeastSquaresResult, FitError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    let fun_ref = std::cell::RefCell::new(&mut fun);
    bounded_least_squares_with_col_eval(
        |x| (fun_ref.borrow_mut())(x),
        |_| {},
        |_col, x, out| {
            let vals = (fun_ref.borrow_mut())(x)?;
            if vals.len() == out.len() {
                out.copy_from_slice(&vals);
            }
            Ok(())
        },
        x0,
        lb,
        ub,
        ftol,
        xtol,
        gtol,
        max_nfev,
        x_scale,
    )
}

/// Bounded TRF solver supporting incremental single-column Jacobian evaluation
/// when only coordinate `col` changed relative to the last `on_accepted(x)` point.
#[allow(clippy::too_many_arguments)]
pub fn bounded_least_squares_with_col_eval<E, F, S, J>(
    mut fun: F,
    mut on_accepted: S,
    mut fun_col: J,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<usize>,
    x_scale: Option<&[f64]>,
) -> Result<LeastSquaresResult, FitError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    S: FnMut(&[f64]),
    J: FnMut(usize, &[f64], &mut [f64]) -> Result<(), E>,
{
    if let Some(cap) = max_nfev {
        if cap == 0 {
            return Err(FitError::InvalidInput(
                "`max_nfev` must be None or positive integer.".to_string(),
            ));
        }
    }
    let n = x0.len();
    if n == 0 || lb.len() != n || ub.len() != n {
        return Err(FitError::InvalidInput(
            "Inconsistent shapes between bounds and `x0`.".to_string(),
        ));
    }
    if lb
        .iter()
        .zip(ub.iter())
        .any(|(&l, &u)| l.is_nan() || u.is_nan() || l >= u)
    {
        return Err(FitError::InvalidInput(
            "Each lower bound must be strictly less than each upper bound.".to_string(),
        ));
    }
    if !in_bounds(x0, lb, ub) {
        return Err(FitError::InvalidInput(
            "Initial guess is outside of provided bounds".to_string(),
        ));
    }
    if lb
        .iter()
        .zip(ub.iter())
        .all(|(&l, &u)| l == f64::NEG_INFINITY && u == f64::INFINITY)
    {
        return Err(FitError::InvalidInput(
            "At least one finite bound is required (unbounded trf is not ported).".to_string(),
        ));
    }

    let scale: Vec<f64> = match x_scale {
        None => vec![1.0; n],
        Some(sc) => {
            if sc.len() != n {
                return Err(FitError::InvalidInput(
                    "Inconsistent shapes between `x_scale` and `x0`.".to_string(),
                ));
            }
            if sc.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(FitError::InvalidInput(
                    "`x_scale` must be array_like with positive numbers.".to_string(),
                ));
            }
            sc.to_vec()
        }
    };
    let scale_inv: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();

    if ftol < EPS && xtol < EPS && gtol < EPS {
        return Err(FitError::InvalidInput(format!(
            "At least one of the tolerances must be higher than machine epsilon ({EPS:.2e})."
        )));
    }

    let x0_feas = make_strictly_feasible(x0, lb, ub, 1e-10);
    let f0 = fun(&x0_feas).map_err(FitError::Callback)?;
    let m = f0.len();
    if f0.iter().any(|v| !v.is_finite()) {
        return Err(FitError::InvalidInput(
            "Residuals are not finite in the initial point.".to_string(),
        ));
    }
    let mut f_eval_buf = vec![0.0_f64; m];
    on_accepted(&x0_feas);
    let j0 = two_point_jacobian_with_col_eval(&mut fun_col, &x0_feas, &f0, lb, ub, &mut f_eval_buf)
        .map_err(FitError::Callback)?;

    let mut x = x0_feas.clone();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut nfev = 1usize;

    let mut j_mat = j0;
    let mut njev = 1usize;
    let mut cost = 0.5 * dot(&f, &f);
    let mut g = mat_t_vec(&j_mat, m, n, &f);

    let (mut v0, dv0) = cl_scaling_vector(&x, &g, lb, ub);
    for i in 0..n {
        if dv0[i] != 0.0 {
            v0[i] *= scale_inv[i];
        }
    }
    let delta_init_vec: Vec<f64> = (0..n)
        .map(|i| x0_feas[i] * scale_inv[i] / v0[i].sqrt())
        .collect();
    let mut delta = norm2(&delta_init_vec);
    if delta == 0.0 {
        delta = 1.0;
    }

    let mut g_norm: f64;
    let mut f_augmented = vec![0.0; m + n];
    let mut j_augmented = vec![0.0; (m + n) * n];
    let max_nfev_val = max_nfev.unwrap_or(n * 100);
    let mut alpha = 0.0;
    let mut termination_status: Option<i32> = None;

    let mut x_new = x.clone();
    let mut f_new = f.clone();
    let mut cost_new = cost;

    loop {
        let (mut v, dv) = cl_scaling_vector(&x, &g, lb, ub);
        let gv: Vec<f64> = g.iter().zip(v.iter()).map(|(&gi, &vi)| gi * vi).collect();
        g_norm = inf_norm(&gv);
        if g_norm < gtol {
            termination_status = Some(1);
        }
        if termination_status.is_some() || nfev == max_nfev_val {
            break;
        }

        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
        }
        let d: Vec<f64> = (0..n).map(|i| v[i].sqrt() * scale[i]).collect();
        let diag_h: Vec<f64> = (0..n).map(|i| g[i] * dv[i] * scale[i]).collect();
        let g_h: Vec<f64> = (0..n).map(|i| d[i] * g[i]).collect();

        f_augmented[..m].copy_from_slice(&f);
        for v_aug in &mut f_augmented[m..] {
            *v_aug = 0.0;
        }

        for row in 0..m {
            for col in 0..n {
                j_augmented[row * n + col] = j_mat[row * n + col] * d[col];
            }
        }
        for row in 0..n {
            for col in 0..n {
                j_augmented[(m + row) * n + col] =
                    if row == col { diag_h[row].sqrt() } else { 0.0 };
            }
        }

        let (u, s, vt) = thin_svd(&j_augmented, m + n, n).map_err(FitError::InvalidInput)?;
        let v_mat = transpose(&vt, n, n);
        let uf = mat_t_vec(&u, m + n, n, &f_augmented);
        let j_h = &j_augmented[..m * n];

        let theta = 0.995_f64.max(1.0 - g_norm);
        let mut actual_reduction = -1.0;

        while actual_reduction <= 0.0 && nfev < max_nfev_val {
            let (p_h, new_alpha) =
                solve_lsq_trust_region(n, m, &uf, &s, &v_mat, delta, Some(alpha), 0.01, 10);
            alpha = new_alpha;
            let p: Vec<f64> = (0..n).map(|i| d[i] * p_h[i]).collect();
            let (step, step_h, predicted_reduction) = select_step(
                &x, j_h, m, n, &diag_h, &g_h, &p, &p_h, &d, delta, lb, ub, theta,
            );
            let x_trial: Vec<f64> = x.iter().zip(step.iter()).map(|(&a, &b)| a + b).collect();
            x_new = make_strictly_feasible(&x_trial, lb, ub, 0.0);
            f_new = fun(&x_new).map_err(FitError::Callback)?;
            nfev += 1;

            let step_h_norm = norm2(&step_h);
            if f_new.iter().any(|val| !val.is_finite()) {
                if step_h_norm == 0.0 || !step_h_norm.is_finite() {
                    break;
                }
                delta = 0.25 * step_h_norm;
                continue;
            }

            cost_new = 0.5 * dot(&f_new, &f_new);
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) = update_tr_radius(
                delta,
                actual_reduction,
                predicted_reduction,
                step_h_norm,
                step_h_norm > 0.95 * delta,
            );

            let step_norm = norm2(&step);
            termination_status = check_termination(
                actual_reduction,
                cost,
                step_norm,
                norm2(&x),
                ratio,
                ftol,
                xtol,
            );
            if termination_status.is_some() {
                break;
            }

            if delta_new == 0.0 || !delta_new.is_finite() || !delta.is_finite() {
                delta = 0.0;
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }

        if actual_reduction > 0.0 {
            x.copy_from_slice(&x_new);
            f = f_new.clone();
            f_true = f.clone();
            cost = cost_new;
            on_accepted(&x);
            j_mat = two_point_jacobian_with_col_eval(&mut fun_col, &x, &f, lb, ub, &mut f_eval_buf)
                .map_err(FitError::Callback)?;
            njev += 1;
            g = mat_t_vec(&j_mat, m, n, &f);
        } else if delta == 0.0 {
            break;
        }
    }

    let status = termination_status.unwrap_or(0);
    let active_mask = find_active_constraints(&x, lb, ub, xtol);
    Ok(LeastSquaresResult {
        x,
        fun: f_true,
        cost,
        jac: j_mat,
        grad: g,
        optimality: g_norm,
        active_mask,
        nfev,
        njev,
        status,
        success: status > 0,
        message: termination_message(status).to_string(),
    })
}

// ---------------------------------------------------------------------------------------
// Polytope projection: Goldfarb-Idnani dual active-set method with an identity Hessian.
// ---------------------------------------------------------------------------------------

/// Reusable scratch buffers for [`project_onto_polytope_with_scratch`].
#[derive(Default)]
struct PolytopeScratch {
    active: Vec<usize>,
    u: Vec<f64>,
    np_vec: Vec<f64>,
    cols: Vec<f64>,
    q_mat: Vec<f64>,
    r_mat: Vec<f64>,
    v_hh: Vec<f64>,
    d: Vec<f64>,
    z: Vec<f64>,
    r: Vec<f64>,
}

/// Euclidean projection of `a` onto `{x : normals * x <= bounds}` (rows of unit length),
/// writing the result into `out` and reusing `scratch` buffers across calls.
#[allow(clippy::too_many_arguments)]
fn project_onto_polytope_with_scratch(
    a: &[f64],
    normals: &[f64],
    bounds: &[f64],
    n: usize,
    count: usize,
    tol: f64,
    out: &mut [f64],
    scratch: &mut PolytopeScratch,
) -> bool {
    out.copy_from_slice(a);
    scratch.active.clear();
    scratch.u.clear();
    scratch.np_vec.resize(n, 0.0);
    scratch.d.resize(n, 0.0);
    scratch.z.resize(n, 0.0);
    let max_outer = 50 * (count + n) + 100;

    for _ in 0..max_outer {
        let mut p: Option<usize> = None;
        let mut min_slack = f64::INFINITY;
        for row in 0..count {
            if scratch.active.contains(&row) {
                continue;
            }
            let slack = bounds[row] - dot(&normals[row * n..(row + 1) * n], out);
            if slack < min_slack {
                min_slack = slack;
                p = Some(row);
            }
        }
        let Some(p) = p else {
            return true;
        };
        if min_slack >= -tol {
            return true;
        }

        for i in 0..n {
            scratch.np_vec[i] = -normals[p * n + i];
        }
        let mut u_p = 0.0_f64;

        let mut inner_ok = false;
        for _ in 0..max_outer {
            let q = scratch.active.len();
            if q > n {
                return false;
            }
            if q > 0 {
                scratch.cols.resize(n * q, 0.0);
                for (k, &row_idx) in scratch.active.iter().enumerate() {
                    for i in 0..n {
                        scratch.cols[i * q + k] = -normals[row_idx * n + i];
                    }
                }
                householder_qr_full_into(
                    &scratch.cols,
                    n,
                    q,
                    &mut scratch.q_mat,
                    &mut scratch.r_mat,
                    &mut scratch.v_hh,
                );
            } else {
                scratch.q_mat.clear();
                scratch.q_mat.resize(n * n, 0.0);
                for i in 0..n {
                    scratch.q_mat[i * n + i] = 1.0;
                }
            }

            // d = Q^T * np_vec
            scratch.d.fill(0.0);
            for (i, &xi) in scratch.np_vec.iter().enumerate().take(n) {
                let row = &scratch.q_mat[i * n..(i + 1) * n];
                for (dj, &rj) in scratch.d.iter_mut().zip(row.iter()).take(n) {
                    *dj += rj * xi;
                }
            }
            // z = Q[:, q:] @ d[q:]
            for i in 0..n {
                let mut sum = 0.0;
                for j in q..n {
                    sum += scratch.q_mat[i * n + j] * scratch.d[j];
                }
                scratch.z[i] = sum;
            }

            if q > 0 {
                let mut min_diag = f64::INFINITY;
                for k in 0..q {
                    let av = scratch.r_mat[k * q + k].abs();
                    if av < min_diag {
                        min_diag = av;
                    }
                }
                if min_diag < 1e-14 {
                    return false;
                }
                scratch.r.resize(q, 0.0);
                solve_upper_triangular_into(&scratch.r_mat, q, q, &scratch.d[..q], &mut scratch.r);
            }

            let s_p = bounds[p] - dot(&normals[p * n..(p + 1) * n], out);
            let mut t1 = f64::INFINITY;
            let mut drop_index: Option<usize> = None;
            for k in 0..q {
                if scratch.r[k] > 0.0 {
                    let t = scratch.u[k] / scratch.r[k];
                    if t < t1 {
                        t1 = t;
                        drop_index = Some(k);
                    }
                }
            }
            let zz = dot(&scratch.z, &scratch.z);
            let t2 = if zz > 1e-18 { -s_p / zz } else { f64::INFINITY };
            let t = t1.min(t2);
            if !t.is_finite() {
                return false;
            }
            if t2.is_finite() {
                for (oi, &zi) in out.iter_mut().zip(scratch.z.iter()).take(n) {
                    *oi += t * zi;
                }
            }
            for k in 0..q {
                scratch.u[k] = (scratch.u[k] - t * scratch.r[k]).max(0.0);
            }
            u_p += t;

            if t2 <= t1 {
                scratch.active.push(p);
                scratch.u.push(u_p);
                inner_ok = true;
                break;
            }
            if let Some(idx) = drop_index {
                scratch.active.remove(idx);
                scratch.u.remove(idx);
            }
        }
        if !inner_ok || !scratch.active.contains(&p) {
            return false;
        }
    }
    false
}

/// Euclidean projection of `a` onto `{x : normals * x <= bounds}` (rows of unit length).
///
/// `normals` is row-major `count x n`. Returns `None` when the polytope is empty
/// or the iteration limit is hit (degenerate cycling).
pub fn project_onto_polytope(
    a: &[f64],
    normals: &[f64],
    bounds: &[f64],
    n: usize,
    count: usize,
    tol: f64,
) -> Option<Vec<f64>> {
    let mut out = vec![0.0_f64; n];
    let mut scratch = PolytopeScratch::default();
    project_onto_polytope_with_scratch(a, normals, bounds, n, count, tol, &mut out, &mut scratch)
        .then_some(out)
}

struct GainLayout {
    lower: Vec<f64>,
    upper: Vec<f64>,
    limit: Vec<f64>,
    n: usize,
    free: Vec<usize>,
    fixed_value: Vec<f64>,
}

impl GainLayout {
    fn new(lower: &[f64], upper: &[f64], adjacent_limit: &[f64]) -> Result<Self, String> {
        let n = lower.len();
        if n == 0 || upper.len() != n || adjacent_limit.len() != n - 1 {
            return Err("gain bounds and adjacent limits have inconsistent lengths".to_string());
        }
        if lower.iter().any(|v| v.is_nan())
            || upper.iter().any(|v| v.is_nan())
            || adjacent_limit.iter().any(|v| !v.is_finite())
        {
            return Err("gain bounds must not contain NaN and limits must be finite".to_string());
        }
        if lower.iter().zip(upper.iter()).any(|(&l, &u)| l > u) {
            return Err("gain lower bound exceeds upper bound".to_string());
        }
        let free: Vec<usize> = (0..n).filter(|&i| upper[i] > lower[i]).collect();
        Ok(Self {
            lower: lower.to_vec(),
            upper: upper.to_vec(),
            limit: adjacent_limit.to_vec(),
            n,
            free,
            fixed_value: lower.to_vec(),
        })
    }

    fn expand(&self, free_values: &[f64]) -> Vec<f64> {
        let mut full = self.fixed_value.clone();
        for (&idx, &val) in self.free.iter().zip(free_values.iter()) {
            full[idx] = val;
        }
        full
    }

    /// Returns `Some((normals_row_major, bounds, count))` or `None` when fixed
    /// neighbours violate their adjacency limit (empty polytope).
    fn rows(&self) -> Option<(Vec<f64>, Vec<f64>, usize)> {
        let nf = self.free.len();
        let mut position = vec![None; self.n];
        for (k, &i) in self.free.iter().enumerate() {
            position[i] = Some(k);
        }
        let mut normals: Vec<f64> = Vec::new();
        let mut bounds: Vec<f64> = Vec::new();
        let mut count = 0usize;

        let mut add = |vec: &[f64], bound: f64| {
            let length = norm2(vec);
            for &vi in vec {
                normals.push(vi / length);
            }
            bounds.push(bound / length);
            count += 1;
        };

        let mut e = vec![0.0; nf];
        for (k, &i) in self.free.iter().enumerate() {
            if self.upper[i].is_finite() {
                e.fill(0.0);
                e[k] = 1.0;
                add(&e, self.upper[i]);
            }
            if self.lower[i].is_finite() {
                e.fill(0.0);
                e[k] = -1.0;
                add(&e, -self.lower[i]);
            }
        }
        for i in 0..(self.n - 1) {
            let limit = self.limit[i];
            let lo = position[i];
            let hi = position[i + 1];
            for sign in [1.0_f64, -1.0_f64] {
                match (lo, hi) {
                    (Some(lo_k), Some(hi_k)) => {
                        e.fill(0.0);
                        e[hi_k] = sign;
                        e[lo_k] = -sign;
                        add(&e, limit);
                    }
                    (Some(lo_k), None) => {
                        e.fill(0.0);
                        e[lo_k] = -sign;
                        add(&e, limit - sign * self.fixed_value[i + 1]);
                    }
                    (None, Some(hi_k)) => {
                        e.fill(0.0);
                        e[hi_k] = sign;
                        add(&e, limit + sign * self.fixed_value[i]);
                    }
                    (None, None) => {
                        if sign * (self.fixed_value[i + 1] - self.fixed_value[i]) > limit {
                            return None;
                        }
                    }
                }
            }
        }
        Some((normals, bounds, count))
    }
}

fn check_gains(g0: &[f64], n: usize) -> Result<(), String> {
    if g0.len() != n {
        return Err("gain vector length does not match the bounds".to_string());
    }
    if g0.iter().any(|v| !v.is_finite()) {
        return Err("gains must be finite".to_string());
    }
    Ok(())
}

/// Exact Euclidean projection of `target` onto box + adjacent-difference polytope.
pub fn project_gains(
    target: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_diff: &[f64],
    tol: f64,
) -> Result<(Vec<f64>, bool), String> {
    let layout = GainLayout::new(lower, upper, max_diff)?;
    check_gains(target, layout.n)?;
    let start: Vec<f64> = layout.free.iter().map(|&i| target[i]).collect();
    let solved = match layout.rows() {
        None => None,
        Some((normals, bounds, count)) => {
            project_onto_polytope(&start, &normals, &bounds, layout.free.len(), count, tol)
        }
    };
    Ok(match solved {
        None => (layout.expand(&start), false),
        Some(sol) => (layout.expand(&sol), true),
    })
}

#[allow(clippy::too_many_arguments)]
fn refine_jacobian_with_col_eval<E, J>(
    fun_col: &mut J,
    x: &[f64],
    layout: &GainLayout,
    r0: &[f64],
    step: f64,
    jac: &mut [f64],
    probe: &mut [f64],
    buf_a: &mut [f64],
    buf_b: &mut [f64],
) -> Result<(), FitError<E>>
where
    J: FnMut(usize, &[f64], &mut [f64]) -> Result<(), E>,
{
    let m = r0.len();
    let nf = layout.free.len();
    jac.fill(0.0);
    probe.copy_from_slice(x);

    for (col, &i) in layout.free.iter().enumerate() {
        let lower_room = x[i] - layout.lower[i];
        let upper_room = layout.upper[i] - x[i];
        let h = step * 1.0_f64.max(x[i].abs());

        let mut eval_into = |value: f64, out: &mut [f64]| -> Result<(), FitError<E>> {
            probe[i] = value;
            let res = fun_col(i, probe, out);
            probe[i] = x[i];
            res.map_err(FitError::Callback)
        };

        if lower_room >= h && upper_room >= h {
            eval_into(x[i] + h, buf_a)?;
            eval_into(x[i] - h, buf_b)?;
            let inv = 1.0 / (2.0 * h);
            for row in 0..m {
                jac[row * nf + col] = (buf_a[row] - buf_b[row]) * inv;
            }
        } else {
            let direction = if upper_room >= lower_room { 1.0 } else { -1.0 };
            let h_side = h.min(0.5 * lower_room.max(upper_room));
            if h_side <= 0.0 || h_side.is_nan() {
                continue;
            }
            eval_into(x[i] + direction * h_side, buf_a)?;
            eval_into(x[i] + direction * 2.0 * h_side, buf_b)?;
            let scale = direction / (2.0 * h_side);
            for row in 0..m {
                jac[row * nf + col] = (-3.0 * r0[row] + 4.0 * buf_a[row] - buf_b[row]) * scale;
            }
        }
    }
    Ok(())
}

/// Constrained Gauss-Newton / SQP refinement inside the gain polytope.
///
/// Returns `(x, success)`. See [`refine_gains_detailed`] for iteration count,
/// cost, and optional per-step callback.
#[allow(clippy::too_many_arguments)]
pub fn refine_gains<E, F>(
    residuals: F,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_diff: &[f64],
    ftol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, bool), FitError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
{
    let x_tol = ftol.clamp(1e-12, 1e-8);
    let (x, success, _iters, _cost) = refine_gains_detailed(
        residuals,
        x0,
        lower,
        upper,
        max_diff,
        x_tol,
        max_iter,
        1e-5,
        |_| Ok(()),
    )?;
    Ok((x, success))
}

/// Detailed constrained Gauss-Newton / SQP refinement returning `(x, success, iterations, cost)`.
#[allow(clippy::too_many_arguments)]
pub fn refine_gains_detailed<E, F, C>(
    mut residuals: F,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_diff: &[f64],
    x_tol: f64,
    max_iter: usize,
    fd_step: f64,
    on_step: C,
) -> Result<(Vec<f64>, bool, usize, f64), FitError<E>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    C: FnMut(&[f64]) -> Result<(), E>,
{
    let res_ref = std::cell::RefCell::new(&mut residuals);
    refine_gains_detailed_with_col_eval(
        |x| (res_ref.borrow_mut())(x),
        |_| {},
        |_col, x, out| {
            let vals = (res_ref.borrow_mut())(x)?;
            if vals.len() != out.len() {
                return Err(None);
            }
            out.copy_from_slice(&vals);
            Ok(())
        },
        x0,
        lower,
        upper,
        max_diff,
        x_tol,
        max_iter,
        fd_step,
        on_step,
    )
    .map_err(|err| match err {
        FitError::InvalidInput(msg) => FitError::InvalidInput(msg),
        FitError::Callback(Some(e)) => FitError::Callback(e),
        FitError::Callback(None) => {
            FitError::InvalidInput("residual length changed between calls".to_string())
        }
    })
}

/// Detailed constrained Gauss-Newton / SQP refinement with hoisted scratch
/// buffers and single-coordinate incremental Jacobian evaluation.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn refine_gains_detailed_with_col_eval<E, F, S, J, C>(
    mut residuals: F,
    mut on_accepted: S,
    mut fun_col: J,
    x0: &[f64],
    lower: &[f64],
    upper: &[f64],
    max_diff: &[f64],
    x_tol: f64,
    max_iter: usize,
    fd_step: f64,
    mut on_step: C,
) -> Result<(Vec<f64>, bool, usize, f64), FitError<Option<E>>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, E>,
    S: FnMut(&[f64]),
    J: FnMut(usize, &[f64], &mut [f64]) -> Result<(), Option<E>>,
    C: FnMut(&[f64]) -> Result<(), E>,
{
    let layout = GainLayout::new(lower, upper, max_diff).map_err(FitError::InvalidInput)?;
    check_gains(x0, layout.n).map_err(FitError::InvalidInput)?;
    let nf = layout.free.len();

    let Some((normals, row_bounds, count)) = layout.rows() else {
        return Ok((x0.to_vec(), false, 0, f64::NAN));
    };
    let start: Vec<f64> = layout.free.iter().map(|&i| x0[i]).collect();
    let mut free_x = vec![0.0_f64; nf];
    let mut poly_scratch = PolytopeScratch::default();
    if !project_onto_polytope_with_scratch(
        &start,
        &normals,
        &row_bounds,
        nf,
        count,
        FEASIBILITY_TOLERANCE,
        &mut free_x,
        &mut poly_scratch,
    ) {
        return Ok((x0.to_vec(), false, 0, f64::NAN));
    }

    let mut x = layout.expand(&free_x);
    let mut r = residuals(&x).map_err(|e| FitError::Callback(Some(e)))?;
    let mut cost = dot(&r, &r);
    if !cost.is_finite() {
        return Err(FitError::InvalidInput(
            "objective is not finite at the starting point".to_string(),
        ));
    }
    if nf == 0 {
        return Ok((x, true, 0, cost));
    }

    let m = r.len();
    let mut jac = vec![0.0_f64; m * nf];
    let mut probe = vec![0.0_f64; layout.n];
    let mut buf_a = vec![0.0_f64; m];
    let mut buf_b = vec![0.0_f64; m];
    let mut gradient = vec![0.0_f64; nf];
    let mut neg_grad = vec![0.0_f64; nf];
    let mut hessian = vec![0.0_f64; nf * nf];
    let mut h_reg = vec![0.0_f64; nf * nf];
    let mut chol = vec![0.0_f64; nf * nf];
    let mut a_buf = vec![0.0_f64; nf];
    let mut col_buf = vec![0.0_f64; nf];
    let mut trow = vec![0.0_f64; nf];
    let mut slacks = vec![0.0_f64; count];
    let mut y_normals = Vec::with_capacity(count * nf);
    let mut y_bounds = Vec::with_capacity(count);
    let mut y_out = vec![0.0_f64; nf];
    let mut d_step = vec![0.0_f64; nf];
    let mut trial = vec![0.0_f64; nf];

    let ridge_scale = 1e-12_f64;
    for iteration in 1..=max_iter {
        on_accepted(&x);
        refine_jacobian_with_col_eval(
            &mut fun_col,
            &x,
            &layout,
            &r,
            fd_step,
            &mut jac,
            &mut probe,
            &mut buf_a,
            &mut buf_b,
        )?;
        gradient.fill(0.0);
        for (row, &ri) in r.iter().enumerate().take(m) {
            let jac_row = &jac[row * nf..(row + 1) * nf];
            for (gj, &jij) in gradient.iter_mut().zip(jac_row.iter()) {
                *gj += jij * ri;
            }
        }
        for i in 0..nf {
            neg_grad[i] = -gradient[i];
        }

        hessian.fill(0.0);
        for i in 0..nf {
            for j in i..nf {
                let mut sum = 0.0;
                for row in 0..m {
                    sum += jac[row * nf + i] * jac[row * nf + j];
                }
                hessian[i * nf + j] = sum;
                hessian[j * nf + i] = sum;
            }
        }
        let trace: f64 = (0..nf).map(|i| hessian[i * nf + i]).sum();
        let trace_scale = (trace / nf as f64).max(1.0);
        for row in 0..count {
            slacks[row] = row_bounds[row] - dot(&normals[row * nf..(row + 1) * nf], &free_x);
        }

        let mut ridge = ridge_scale * trace_scale;
        let mut accepted: Option<(Vec<f64>, Vec<f64>, f64, f64)> = None;

        for _attempt in 0..30 {
            h_reg.copy_from_slice(&hessian);
            for i in 0..nf {
                h_reg[i * nf + i] += ridge;
            }
            if !cholesky_into(&h_reg, nf, &mut chol) {
                ridge = (ridge * 10.0).max(1e-10 * trace_scale);
                continue;
            }

            solve_lower_triangular_into(&chol, nf, &neg_grad, &mut a_buf);

            y_normals.clear();
            y_bounds.clear();
            let mut y_count = 0usize;
            for row in 0..count {
                col_buf.copy_from_slice(&normals[row * nf..(row + 1) * nf]);
                solve_lower_triangular_into(&chol, nf, &col_buf, &mut trow);
                let length = norm2(&trow);
                if length > 0.0 {
                    let inv = 1.0 / length;
                    for &tv in &trow {
                        y_normals.push(tv * inv);
                    }
                    y_bounds.push(slacks[row].max(0.0) * inv);
                    y_count += 1;
                }
            }

            if !project_onto_polytope_with_scratch(
                &a_buf,
                &y_normals,
                &y_bounds,
                nf,
                y_count,
                FEASIBILITY_TOLERANCE,
                &mut y_out,
                &mut poly_scratch,
            ) {
                return Ok((x, false, iteration, cost));
            }
            solve_lower_transpose_into(&chol, nf, &y_out, &mut d_step);
            let step_inf = inf_norm(&d_step);
            if step_inf < x_tol {
                return Ok((x, true, iteration, cost));
            }

            let mut t = 1.0_f64;
            while t >= 1e-10 {
                for k in 0..nf {
                    let idx = layout.free[k];
                    trial[k] =
                        (free_x[k] + t * d_step[k]).clamp(layout.lower[idx], layout.upper[idx]);
                }
                let trial_full = layout.expand(&trial);
                let trial_r = residuals(&trial_full).map_err(|e| FitError::Callback(Some(e)))?;
                let trial_cost = dot(&trial_r, &trial_r);
                if trial_cost.is_finite() && trial_cost < cost {
                    accepted = Some((trial.clone(), trial_r, trial_cost, t * step_inf));
                    break;
                }
                t *= 0.5;
            }
            if accepted.is_some() {
                break;
            }
            ridge = (ridge * 10.0).max(1e-8 * trace_scale);
        }

        let Some((new_free_x, new_r, new_cost, moved)) = accepted else {
            return Ok((x, false, iteration, cost));
        };
        free_x = new_free_x;
        r = new_r;
        cost = new_cost;
        x = layout.expand(&free_x);
        on_step(&x).map_err(|e| FitError::Callback(Some(e)))?;
        if moved < x_tol {
            return Ok((x, true, iteration, cost));
        }
    }

    Ok((x, false, max_iter, cost))
}

// ---------------------------------------------------------------------------------------
// PyO3 bindings (all under crate::catch_panic).
// ---------------------------------------------------------------------------------------

fn read_f64_vec(value: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.len() > 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must have at most 1 dimension."
        )));
    }
    Ok(values)
}

fn read_bound_vec(value: &Bound<'_, PyAny>, target_len: usize) -> PyResult<Vec<f64>> {
    let (shape, values) = py_buffer::flattened_f64(value)?;
    if shape.is_empty() {
        let scalar = values.into_iter().next().unwrap_or(0.0);
        return Ok(vec![scalar; target_len]);
    }
    if shape.len() > 1 {
        return Err(PyValueError::new_err(
            "Inconsistent shapes between bounds and `x0`.",
        ));
    }
    Ok(values)
}

fn call_py_residual<'py>(
    py: Python<'py>,
    fun: &Bound<'py, PyAny>,
    x: &[f64],
) -> Result<Vec<f64>, PyErr> {
    let x_arr = py_buffer::to_py_f64_array(py, x)?;
    let out = fun.call1((x_arr,))?;
    let (shape, values) = py_buffer::flattened_f64(&out)?;
    if shape.len() > 1 {
        return Err(PyValueError::new_err(format!(
            "`fun` must return at most 1-d array_like. f0.shape: {shape:?}"
        )));
    }
    Ok(values)
}

#[pyfunction]
#[pyo3(signature = (
    fun,
    x0,
    bounds,
    *,
    ftol = 1e-8,
    xtol = 1e-8,
    gtol = 1e-8,
    max_nfev = None,
    x_scale = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eq_fit_bounded_least_squares<'py>(
    py: Python<'py>,
    fun: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    ftol: f64,
    xtol: f64,
    gtol: f64,
    max_nfev: Option<isize>,
    x_scale: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let cap = match max_nfev {
            None => None,
            Some(v) if v <= 0 => {
                return Err(PyValueError::new_err(
                    "`max_nfev` must be None or positive integer.",
                ));
            }
            Some(v) => Some(v as usize),
        };
        let x0_vec = read_f64_vec(x0, "`x0`")?;
        let n = x0_vec.len();
        let bounds_items: Vec<Bound<'py, PyAny>> = bounds.try_iter()?.collect::<PyResult<_>>()?;
        if bounds_items.len() != 2 {
            return Err(PyValueError::new_err("`bounds` must contain 2 elements."));
        }
        let lb_vec = read_bound_vec(&bounds_items[0], n)?;
        let ub_vec = read_bound_vec(&bounds_items[1], n)?;

        let scale_vec = match x_scale {
            None => None,
            Some(val) if val.is_none() => None,
            Some(val) => {
                let (shape, values) = py_buffer::flattened_f64(val).map_err(|_| {
                    PyValueError::new_err("`x_scale` must be array_like with positive numbers.")
                })?;
                if shape.is_empty() {
                    let s = values.into_iter().next().unwrap_or(0.0);
                    Some(vec![s; n])
                } else if shape.len() == 1 {
                    Some(values)
                } else {
                    return Err(PyValueError::new_err(
                        "Inconsistent shapes between `x_scale` and `x0`.",
                    ));
                }
            }
        };

        let result = bounded_least_squares_scaled(
            |x| call_py_residual(py, fun, x),
            &x0_vec,
            &lb_vec,
            &ub_vec,
            ftol,
            xtol,
            gtol,
            cap,
            scale_vec.as_deref(),
        )
        .map_err(FitError::into_py_err)?;

        let m = result.fun.len();
        let jac_obj = if m == 0 {
            py_buffer::to_py_f64_matrix(py, 0, n, &[])?
        } else {
            py_buffer::to_py_f64_matrix(py, m, n, &result.jac)?
        };
        let out = PyDict::new(py);
        out.set_item("x", py_buffer::to_py_f64_array(py, &result.x)?)?;
        out.set_item("fun", py_buffer::to_py_f64_array(py, &result.fun)?)?;
        out.set_item("cost", result.cost)?;
        out.set_item("jac", jac_obj)?;
        out.set_item("grad", py_buffer::to_py_f64_array(py, &result.grad)?)?;
        out.set_item("optimality", result.optimality)?;
        out.set_item(
            "active_mask",
            py_buffer::to_py_i64_array(py, &result.active_mask)?,
        )?;
        out.set_item("nfev", result.nfev)?;
        out.set_item("njev", result.njev)?;
        out.set_item("status", result.status)?;
        out.set_item("success", result.success)?;
        out.set_item("message", result.message)?;
        Ok(out)
    })
}

#[pyfunction]
#[pyo3(signature = (target, lower, upper, max_diff, *, tol = 1e-9))]
pub(crate) fn eq_fit_project_gains<'py>(
    py: Python<'py>,
    target: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    max_diff: &Bound<'py, PyAny>,
    tol: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let target_v = read_f64_vec(target, "gains")?;
        let lower_v = read_f64_vec(lower, "lower")?;
        let upper_v = read_f64_vec(upper, "upper")?;
        let diff_v = read_f64_vec(max_diff, "max_diff")?;
        let (x, success) = project_gains(&target_v, &lower_v, &upper_v, &diff_v, tol)
            .map_err(PyValueError::new_err)?;
        let tup = PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &x)?,
                success.into_pyobject(py)?.to_owned().into_any(),
            ],
        )?;
        Ok(tup)
    })
}

#[pyfunction]
#[pyo3(signature = (a, normals, bounds, *, tol = 1e-12))]
pub(crate) fn eq_fit_project_onto_polytope<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    normals: &Bound<'py, PyAny>,
    bounds: &Bound<'py, PyAny>,
    tol: f64,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    catch_panic(|| {
        let a_v = read_f64_vec(a, "a")?;
        let bounds_v = read_f64_vec(bounds, "bounds")?;
        let n = a_v.len();
        let count = bounds_v.len();
        let (n_shape, normals_v) = py_buffer::flattened_f64(normals)?;
        if n_shape != [count, n] {
            return Err(PyValueError::new_err(
                "normals must have shape (len(bounds), len(a))",
            ));
        }
        project_onto_polytope(&a_v, &normals_v, &bounds_v, n, count, tol)
            .map(|x| py_buffer::to_py_f64_array(py, &x))
            .transpose()
    })
}

#[pyfunction]
#[pyo3(signature = (residuals, x0, lower, upper, max_diff, *, ftol = 1e-7, max_iter = 100))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eq_fit_refine_gains<'py>(
    py: Python<'py>,
    residuals: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    max_diff: &Bound<'py, PyAny>,
    ftol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyTuple>> {
    catch_panic(|| {
        let x0_v = read_f64_vec(x0, "x0")?;
        let lower_v = read_f64_vec(lower, "lower")?;
        let upper_v = read_f64_vec(upper, "upper")?;
        let diff_v = read_f64_vec(max_diff, "max_diff")?;
        let (x, success) = refine_gains(
            |g| call_py_residual(py, residuals, g),
            &x0_v,
            &lower_v,
            &upper_v,
            &diff_v,
            ftol,
            max_iter,
        )
        .map_err(FitError::into_py_err)?;
        let tup = PyTuple::new(
            py,
            [
                py_buffer::to_py_f64_array(py, &x)?,
                success.into_pyobject(py)?.to_owned().into_any(),
            ],
        )?;
        Ok(tup)
    })
}

#[pyfunction]
#[pyo3(signature = (
    residuals,
    x0,
    lower,
    upper,
    max_diff,
    *,
    x_tol = 1e-8,
    max_iter = 120,
    fd_step = 1e-5,
    callback = None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eq_fit_refine_gains_detailed<'py>(
    py: Python<'py>,
    residuals: &Bound<'py, PyAny>,
    x0: &Bound<'py, PyAny>,
    lower: &Bound<'py, PyAny>,
    upper: &Bound<'py, PyAny>,
    max_diff: &Bound<'py, PyAny>,
    x_tol: f64,
    max_iter: usize,
    fd_step: f64,
    callback: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    catch_panic(|| {
        let x0_v = read_f64_vec(x0, "x0")?;
        let lower_v = read_f64_vec(lower, "lower")?;
        let upper_v = read_f64_vec(upper, "upper")?;
        let diff_v = read_f64_vec(max_diff, "max_diff")?;
        let (x, success, iterations, cost) = refine_gains_detailed(
            |g| call_py_residual(py, residuals, g),
            &x0_v,
            &lower_v,
            &upper_v,
            &diff_v,
            x_tol,
            max_iter,
            fd_step,
            |g| {
                if let Some(cb) = callback {
                    if !cb.is_none() {
                        cb.call1((py_buffer::to_py_f64_array(py, g)?,))?;
                    }
                }
                Ok(())
            },
        )
        .map_err(FitError::into_py_err)?;
        let out = PyDict::new(py);
        out.set_item("x", py_buffer::to_py_f64_array(py, &x)?)?;
        out.set_item("success", success)?;
        out.set_item("iterations", iterations)?;
        out.set_item("cost", cost)?;
        Ok(out)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(eq_fit_bounded_least_squares, m)?)?;
    m.add_function(wrap_pyfunction!(eq_fit_project_gains, m)?)?;
    m.add_function(wrap_pyfunction!(eq_fit_project_onto_polytope, m)?)?;
    m.add_function(wrap_pyfunction!(eq_fit_refine_gains, m)?)?;
    m.add_function(wrap_pyfunction!(eq_fit_refine_gains_detailed, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_svd_accurate(a: &[f64], m: usize, n: usize, tol: f64) {
        let (u, s, vt) = thin_svd(a, m, n).expect("SVD succeeds");
        let k = m.min(n);
        assert_eq!(u.len(), m * k);
        assert_eq!(s.len(), k);
        assert_eq!(vt.len(), k * n);

        // Singular values non-negative and descending.
        for i in 0..k {
            assert!(s[i] >= 0.0 && s[i].is_finite());
            if i + 1 < k {
                assert!(s[i] >= s[i + 1], "singular values not sorted: {s:?}");
            }
        }

        // Reconstruction: U * diag(s) * Vt == A.
        let mut max_err = 0.0_f64;
        for i in 0..m {
            for j in 0..n {
                let mut recon = 0.0;
                for p in 0..k {
                    recon += u[i * k + p] * s[p] * vt[p * n + j];
                }
                max_err = max_err.max((recon - a[i * n + j]).abs());
            }
        }
        assert!(max_err < tol, "reconstruction max_err = {max_err}");

        // U^T * U == I_k.
        let mut max_u_err = 0.0_f64;
        for i in 0..k {
            for j in 0..k {
                let mut d = 0.0;
                for r in 0..m {
                    d += u[r * k + i] * u[r * k + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                max_u_err = max_u_err.max((d - target).abs());
            }
        }
        assert!(max_u_err < tol, "U orthogonality max_err = {max_u_err}");

        // Vt * Vt^T == I_k.
        let mut max_v_err = 0.0_f64;
        for i in 0..k {
            for j in 0..k {
                let mut d = 0.0;
                for c in 0..n {
                    d += vt[i * n + c] * vt[j * n + c];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                max_v_err = max_v_err.max((d - target).abs());
            }
        }
        assert!(max_v_err < tol, "Vt orthogonality max_err = {max_v_err}");
    }

    #[test]
    fn thin_svd_handles_all_shapes_and_degeneracies() {
        // 1x1 positive, negative, zero.
        assert_svd_accurate(&[5.0], 1, 1, 1e-14);
        assert_svd_accurate(&[-3.5], 1, 1, 1e-14);
        assert_svd_accurate(&[0.0], 1, 1, 1e-14);

        // Tall (5x3).
        let tall = vec![
            1.0, 2.0, 3.0, //
            4.0, 5.0, 6.0, //
            7.0, 8.0, 10.0, //
            -1.0, 3.0, 2.0, //
            0.5, -2.5, 4.0, //
        ];
        assert_svd_accurate(&tall, 5, 3, 1e-13);

        // Square (3x3).
        let square = vec![3.0, 1.0, -2.0, 0.5, 4.0, 1.5, -1.0, 2.0, 5.0];
        assert_svd_accurate(&square, 3, 3, 1e-13);

        // Wide (3x5).
        let wide = transpose(&tall, 5, 3);
        assert_svd_accurate(&wide, 3, 5, 1e-13);

        // Rank-deficient (4x3 with col2 = col0 + 2*col1).
        let rank_def = vec![
            1.0, 2.0, 5.0, //
            2.0, -1.0, 0.0, //
            3.0, 1.0, 5.0, //
            -1.0, 4.0, 7.0, //
        ];
        assert_svd_accurate(&rank_def, 4, 3, 1e-13);
        let (_, s_rd, _) = thin_svd(&rank_def, 4, 3).unwrap();
        assert!(
            s_rd[2] < 1e-13,
            "expected zero singular value, got {s_rd:?}"
        );

        // All zero matrix.
        assert_svd_accurate(&[0.0; 12], 4, 3, 1e-14);

        // Ill-conditioned diagonal + rotation.
        let ill = vec![
            1.0, 0.0, 0.0, //
            0.0, 1e-5, 0.0, //
            0.0, 0.0, 1e-9, //
            1.0, 1e-5, 1e-9, //
        ];
        assert_svd_accurate(&ill, 4, 3, 1e-13);

        // Rejects non-finite input.
        assert!(thin_svd(&[1.0, f64::NAN], 2, 1)
            .unwrap_err()
            .contains("infs or NaNs"));
        assert!(thin_svd(&[1.0, f64::INFINITY], 2, 1)
            .unwrap_err()
            .contains("infs or NaNs"));
    }

    #[test]
    fn bounded_least_squares_solves_rosenbrock_and_active_bounds() {
        let rosen = |x: &[f64]| -> Result<Vec<f64>, ()> {
            Ok(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])
        };
        let res = bounded_least_squares(
            rosen,
            &[-1.2, 1.0],
            &[-2.0, -2.0],
            &[2.0, 2.0],
            1e-8,
            1e-8,
            1e-8,
            Some(120),
        )
        .expect("solve ok");
        assert!(res.success, "status={} msg={}", res.status, res.message);
        assert!((res.x[0] - 1.0).abs() < 1e-6);
        assert!((res.x[1] - 1.0).abs() < 1e-6);
        assert!(res.cost < 1e-10);

        // Active upper bound x[0] <= 0.5.
        let active = bounded_least_squares(
            rosen,
            &[-1.2, 1.0],
            &[-2.0, -2.0],
            &[0.5, 2.0],
            1e-6,
            1e-6,
            1e-6,
            Some(120),
        )
        .expect("solve ok");
        assert!(active.success);
        assert!((active.x[0] - 0.5).abs() < 1e-5);
        assert!((active.x[1] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn bounded_least_squares_propagates_cancellation() {
        let mut calls = 0usize;
        let fun = |x: &[f64]| -> Result<Vec<f64>, &'static str> {
            calls += 1;
            if calls == 5 {
                return Err("cancelled");
            }
            Ok(vec![10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]])
        };
        let err = bounded_least_squares(
            fun,
            &[-1.2, 1.0],
            &[-2.0, -2.0],
            &[2.0, 2.0],
            1e-8,
            1e-8,
            1e-8,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, FitError::Callback("cancelled")));
        assert_eq!(calls, 5);
    }

    #[test]
    fn project_gains_enforces_box_and_adjacent_constraints() {
        let target = [5.0, -5.0, 3.0, -4.0];
        let lower = [-12.0; 4];
        let upper = [12.0; 4];
        let max_diff = [2.0; 3];
        let (x, ok) = project_gains(&target, &lower, &upper, &max_diff, 1e-12).unwrap();
        assert!(ok);
        for i in 0..4 {
            assert!(x[i] >= lower[i] - 1e-11 && x[i] <= upper[i] + 1e-11);
        }
        for i in 0..3 {
            assert!((x[i + 1] - x[i]).abs() <= max_diff[i] + 1e-11);
        }
        // Idempotent projection.
        let (x2, ok2) = project_gains(&x, &lower, &upper, &max_diff, 1e-12).unwrap();
        assert!(ok2);
        for i in 0..4 {
            assert!((x2[i] - x[i]).abs() < 1e-12);
        }

        // KKT check against any feasible point (0, 0, 0, 0).
        let dot_val: f64 = (0..4).map(|i| (target[i] - x[i]) * (0.0 - x[i])).sum();
        assert!(dot_val <= 1e-9);

        // Infeasible fixed neighbours.
        let (_, ok_empty) =
            project_gains(&[1.0, 2.0], &[1.0, 5.0], &[1.0, 5.0], &[1.0], 1e-12).unwrap();
        assert!(!ok_empty);
    }

    #[test]
    fn refine_gains_solves_constrained_nonlinear_problem() {
        let target = [6.0, -5.0, 7.0, 0.5];
        let cubic = 0.02;
        let residual = |g: &[f64]| -> Result<Vec<f64>, ()> {
            Ok((0..4)
                .map(|i| (g[i] - target[i]) + cubic * g[i] * g[i] * g[i])
                .collect())
        };
        let lower = [-8.0; 4];
        let upper = [8.0; 4];
        let max_diff = [2.0; 3];
        let (x, ok) =
            refine_gains(residual, &[0.0; 4], &lower, &upper, &max_diff, 1e-7, 120).unwrap();
        assert!(ok);
        for i in 0..3 {
            assert!((x[i + 1] - x[i]).abs() <= max_diff[i] + 1e-10);
        }

        // Linear residual equals projection.
        let lin_res =
            |g: &[f64]| -> Result<Vec<f64>, ()> { Ok((0..4).map(|i| g[i] - target[i]).collect()) };
        let (proj, _) = project_gains(&target, &lower, &upper, &max_diff, 1e-12).unwrap();
        let (ref_x, ref_ok) =
            refine_gains(lin_res, &[0.0; 4], &lower, &upper, &max_diff, 1e-7, 120).unwrap();
        assert!(ref_ok);
        for i in 0..4 {
            assert!((ref_x[i] - proj[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn trf_guards_handle_tangent_overshoot_and_zero_gradient() {
        // Tiny positive rounding overshoot (<= 1e-12 * delta^2) clamps to 0.0.
        let delta = 2.0;
        let x_tiny = [delta * (1.0 + 1e-13), 0.0];
        let s = [1.0, 0.0];
        let (t1, t2) = intersect_trust_region(&x_tiny, &s, delta).expect("tiny overshoot clamped");
        assert!(t1.is_finite() && t2.is_finite());

        // Exact tangent step (b == 0, c == 0) returns (0.0, 0.0) without NaN.
        let x_tan = [delta, 0.0];
        let s_tan = [0.0, 1.0];
        assert_eq!(
            intersect_trust_region(&x_tan, &s_tan, delta).unwrap(),
            (0.0, 0.0)
        );

        // Zero suf returns zero step and zero alpha.
        let (p, alpha) = solve_lsq_trust_region(
            2,
            2,
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 0.0, 0.0, 1.0],
            delta,
            None,
            0.01,
            10,
        );
        assert_eq!(p, vec![0.0, 0.0]);
        assert_eq!(alpha, 0.0);
    }
}
