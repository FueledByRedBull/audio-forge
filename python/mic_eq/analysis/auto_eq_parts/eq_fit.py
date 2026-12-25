"""Thin Python wrapper over the native Rust Auto-EQ solvers in ``mic_eq_core``.

All numerical work (bounded TRF least squares with pure-Rust thin SVD,
Goldfarb-Idnani dual active-set polytope projection, and constrained
Gauss-Newton / SQP gain refinement) runs inside ``mic_eq_core``. Exceptions
raised by Python callbacks (for example ``AnalysisCancelled``) propagate
unchanged.
"""

from __future__ import annotations

from array import array
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...array_utils import FloatBuffer, as_f64_array, as_i64_array
from ...mic_eq_core import (
    eq_fit_bounded_least_squares as _native_bounded_least_squares,
    eq_fit_project_gains as _native_project_gains,
    eq_fit_project_onto_polytope as _native_project_onto_polytope,
    eq_fit_refine_gains_detailed as _native_refine_gains_detailed,
)

_FEASIBILITY_TOLERANCE = 1e-12


def _as_f64_matrix(data: Any) -> list[array]:
    return [as_f64_array(row) for row in data]


@dataclass
class LeastSquaresResult:
    """Result returned by :func:`bounded_least_squares` (Rust TRF solver)."""

    x: FloatBuffer
    cost: float
    fun: FloatBuffer
    jac: list[FloatBuffer]
    grad: FloatBuffer
    optimality: float
    active_mask: FloatBuffer
    nfev: int
    njev: int
    status: int
    message: str
    success: bool


def bounded_least_squares(
    fun: Callable[..., Any],
    x0: Any,
    bounds: tuple[Any, Any],
    *,
    args: tuple = (),
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    max_nfev: int | None = None,
    x_scale: Any = None,
) -> LeastSquaresResult:
    """Bounded Trust Region Reflective least-squares solver backed by Rust."""
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("`bounds` must contain 2 elements.")

    ftol_v, xtol_v, gtol_v = (0.0 if tol is None else float(tol) for tol in (ftol, xtol, gtol))

    def residuals(x: Any) -> Any:
        return fun(as_f64_array(x, copy=True), *args)

    raw = _native_bounded_least_squares(
        residuals,
        x0,
        bounds,
        ftol=ftol_v,
        xtol=xtol_v,
        gtol=gtol_v,
        max_nfev=max_nfev,
        x_scale=x_scale,
    )
    return LeastSquaresResult(
        x=as_f64_array(raw["x"]),
        cost=float(raw["cost"]),
        fun=as_f64_array(raw["fun"]),
        jac=_as_f64_matrix(raw["jac"]),
        grad=as_f64_array(raw["grad"]),
        optimality=float(raw["optimality"]),
        active_mask=as_i64_array(raw["active_mask"]),
        nfev=int(raw["nfev"]),
        njev=int(raw["njev"]),
        status=int(raw["status"]),
        message=str(raw["message"]),
        success=bool(raw["success"]),
    )


def _project_onto_polytope(
    a: Any,
    normals: Any,
    bounds: Any,
) -> FloatBuffer | None:
    """Euclidean projection of ``a`` onto ``{x : normals @ x <= bounds}``."""
    result = _native_project_onto_polytope(a, normals, bounds, tol=_FEASIBILITY_TOLERANCE)
    if result is None:
        return None
    return as_f64_array(result)


@dataclass
class GainSolve:
    """Outcome of :func:`project_gains` / :func:`refine_gains`."""

    x: FloatBuffer
    #: True when the solver converged to the constrained optimum within its limits.
    success: bool
    iterations: int = 0
    #: Sum of squared residuals at ``x`` (refinement only; NaN for the projection).
    cost: float = float("nan")
    message: str = field(default="")


def project_gains(
    g0: Any,
    lower: Any,
    upper: Any,
    adjacent_limit: Any,
    callback: Callable[[FloatBuffer], Any] | None = None,
) -> GainSolve:
    """Exact projection of ``g0`` onto the gain polytope: ``argmin ||g - g0||^2``."""
    lower_arr = as_f64_array(lower)
    upper_arr = as_f64_array(upper)
    x_raw, success = _native_project_gains(
        g0,
        lower_arr,
        upper_arr,
        adjacent_limit,
        tol=_FEASIBILITY_TOLERANCE,
    )
    x = as_f64_array(x_raw)
    if any(u > lo for u, lo in zip(upper_arr, lower_arr, strict=True)) and callback is not None:
        callback(array("d", x))
    return GainSolve(x=x, success=bool(success), iterations=1)


def refine_gains(
    residual: Callable[[FloatBuffer], Any],
    g0: Any,
    lower: Any,
    upper: Any,
    adjacent_limit: Any,
    callback: Callable[[FloatBuffer], Any] | None = None,
    *,
    max_iter: int = 120,
    x_tol: float = 1e-8,
    fd_step: float = 1e-5,
) -> GainSolve:
    """Minimise ``||residual(g)||^2`` over the gain polytope, starting from ``g0``."""
    raw = _native_refine_gains_detailed(
        residual,
        g0,
        lower,
        upper,
        adjacent_limit,
        x_tol=float(x_tol),
        max_iter=int(max_iter),
        fd_step=float(fd_step),
        callback=callback,
    )
    return GainSolve(
        x=as_f64_array(raw["x"]),
        success=bool(raw["success"]),
        iterations=int(raw["iterations"]),
        cost=float(raw["cost"]),
    )
