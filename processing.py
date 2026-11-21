from __future__ import annotations

import ast
from numbers import Integral

import numpy as np
import rampy as rp
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import expit

from models import BaselineResult, BaselineSettings


def parse_roi_text(text: str) -> list[tuple[float, float]]:
    if not text.strip():
        return []

    value = ast.literal_eval(text)
    roi: list[tuple[float, float]] = []
    for start, end in value:
        left = float(start)
        right = float(end)
        if left > right:
            left, right = right, left
        roi.append((left, right))
    return roi


def crop_range(x: np.ndarray, y: np.ndarray, x_min: float, x_max: float) -> tuple[np.ndarray, np.ndarray]:
    left = min(float(x_min), float(x_max))
    right = max(float(x_min), float(x_max))
    mask = (x >= left) & (x <= right)
    return x[mask], y[mask]


def apply_baseline(x: np.ndarray, y: np.ndarray, settings: BaselineSettings) -> BaselineResult:
    method = "unispline" if settings.method == "spline" else settings.method
    if method in {"als", "arPLS"} and not (np.isfinite(settings.lam) and settings.lam > 0):
        raise ValueError("Baseline lambda must be finite and greater than zero.")
    if method == "arPLS":
        if not 0 < settings.ratio < 1:
            raise ValueError("arPLS convergence ratio must be strictly between zero and one.")
        if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("x and y must be numpy arrays.")
        if x.shape != y.shape or (x.ndim != 1 and not (x.ndim == 2 and x.shape[1] == 1)):
            raise ValueError("x and y must be vectors of the same shape.")
        if not np.all(np.isfinite(x)):
            raise ValueError("arPLS requires finite X values.")
        signal = y.ravel()
        baseline = _arpls_baseline(signal, settings.lam, settings.ratio)
        return BaselineResult(x=x, raw_y=y, baseline=baseline, corrected=signal - baseline)

    parameters: dict[str, float | int] = {}
    if method == "poly":
        if not isinstance(settings.polynomial_order, Integral) or settings.polynomial_order < 0:
            raise ValueError("Polynomial degree must be a nonnegative integer.")
        parameters["polynomial_order"] = settings.polynomial_order
    elif method == "unispline":
        if not (np.isfinite(settings.s) and settings.s >= 0):
            raise ValueError("Spline smoothing must be finite and nonnegative.")
        parameters["s"] = settings.s
    elif method == "als":
        if not 0 < settings.p < 1:
            raise ValueError("ALS p must be strictly between zero and one.")
        if not isinstance(settings.niter, Integral) or settings.niter < 1:
            raise ValueError("ALS iterations must be a positive integer.")
        parameters.update(lam=settings.lam, p=settings.p, niter=settings.niter)

    roi_array = np.array(settings.roi, dtype=float) if settings.roi else None
    corrected, baseline = rp.baseline(x, y, roi=roi_array, method=method, **parameters)
    corrected_1d = np.asarray(corrected).ravel()
    baseline_1d = np.asarray(baseline).ravel()
    if not (np.all(np.isfinite(corrected_1d)) and np.all(np.isfinite(baseline_1d))):
        raise ValueError(f"{method} did not produce a finite baseline. Check the data and baseline settings.")

    return BaselineResult(x=x, raw_y=y, baseline=baseline_1d, corrected=corrected_1d)


def _arpls_baseline(y: np.ndarray, lam: float, ratio: float) -> np.ndarray:
    """Run the arPLS weight update with sparse differences and a finite iteration limit."""
    count = len(y)
    if count < 3 or not np.all(np.isfinite(y)):
        raise ValueError("arPLS requires at least three finite signal values.")
    # A flat trace has no negative residuals from which to estimate noise.
    if np.all(y == y[0]):
        return y.copy()
    offset, scale = float(np.mean(y)), float(np.std(y))
    signal = (y - offset) / scale
    second_difference = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(count - 2, count), format="csc")
    penalty = lam * (second_difference.T @ second_difference)
    weights = np.ones(count)
    max_iterations = 200

    for _ in range(max_iterations):
        diagonal = sparse.diags(weights, format="csc")
        baseline = spsolve(diagonal + penalty, weights * signal)
        if not np.all(np.isfinite(baseline)):
            raise ValueError("arPLS did not produce a finite baseline. Check lambda and the signal.")
        residual = signal - baseline
        negative = residual[residual < 0]
        if negative.size < 2:
            return baseline * scale + offset
        noise = float(negative.std())
        if noise <= np.finfo(float).eps:
            return baseline * scale + offset
        next_weights = expit(-2 * (residual - (2 * noise - negative.mean())) / noise)
        if np.linalg.norm(next_weights - weights) < ratio * np.linalg.norm(weights):
            return baseline * scale + offset
        weights = next_weights

    raise ValueError(f"arPLS did not converge after {max_iterations} iterations. Try increasing the ratio.")

