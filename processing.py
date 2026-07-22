from __future__ import annotations

import ast

import numpy as np

import rampy as rp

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
    roi_array = np.array(settings.roi, dtype=float) if settings.roi else None

    method_map = {
        "poly": "poly",
        "spline": "unispline",
        "unispline": "unispline",
        "als": "als",
        "arPLS": "arPLS",
    }
    rampy_method = method_map.get(settings.method, settings.method)

    kwargs: dict[str, float | int] = {}
    if rampy_method == "poly":
        kwargs["polynomial_order"] = settings.polynomial_order
    elif rampy_method == "unispline":
        kwargs["s"] = settings.s
    elif rampy_method == "als":
        kwargs["lam"] = settings.lam
        kwargs["p"] = settings.p
        kwargs["niter"] = settings.niter
    elif rampy_method == "arPLS":
        kwargs["lam"] = settings.lam
        kwargs["ratio"] = settings.ratio

    corrected, baseline = rp.baseline(x, y, roi=roi_array, method=rampy_method, **kwargs)
    corrected_1d = np.asarray(corrected).ravel()
    baseline_1d = np.asarray(baseline).ravel()

    return BaselineResult(x=x, raw_y=y, baseline=baseline_1d, corrected=corrected_1d)

